import torch.nn as nn

import comfy.model_prefetch

from .blocks import DiTBlock, OutputHead
from .conditioning import LQProjection
from .embeddings import rope_freqs_3d, sinusoidal_embedding_1d
from .sparse import window_order

# turbo keeps full sparse attention only in these layers, the rest use short-range sliding attention
TURBO_ORIGINAL_LAYERS = (0, 6, 12, 18, 24)


class FlashVSRDiT(nn.Module):
    """Wan 2.1 1.3B DiT with FlashVSR 1.1 stream sparse attention and LQ projection."""

    def __init__(self, turbo, use_triton, dim=1536, ffn_dim=8960, freq_dim=256, text_dim=4096, in_channels=16, out_channels=16, num_heads=12, num_layers=30, eps=1e-6,
                 dtype=None, lq_dtype=None, device=None, operations=None):
        super().__init__()
        self.dim = dim
        self.freq_dim = freq_dim
        self.num_heads = num_heads
        self.out_channels = out_channels
        self.patch_embedding = operations.Conv3d(in_channels, dim, kernel_size=(1, 2, 2), stride=(1, 2, 2), dtype=dtype, device=device)
        self.text_embedding = nn.Sequential(
            operations.Linear(text_dim, dim, dtype=dtype, device=device),
            nn.GELU(approximate="tanh"),
            operations.Linear(dim, dim, dtype=dtype, device=device),
        )
        self.time_embedding = nn.Sequential(
            operations.Linear(freq_dim, dim, dtype=dtype, device=device),
            nn.SiLU(),
            operations.Linear(dim, dim, dtype=dtype, device=device),
        )
        self.time_projection = nn.Sequential(nn.SiLU(), operations.Linear(dim, dim * 6, dtype=dtype, device=device))
        blocks = []
        for i in range(num_layers):
            sliding = turbo and i not in TURBO_ORIGINAL_LAYERS
            blocks.append(DiTBlock(dim, num_heads, ffn_dim, 3 if sliding else 11, 1 if sliding else 3, use_triton, eps, dtype=dtype, device=device, operations=operations))
        self.blocks = nn.ModuleList(blocks)
        self.head = OutputHead(dim, out_channels * 4, eps, dtype=dtype, device=device, operations=operations)
        self.LQ_proj_in = LQProjection(output_dim=dim, dtype=lq_dtype, device=device, operations=operations)

    def context_kv(self, context):
        embedded = self.text_embedding(context)
        return [block.cross_attn.context_kv(embedded) for block in self.blocks]

    def forward_stream(self, x, timestep, context_kv, layer_conditions, chunk_index, caches, topk, write_cache, prefetch):
        """One 4-latent-frame stream chunk. caches holds one BlockKVCache per block and is updated in place."""
        time_embedding = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep).to(x.dtype))
        time_modulation = self.time_projection(time_embedding).unflatten(1, (6, self.dim))
        x = self.patch_embedding(x)
        token_shape = tuple(x.shape[2:])
        # the blocks work on tokens in the window order of the sparse attention
        order = window_order(token_shape, x.device)
        x = x.permute(0, 2, 3, 4, 1).flatten(1, 3)[:, order]
        freqs = rope_freqs_3d(token_shape, self.dim // self.num_heads, x.device, temporal_offset=4 * chunk_index)[:, :, order]
        queue = comfy.model_prefetch.make_prefetch_queue(list(self.blocks), x.device, {"prefetch_dynamic_vbars": prefetch})
        for i, block in enumerate(self.blocks):
            comfy.model_prefetch.prefetch_queue_pop(queue, x.device, block, x.dtype)
            if i < len(layer_conditions):
                x = x + layer_conditions[i][:, order].to(x.dtype)
            x = block(x, context_kv[i], time_modulation, freqs, token_shape, caches[i], topk, write_cache)
        comfy.model_prefetch.prefetch_queue_pop(queue, x.device, None)
        x = self.head(x, time_embedding)[:, order.argsort()]
        frames, height, width = token_shape
        x = x.view(x.shape[0], frames, height, width, 1, 2, 2, self.out_channels)
        return x.permute(0, 7, 1, 4, 2, 5, 3, 6).reshape(x.shape[0], self.out_channels, frames, height * 2, width * 2)
