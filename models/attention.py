import torch
import torch.nn as nn

from comfy.ldm.flux.math import apply_rope
from comfy.ldm.modules.attention import AttentionTensorContainer, ComfyAttention, optimized_attention

from .sparse import WINDOW, partition_heads, reverse_heads, stream_block_mask

try:
    from ..operators.flashvsr_attn.flashvsr_attn import stream_block_sparse_attention
except ImportError:  # needs Triton
    stream_block_sparse_attention = None

# upper bound for gathered key/value elements per ComfyUI attention call in the block-sparse fallback
COMFY_SPARSE_GATHER_ELEMENTS = 1 << 26


class StreamSelfAttention(nn.Module):
    def __init__(self, dim, num_heads, local_range, cache_windows, use_triton, eps=1e-6, dtype=None, device=None, operations=None):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.local_range = local_range
        self.cache_windows = cache_windows
        self.use_triton = use_triton
        self.q = operations.Linear(dim, dim, dtype=dtype, device=device)
        self.k = operations.Linear(dim, dim, dtype=dtype, device=device)
        self.v = operations.Linear(dim, dim, dtype=dtype, device=device)
        self.o = operations.Linear(dim, dim, dtype=dtype, device=device)
        self.norm_q = operations.RMSNorm(dim, eps=eps, dtype=dtype, device=device)
        self.norm_k = operations.RMSNorm(dim, eps=eps, dtype=dtype, device=device)
        self.comfy_attention = ComfyAttention()

    def _heads(self, x):
        return x.view(x.shape[0], x.shape[1], self.num_heads, self.head_dim).transpose(1, 2)

    def _comfy_block_sparse(self, q_windows, k_windows, v_windows, block_mask):
        """Exact block-sparse attention as ComfyUI attention calls, one per group of query blocks with the same key block count."""
        batch, heads, query_blocks, block_tokens, head_dim = q_windows.shape
        key_blocks = k_windows.shape[2]
        q_rows = q_windows.reshape(-1, block_tokens, head_dim)
        k_blocks = k_windows.reshape(batch * heads, key_blocks, block_tokens, head_dim)
        v_blocks = v_windows.reshape(batch * heads, key_blocks, block_tokens, head_dim)
        mask = block_mask.reshape(-1, key_blocks).cpu()
        counts = mask.sum(dim=-1)
        out = torch.empty_like(q_rows)
        for count in counts.unique().tolist():
            rows = (counts == count).nonzero().squeeze(1)
            key_index = mask[rows].nonzero()[:, 1].view(-1, count).to(q_rows.device, non_blocking=True)
            rows = rows.to(q_rows.device, non_blocking=True)
            chunk = max(COMFY_SPARSE_GATHER_ELEMENTS // (count * block_tokens * head_dim), 1)
            for start in range(0, rows.shape[0], chunk):
                row = rows[start:start + chunk]
                pair = row.div(query_blocks, rounding_mode="floor")[:, None]
                index = key_index[start:start + chunk]
                k_sel = k_blocks[pair, index].view(-1, 1, count * block_tokens, head_dim)
                v_sel = v_blocks[pair, index].view(-1, 1, count * block_tokens, head_dim)
                out[row] = optimized_attention(AttentionTensorContainer(q_rows[row].unsqueeze(1)), AttentionTensorContainer(k_sel), AttentionTensorContainer(v_sel), 1,
                                               skip_reshape=True, skip_output_reshape=True, preferred_attention=self.comfy_attention).squeeze(1)
        return out.view(batch, heads, query_blocks, block_tokens, head_dim)

    def forward(self, x, freqs, token_shape, cache, topk, write_cache):
        q, k = apply_rope(self._heads(self.norm_q(self.q(x))), self._heads(self.norm_k(self.k(x))), freqs)
        q_windows = partition_heads(q, token_shape)
        k_windows = partition_heads(k, token_shape)
        v_windows = partition_heads(self._heads(self.v(x)), token_shape)
        del q, k
        if cache is not None:
            k_windows = torch.cat([cache[0], k_windows], dim=2)
            v_windows = torch.cat([cache[1], v_windows], dim=2)
        grid_shape = tuple(size // window for size, window in zip(token_shape, WINDOW))
        block_mask = stream_block_mask(q_windows, k_windows, grid_shape, topk, self.local_range)
        if self.use_triton:
            out = stream_block_sparse_attention(q_windows, k_windows, v_windows, block_mask, ensure_nonempty=False, block_m=128)
        else:
            out = self._comfy_block_sparse(q_windows, k_windows, v_windows, block_mask)
        next_cache = None
        if write_cache:
            # the next chunk sees the last cache_windows complete temporal windows; copy them so the full K/V can be freed
            keep = min(self.cache_windows * grid_shape[1] * grid_shape[2], k_windows.shape[2])
            next_cache = (k_windows[:, :, -keep:].clone(memory_format=torch.contiguous_format), v_windows[:, :, -keep:].clone(memory_format=torch.contiguous_format))
        out = reverse_heads(out.reshape(q_windows.shape), token_shape)
        return self.o(out.transpose(1, 2).reshape(x.shape[0], x.shape[1], self.dim)), next_cache


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads, eps=1e-6, dtype=None, device=None, operations=None):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = operations.Linear(dim, dim, dtype=dtype, device=device)
        self.k = operations.Linear(dim, dim, dtype=dtype, device=device)
        self.v = operations.Linear(dim, dim, dtype=dtype, device=device)
        self.o = operations.Linear(dim, dim, dtype=dtype, device=device)
        self.norm_q = operations.RMSNorm(dim, eps=eps, dtype=dtype, device=device)
        self.norm_k = operations.RMSNorm(dim, eps=eps, dtype=dtype, device=device)
        self.comfy_attention = ComfyAttention()

    def context_kv(self, context):
        batch = context.shape[0]
        k = self.norm_k(self.k(context)).view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(context).view(batch, -1, self.num_heads, self.head_dim).transpose(1, 2)
        return k, v

    def forward(self, x, context_kv):
        q = self.norm_q(self.q(x)).view(x.shape[0], x.shape[1], self.num_heads, self.head_dim).transpose(1, 2)
        # plain tensors: the context K/V are reused by every chunk of the run
        out = optimized_attention(q, context_kv[0], context_kv[1], self.num_heads, skip_reshape=True, preferred_attention=self.comfy_attention)
        return self.o(out)
