import torch
import torch.nn as nn

import comfy.ops
from comfy.quant_ops import QuantizedTensor

from .attention import CrossAttention, StreamSelfAttention


def modulate(x, norm, scale, shift):
    # ck.adaln took 2.3x as long as the two kernels at 4096x1536 on gfx1201, native Wan also uses this form below 16M elements
    return torch.addcmul(shift, norm(x), 1 + scale)


class DiTBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_dim, local_range, cache_windows, use_triton, eps=1e-6, dtype=None, device=None, operations=None):
        super().__init__()
        self.norm1 = operations.LayerNorm(dim, eps=eps, elementwise_affine=False, dtype=dtype, device=device)
        self.norm2 = operations.LayerNorm(dim, eps=eps, elementwise_affine=False, dtype=dtype, device=device)
        self.norm3 = operations.LayerNorm(dim, eps=eps, dtype=dtype, device=device)
        self.self_attn = StreamSelfAttention(dim, num_heads, local_range, cache_windows, use_triton, eps, dtype=dtype, device=device, operations=operations)
        self.cross_attn = CrossAttention(dim, num_heads, eps, dtype=dtype, device=device, operations=operations)
        self.ffn = nn.Sequential(
            operations.Linear(dim, ffn_dim, dtype=dtype, device=device),
            nn.GELU(approximate="tanh"),
            operations.Linear(ffn_dim, dim, dtype=dtype, device=device),
        )
        self.modulation = nn.Parameter(torch.empty(1, 6, dim, dtype=dtype, device=device))

    def _ffn_hidden(self, x):
        up = self.ffn[0]
        if isinstance(up.weight, QuantizedTensor):
            return self.ffn[1](up(x))
        # the tanh GELU in the GEMM epilogue (hipBLASLt/cuBLASLt): the hidden activations are written once
        with comfy.ops.CastBiasWeightContext(up, x, offloadable=True) as (weight, bias):
            return torch._addmm_activation(bias, x.flatten(0, 1), weight.t(), use_gelu=True).unflatten(0, x.shape[:2])

    def forward(self, x, context_kv, time_modulation, freqs, token_shape, cache, topk, write_cache):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (comfy.ops.cast_to_input(self.modulation, time_modulation) + time_modulation).chunk(6, dim=1)
        x = torch.addcmul(x, self.self_attn(modulate(x, self.norm1, scale_msa, shift_msa), freqs, token_shape, cache, topk, write_cache), gate_msa)
        x = x + self.cross_attn(self.norm3(x), context_kv)
        return torch.addcmul(x, self.ffn[2](self._ffn_hidden(modulate(x, self.norm2, scale_mlp, shift_mlp))), gate_mlp)


class OutputHead(nn.Module):
    def __init__(self, dim, out_dim, eps=1e-6, dtype=None, device=None, operations=None):
        super().__init__()
        self.norm = operations.LayerNorm(dim, eps=eps, elementwise_affine=False, dtype=dtype, device=device)
        self.proj = operations.Linear(dim, out_dim, dtype=dtype, device=device)
        self.modulation = nn.Parameter(torch.empty(1, 2, dim, dtype=dtype, device=device))

    def forward(self, x, timestep_embedding):
        shift, scale = (comfy.ops.cast_to_input(self.modulation, timestep_embedding) + timestep_embedding[:, None]).chunk(2, dim=1)
        return self.proj(modulate(x, self.norm, scale, shift))
