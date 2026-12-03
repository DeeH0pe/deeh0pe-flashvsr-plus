import torch
import torch.nn as nn

import comfy.ops
from comfy.ldm.flux.layers import modulated_norm

from .attention import CrossAttention, StreamSelfAttention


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

    def forward(self, x, context_kv, time_modulation, freqs, token_shape, cache, topk, write_cache):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (comfy.ops.cast_to_input(self.modulation, time_modulation) + time_modulation).chunk(6, dim=1)
        attn, next_cache = self.self_attn(modulated_norm(x, self.norm1, scale_msa, shift_msa), freqs, token_shape, cache, topk, write_cache)
        x = x + gate_msa * attn
        x = x + self.cross_attn(self.norm3(x), context_kv)
        return x + gate_mlp * self.ffn(modulated_norm(x, self.norm2, scale_mlp, shift_mlp)), next_cache


class OutputHead(nn.Module):
    def __init__(self, dim, out_dim, eps=1e-6, dtype=None, device=None, operations=None):
        super().__init__()
        self.norm = operations.LayerNorm(dim, eps=eps, elementwise_affine=False, dtype=dtype, device=device)
        self.proj = operations.Linear(dim, out_dim, dtype=dtype, device=device)
        self.modulation = nn.Parameter(torch.empty(1, 2, dim, dtype=dtype, device=device))

    def forward(self, x, timestep_embedding):
        shift, scale = (comfy.ops.cast_to_input(self.modulation, timestep_embedding) + timestep_embedding[:, None]).chunk(2, dim=1)
        return self.proj(modulated_norm(x, self.norm, scale, shift))
