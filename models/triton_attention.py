import math

import torch
import triton
import triton.language as tl

BLOCK_TOKENS = 128


@triton.jit
def _stream_block_sparse_fwd(q_ptr, k_ptr, v_ptr, row_counts, col_idx, out_ptr,
                             stride_q_b, stride_q_h, stride_q_block, stride_q_token, stride_q_dim,
                             stride_k_b, stride_k_h, stride_k_block, stride_k_token, stride_k_dim,
                             stride_v_b, stride_v_h, stride_v_block, stride_v_token, stride_v_dim,
                             stride_o_b, stride_o_h, stride_o_block, stride_o_token, stride_o_dim,
                             heads, q_blocks, key_blocks, qk_scale, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr):
    """One program computes one 128-token query block of one batch/head over its selected key blocks."""
    pid = tl.program_id(0)
    q_block = pid % q_blocks
    bh = pid // q_blocks
    b = bh // heads
    h = bh % heads

    # contiguity hints for vectorized loads, the values are unchanged
    offs_m = tl.max_contiguous(tl.arange(0, 128), 128)
    offs_d = tl.max_contiguous(tl.arange(0, HEAD_DIM), HEAD_DIM)

    q_base = q_ptr + b * stride_q_b + h * stride_q_h + q_block * stride_q_block
    q = tl.load(q_base + offs_m[:, None] * stride_q_token + offs_d[None, :] * stride_q_dim)

    m_i = tl.full((128,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((128,), dtype=tl.float32)
    acc = tl.zeros((128, HEAD_DIM), dtype=tl.float32)

    row = bh * q_blocks + q_block
    count = tl.load(row_counts + row)
    col_base = col_idx + row * key_blocks
    for selected in tl.range(0, count):
        k_block = tl.load(col_base + selected)
        k_base = k_ptr + b * stride_k_b + h * stride_k_h + k_block * stride_k_block
        v_base = v_ptr + b * stride_v_b + h * stride_v_h + k_block * stride_v_block
        for n_start in tl.static_range(0, 128, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            k = tl.load(k_base + offs_n[:, None] * stride_k_token + offs_d[None, :] * stride_k_dim)
            v = tl.load(v_base + offs_n[:, None] * stride_v_token + offs_d[None, :] * stride_v_dim)
            # scores in log2 units: the softmax scale and log2(e) are one multiply, exp2 is the native instruction
            qk = tl.dot(q, tl.trans(k)) * qk_scale
            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.exp2(m_i - m_new)
            p = tl.exp2(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            # tensor-core operands stay in the input dtype, the online-softmax accumulator in fp32
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v).to(tl.float32)
            m_i = m_new

    out = acc / l_i[:, None]
    o_base = out_ptr + b * stride_o_b + h * stride_o_h + q_block * stride_o_block
    tl.store(o_base + offs_m[:, None] * stride_o_token + offs_d[None, :] * stride_o_dim, out)


@triton.jit
def _rms_rope(x_ptr, weight_ptr, freqs_ptr, eps, tokens, PAIRS: tl.constexpr, HEAD_PAIRS: tl.constexpr, BLOCK: tl.constexpr):
    """One program normalizes and rotates one token of PAIRS interleaved value pairs in place."""
    token = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < PAIRS
    x_ptr += token * 2 * PAIRS
    x0 = tl.load(x_ptr + 2 * offs, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(x_ptr + 2 * offs + 1, mask=mask, other=0.0).to(tl.float32)
    scale = 1.0 / tl.sqrt(tl.sum(x0 * x0 + x1 * x1, axis=0) / (2 * PAIRS) + eps)
    x0 *= scale * tl.load(weight_ptr + 2 * offs, mask=mask, other=0.0).to(tl.float32)
    x1 *= scale * tl.load(weight_ptr + 2 * offs + 1, mask=mask, other=0.0).to(tl.float32)
    # rotation matrices [[cos, -sin], [sin, cos]], the same for every head
    freqs_ptr += (token % tokens * HEAD_PAIRS + offs % HEAD_PAIRS) * 4
    cos = tl.load(freqs_ptr, mask=mask, other=0.0)
    sin = tl.load(freqs_ptr + 2, mask=mask, other=0.0)
    tl.store(x_ptr + 2 * offs, x0 * cos - x1 * sin, mask=mask)
    tl.store(x_ptr + 2 * offs + 1, x0 * sin + x1 * cos, mask=mask)


def rms_rope_(x, weight, freqs, eps):
    """RMSNorm over all heads and RoPE of contiguous [B,S,C] in one pass, in place. freqs is the contiguous float32 [1,1,S,D/2,2,2] of rope_freqs_3d."""
    _rms_rope[(x.shape[0] * x.shape[1],)](x, weight, freqs, eps, x.shape[1], PAIRS=x.shape[2] // 2, HEAD_PAIRS=freqs.shape[3], BLOCK=triton.next_power_of_2(x.shape[2] // 2), num_warps=8)
    return x


def _pack_block_mask(block_mask):
    """[B,H,Q,K] bool -> per-row key counts [B*H,Q] and the selected key indices packed to the front of [B*H,Q,K], without a host sync."""
    batch, heads, query_blocks, key_blocks = block_mask.shape
    flat = block_mask.reshape(batch * heads, query_blocks, key_blocks)
    positions = (flat.to(torch.int32).cumsum(dim=-1) - 1).clamp_min(0)
    key_numbers = torch.arange(key_blocks, device=flat.device, dtype=torch.int32).expand_as(flat)
    packed = torch.full_like(key_numbers, key_blocks)
    packed.scatter_reduce_(2, positions, torch.where(flat, key_numbers, key_blocks), reduce="amin", include_self=True)
    return flat.sum(dim=-1, dtype=torch.int32), packed


def stream_block_sparse_attention(q_windows, k_windows, v_windows, block_mask):
    """Block-sparse attention of [B,H,blocks,128,128] q/k/v windows of any strides, block_mask [B,H,q_blocks,k_blocks] selects the key blocks
    of each query block. Returns [B, blocks*128, H, 128], the token-major layout of the output projection."""
    batch, heads, query_blocks, _, head_dim = q_windows.shape
    key_blocks = k_windows.shape[2]
    row_counts, col_idx = _pack_block_mask(block_mask)
    out = torch.empty((batch, query_blocks * BLOCK_TOKENS, heads, head_dim), dtype=q_windows.dtype, device=q_windows.device)
    out_windows = out.unflatten(1, (query_blocks, BLOCK_TOKENS)).movedim(3, 1)
    # on RDNA4 (gfx1201) 64-token key tiles in a single stage run 2-4x faster than the CUDA tuning
    hip = torch.version.hip is not None
    _stream_block_sparse_fwd[(batch * heads * query_blocks,)](
        q_windows, k_windows, v_windows, row_counts, col_idx, out,
        *q_windows.stride(), *k_windows.stride(), *v_windows.stride(), *out_windows.stride(),
        heads, query_blocks, key_blocks, math.log2(math.e) / math.sqrt(head_dim), HEAD_DIM=head_dim, BLOCK_N=64 if hip else 128,
        num_warps=8, num_stages=1 if hip else 2)
    return out
