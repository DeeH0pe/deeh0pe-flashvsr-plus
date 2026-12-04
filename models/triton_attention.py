import math

import torch
import triton
import triton.language as tl

BLOCK_TOKENS = 128


@triton.jit
def _stream_block_sparse_fwd(q_ptr, k_ptr, v_ptr, row_counts, col_idx, out_ptr,
                             stride_q_bh, stride_q_block, stride_q_token, stride_q_dim,
                             stride_k_bh, stride_k_block, stride_k_token, stride_k_dim,
                             stride_v_bh, stride_v_block, stride_v_token, stride_v_dim,
                             stride_o_bh, stride_o_block, stride_o_token, stride_o_dim,
                             q_blocks, key_blocks, softmax_scale, HEAD_DIM: tl.constexpr, BLOCK_N: tl.constexpr):
    """One program computes one 128-token query block of one batch/head over its selected key blocks."""
    pid = tl.program_id(0)
    q_block = pid % q_blocks
    bh = pid // q_blocks

    # alignment hints for vectorized loads, the values are unchanged
    offs_m = tl.max_contiguous(tl.arange(0, 128), 128)
    offs_d = tl.max_contiguous(tl.arange(0, HEAD_DIM), HEAD_DIM)
    tl.multiple_of(offs_d, 16)

    q_base = q_ptr + bh * stride_q_bh + q_block * stride_q_block
    q = tl.load(q_base + offs_m[:, None] * stride_q_token + offs_d[None, :] * stride_q_dim)

    m_i = tl.full((128,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((128,), dtype=tl.float32)
    acc = tl.zeros((128, HEAD_DIM), dtype=tl.float32)

    row = bh * q_blocks + q_block
    count = tl.load(row_counts + row)
    col_base = col_idx + row * key_blocks
    for selected in tl.range(0, count):
        k_block = tl.load(col_base + selected)
        k_base = k_ptr + bh * stride_k_bh + k_block * stride_k_block
        v_base = v_ptr + bh * stride_v_bh + k_block * stride_v_block
        for n_start in tl.static_range(0, 128, BLOCK_N):
            offs_n = n_start + tl.arange(0, BLOCK_N)
            k = tl.load(k_base + offs_n[:, None] * stride_k_token + offs_d[None, :] * stride_k_dim)
            v = tl.load(v_base + offs_n[:, None] * stride_v_token + offs_d[None, :] * stride_v_dim)
            qk = tl.dot(q, tl.trans(k)) * softmax_scale
            m_new = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.exp(m_i - m_new)
            p = tl.exp(qk - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            # tensor-core operands stay in the input dtype, the online-softmax accumulator in fp32
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v).to(tl.float32)
            m_i = m_new

    out = acc / l_i[:, None]
    o_base = out_ptr + bh * stride_o_bh + q_block * stride_o_block
    tl.store(o_base + offs_m[:, None] * stride_o_token + offs_d[None, :] * stride_o_dim, out)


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
    """Block-sparse attention of [B,H,blocks,128,128] q/k/v windows, block_mask [B,H,q_blocks,k_blocks] selects the key blocks of each query block."""
    batch, heads, query_blocks, _, head_dim = q_windows.shape
    key_blocks = k_windows.shape[2]
    q = q_windows.contiguous().reshape(batch * heads, query_blocks, BLOCK_TOKENS, head_dim)
    k = k_windows.contiguous().reshape(batch * heads, key_blocks, BLOCK_TOKENS, head_dim)
    v = v_windows.contiguous().reshape(batch * heads, key_blocks, BLOCK_TOKENS, head_dim)
    row_counts, col_idx = _pack_block_mask(block_mask)
    out = torch.empty_like(q)
    # on RDNA4 (gfx1201) 64-token key tiles in a single stage run 2-4x faster than the CUDA tuning
    hip = torch.version.hip is not None
    _stream_block_sparse_fwd[(batch * heads * query_blocks,)](
        q, k, v, row_counts, col_idx, out, *q.stride(), *k.stride(), *v.stride(), *out.stride(),
        query_blocks, key_blocks, 1.0 / math.sqrt(head_dim), HEAD_DIM=head_dim, BLOCK_N=64 if hip else 128,
        num_warps=8, num_stages=1 if hip else 2)
    return out.reshape(batch, heads, query_blocks, BLOCK_TOKENS, head_dim)
