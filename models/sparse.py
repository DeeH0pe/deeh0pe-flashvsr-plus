import math

import torch

WINDOW = (2, 8, 8)


def partition_heads(value, token_shape):
    """[B,H,S,D] -> [B,H,blocks,block_tokens,D] in (2,8,8) token windows."""
    batch, heads, _, dim = value.shape
    frames, height, width = token_shape
    wf, wh, ww = WINDOW
    nf, nh, nw = frames // wf, height // wh, width // ww
    value = value.view(batch, heads, nf, wf, nh, wh, nw, ww, dim).permute(0, 1, 2, 4, 6, 3, 5, 7, 8)
    return value.reshape(batch, heads, nf * nh * nw, wf * wh * ww, dim)


def reverse_heads(windows, token_shape):
    batch, heads, _, _, dim = windows.shape
    frames, height, width = token_shape
    wf, wh, ww = WINDOW
    nf, nh, nw = frames // wf, height // wh, width // ww
    value = windows.view(batch, heads, nf, nh, nw, wf, wh, ww, dim).permute(0, 1, 2, 5, 3, 6, 4, 7, 8)
    return value.reshape(batch, heads, frames * height * width, dim)


def _candidate_mask(query_blocks, key_blocks, rows, cols, local_range, device):
    q_spatial = torch.arange(query_blocks, device=device) % (rows * cols)
    k_spatial = torch.arange(key_blocks, device=device) % (rows * cols)
    q_row, q_col = q_spatial // cols, q_spatial % cols
    k_row, k_col = k_spatial // cols, k_spatial % cols
    row_start = q_row - local_range // 2
    col_start = q_col - local_range // 2
    return ((k_row[None] >= row_start[:, None]) & (k_row[None] <= row_start[:, None] + local_range - 1)
            & (k_col[None] >= col_start[:, None]) & (k_col[None] <= col_start[:, None] + local_range - 1))


def _local_pairs(size, local_range):
    reach = local_range // 2
    return sum(min(i + reach, size - 1) - max(i - reach, 0) + 1 for i in range(size))


def stream_block_mask(q_windows, k_windows, grid_shape, topk, local_range):
    """FlashVSR 1.1 stream draft mask: per temporal group, the top-k pooled q/k block scores inside the local range."""
    batch, heads, query_blocks, _, head_dim = q_windows.shape
    key_blocks = k_windows.shape[2]
    temporal, rows, cols = grid_shape
    candidates = _candidate_mask(query_blocks, key_blocks, rows, cols, local_range, q_windows.device)
    # top-k is taken over groups of 2 temporal window rows
    groups = temporal // 2
    count = min(query_blocks // groups * key_blocks - 1, max(topk, 0))
    # top-k keeps every candidate if there are not more than that, the scores do not matter then
    if query_blocks // groups * key_blocks // (rows * cols) ** 2 * _local_pairs(rows, local_range) * _local_pairs(cols, local_range) <= count:
        return candidates.expand(batch, heads, -1, -1)
    scores = torch.einsum("bhqd,bhkd->bhqk", q_windows.mean(dim=3, dtype=torch.float32), k_windows.mean(dim=3, dtype=torch.float32))
    scores.div_(math.sqrt(head_dim)).masked_fill_(~candidates, -torch.inf)
    scores.sub_(torch.logsumexp(scores, dim=-1, keepdim=True)).exp_().masked_fill_(~candidates, -torch.inf)
    grouped = scores.reshape(batch, heads, groups, -1)
    # strict threshold on the (k+1)-th value, like the original: ties can select fewer than k blocks
    threshold = grouped.topk(count + 1, dim=-1).values[..., -1:]
    block_mask = (grouped > threshold).reshape(batch, heads, query_blocks, key_blocks) & candidates
    # an all-tied row selects nothing, fall back to its first candidate without a host sync
    first = torch.zeros_like(candidates).scatter_(-1, candidates.to(torch.int32).argmax(dim=-1, keepdim=True), True)
    return torch.where(block_mask.any(dim=-1, keepdim=True), block_mask, first)
