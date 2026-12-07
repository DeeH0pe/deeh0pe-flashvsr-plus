import torch

import comfy.model_management


class BlockKVCache:
    """Self-attention K/V windows [B,H,blocks,block_tokens,D] of one DiT block between two stream chunks.
    With offload they are kept in RAM, in one buffer each for K and V that every chunk reuses."""

    def __init__(self, offload):
        self.offload = offload
        self.windows = [None, None]
        self.buffers = [None, None]
        self.pinned = [False, False]

    def prepend(self, index, windows):
        """Cached windows followed by the new ones, index is 0 for K and 1 for V."""
        cached, self.windows[index] = self.windows[index], None
        if cached is None:
            return windows
        return torch.cat([cached.to(windows.device, non_blocking=self.pinned[index]), windows], dim=2)

    def store(self, index, windows, max_blocks):
        """Copy the last max_blocks windows, so the full K/V can be freed."""
        windows = windows[:, :, -min(max_blocks, windows.shape[2]):]
        if not self.offload:
            self.windows[index] = windows.clone(memory_format=torch.contiguous_format)
            return
        if self.buffers[index] is None:
            self.buffers[index] = torch.empty(windows[:, :, 0].numel() * max_blocks, dtype=windows.dtype)
            self.pinned[index] = comfy.model_management.pin_memory(self.buffers[index], evict_active=False)
        self.windows[index] = self.buffers[index][:windows.numel()].view(windows.shape)
        self.windows[index].copy_(windows, non_blocking=self.pinned[index])

    def release(self):
        """Pending copies have to be finished."""
        for buffer, pinned in zip(self.buffers, self.pinned):
            if pinned:
                comfy.model_management.unpin_memory(buffer)
        self.windows = [None, None]
        self.buffers = [None, None]
        self.pinned = [False, False]
