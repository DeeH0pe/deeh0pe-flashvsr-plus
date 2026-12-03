from collections import deque

import torch
import torch.nn as nn

from comfy.taesd.taehv import Clamp, MemBlock, TGrow, conv


def pixel_unshuffle_cond(cond):
    """LQ frames [B,3,F,H,W] -> [B,F/4,768,H/8,W/8], the first frame is repeated to fill the first group of 4."""
    if cond.shape[2] % 4:
        cond = torch.cat([cond[:, :, :1].expand(-1, -1, 4 - cond.shape[2] % 4, -1, -1), cond], dim=2)
    b, c, f, h, w = cond.shape
    cond = cond.view(b, c, f // 4, 4, h // 8, 8, w // 8, 8).permute(0, 2, 1, 3, 5, 7, 4, 6)
    return cond.reshape(b, f // 4, c * 256, h // 8, w // 8)


class TinyDecoder(nn.Module):
    """FlashVSR TCDecoder: a widened TAEHV decoder that takes the pixel-unshuffled LQ frames next to the latents."""

    def __init__(self):
        super().__init__()
        relu = nn.ReLU(inplace=True)
        self.decoder = nn.Sequential(
            Clamp(), conv(784, 512), relu, conv(512, 512, bias=False), relu,
            MemBlock(512, 512, relu), MemBlock(512, 512, relu), MemBlock(512, 512, relu),
            nn.Upsample(scale_factor=2), TGrow(512, 1), conv(512, 256, bias=False),
            MemBlock(256, 256, relu), MemBlock(256, 256, relu), MemBlock(256, 256, relu),
            nn.Upsample(scale_factor=2), TGrow(256, 2), conv(256, 128, bias=False),
            MemBlock(128, 128, relu), MemBlock(128, 128, relu), MemBlock(128, 128, relu),
            nn.Upsample(scale_factor=2), TGrow(128, 2), conv(128, 128, bias=False), relu,
            conv(128, 128, bias=False), relu, conv(128, 3),
        )
        # the blocks before the first and after the last MemBlock work per frame, they run on whole frame groups
        memblocks = [i for i, block in enumerate(self.decoder) if isinstance(block, MemBlock)]
        self.head, self.tail = memblocks[0], memblocks[-1] + 1

    def forward(self, latents, cond, mem):
        """latents [B,16,T,h,w] and their LQ frames cond [B,3,F,H,W] -> [B,3,F,H,W], about [0, 1].
        mem is the per-run temporal memory, [None] * len(self.decoder) before the first chunk."""
        first = all(m is None for m in mem)
        x = torch.cat([pixel_unshuffle_cond(cond), latents.transpose(1, 2)], dim=2)
        x = self.decoder[:self.head](x.flatten(0, 1)).unflatten(0, x.shape[:2])
        out = []
        work = deque((xt, self.head) for xt in x.unbind(1))
        while work:
            xt, i = work.popleft()
            if i == self.tail:
                out.extend(self.decoder[self.tail:](xt).unflatten(0, (xt.shape[0], -1)).unbind(1))
                continue
            block = self.decoder[i]
            if isinstance(block, MemBlock):
                past = mem[i] if mem[i] is not None else torch.zeros_like(xt)
                # MemBlock inputs are fresh tensors that no later block writes to, so no copy is needed
                mem[i] = xt
                work.appendleft((block(xt, past), i + 1))
            elif isinstance(block, TGrow):
                xt = block(xt).unflatten(0, (-1, block.stride))
                for s in reversed(range(block.stride)):
                    work.appendleft((xt[:, s], i + 1))
            else:
                work.appendleft((block(xt), i + 1))
        out = torch.stack(out, dim=2)
        # the first latent decodes to 4 frames, 3 of them belong to the repeated first LQ frame
        return out[:, :, 3:] if first else out
