import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import comfy.ops


class ChannelRMSNorm(nn.Module):
    def __init__(self, channels, dtype=None, device=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(channels, 1, 1, 1, dtype=dtype, device=device))
        self.scale = math.sqrt(channels)

    def forward(self, x):
        return F.normalize(x, dim=1) * self.scale * comfy.ops.cast_to_input(self.weight, x).unsqueeze(0)


def pixel_unshuffle_3d(x, factor):
    batch, channels, frames, height, width = x.shape
    x = x.view(batch, channels, frames, height // factor, factor, width // factor, factor)
    return x.permute(0, 1, 4, 6, 2, 3, 5).reshape(batch, channels * factor * factor, frames, height // factor, width // factor)


def causal_conv(conv, x, cache):
    # 2 frames of causal time padding: the previous chunk's last 2 inputs, or the first frame replicated
    if cache is not None:
        x = torch.cat([cache, x], dim=2)
    x = F.pad(x, (1, 1, 1, 1, 0 if cache is not None else 2, 0), mode="replicate")
    # one conv2d per output frame with the 4 input frames as channels: less VRAM than conv3d and MIOpen has Winograd for it
    taps, stride = conv.kernel_size[0], conv.stride[0]
    with comfy.ops.CastBiasWeightContext(conv, x, offloadable=True) as (weight, bias):
        weight = weight.flatten(1, 2)
        return torch.stack([F.conv2d(x[:, :, i:i + taps].flatten(1, 2), weight, bias) for i in range(0, x.shape[2] - taps + 1, stride)], dim=2)


class LQProjection(nn.Module):
    """FlashVSR 1.1 LQ projection: causal conv features of 16x pixel-unshuffled LQ frames, one token frame per 4 frames."""

    def __init__(self, in_channels=3, factor=16, hidden_dim=2048, hidden_dim_2=3072, output_dim=1536, layers=1, dtype=None, device=None, operations=None):
        super().__init__()
        self.factor = factor
        self.conv1 = operations.Conv3d(in_channels * factor * factor, hidden_dim, kernel_size=(4, 3, 3), stride=(2, 1, 1), dtype=dtype, device=device)
        self.norm1 = ChannelRMSNorm(hidden_dim, dtype=dtype, device=device)
        self.conv2 = operations.Conv3d(hidden_dim, hidden_dim_2, kernel_size=(4, 3, 3), stride=(2, 1, 1), dtype=dtype, device=device)
        self.norm2 = ChannelRMSNorm(hidden_dim_2, dtype=dtype, device=device)
        self.linear_layers = nn.ModuleList(operations.Linear(hidden_dim_2, output_dim, dtype=dtype, device=device) for _ in range(layers))

    def stream_forward(self, video_clip, state):
        """state is [cache1, cache2], [None, None] for a new run. The first call takes 1 frame, warms up the caches and returns None."""
        first = state[0] is None
        if first:
            video_clip = torch.cat([video_clip[:, :, :1].repeat(1, 1, 3, 1, 1), video_clip], dim=2)
        x = pixel_unshuffle_3d(video_clip, self.factor)
        next_cache1 = x[:, :, -2:].clone()
        x = F.silu(self.norm1(causal_conv(self.conv1, x, state[0])))
        state[0] = next_cache1
        next_cache2 = x[:, :, -2:].clone()
        if first:
            state[1] = next_cache2
            return None
        x = F.silu(self.norm2(causal_conv(self.conv2, x, state[1])))
        state[1] = next_cache2
        tokens = x.permute(0, 2, 3, 4, 1).flatten(1, 3)
        return [layer(tokens) for layer in self.linear_layers]
