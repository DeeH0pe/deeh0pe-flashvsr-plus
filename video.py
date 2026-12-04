import torch
import torch.nn.functional as F

_GAUSSIAN_3X3 = ((0.0625, 0.125, 0.0625), (0.125, 0.25, 0.125), (0.0625, 0.125, 0.0625))


def repeat_last_frame(video, target_frames):
    if target_frames <= video.shape[2]:
        return video[:, :, :target_frames]
    return torch.cat([video, video[:, :, -1:].repeat(1, 1, target_frames - video.shape[2], 1, 1)], dim=2)


def expand_frames(video, repeat):
    """Puts the input timeline on the model's grid: the first frame stays single, every later one is repeated."""
    return torch.cat([video[:, :, :1], video[:, :, 1:].repeat_interleave(repeat, dim=2)], dim=2)


def merge_frames(video, repeat):
    """Inverse of expand_frames, each repeated group becomes its Gaussian-weighted mean (sigma 1)."""
    if repeat == 1:
        return video
    tail = video[:, :, 1:].unflatten(2, ((video.shape[2] - 1) // repeat, repeat))
    positions = torch.arange(repeat, device=video.device, dtype=torch.float32) - (repeat - 1) / 2
    weights = torch.exp(-0.5 * positions.square())
    weights = weights / weights.sum()
    merged = (tail.float() * weights.view(1, 1, 1, repeat, 1, 1)).sum(dim=3).to(video.dtype)
    return torch.cat([video[:, :, :1], merged], dim=2)


def _low_frequency(x, levels):
    weight = x.new_tensor(_GAUSSIAN_3X3).expand(x.shape[1], 1, 3, 3)
    for level in range(levels):
        radius = 2 ** level
        x = F.conv2d(F.pad(x, (radius,) * 4, mode="replicate"), weight, dilation=radius, groups=x.shape[1])
    return x


def wavelet_color_correction(generated, reference, levels=5, chunk=16):
    """Replaces the low frequencies of generated [B,3,F,H,W] with those of reference."""
    out = torch.empty_like(generated)
    for start in range(0, generated.shape[2], chunk):
        content = generated[:, :, start:start + chunk].transpose(1, 2).flatten(0, 1).float()
        style = reference[:, :, start:start + chunk].to(generated.device, torch.float32).transpose(1, 2).flatten(0, 1)
        corrected = (content - _low_frequency(content, levels) + _low_frequency(style, levels)).clamp_(-1.0, 1.0)
        out[:, :, start:start + chunk] = corrected.unflatten(0, (generated.shape[0], -1)).transpose(1, 2)
    return out
