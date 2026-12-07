import torch
import torch.nn.functional as F

_GAUSSIAN_3X3 = ((0.0625, 0.125, 0.0625), (0.125, 0.25, 0.125), (0.0625, 0.125, 0.0625))


def merge_frames(video, repeat):
    """Each group of `repeat` frames repeated onto the model's grid becomes its Gaussian-weighted mean (sigma 1)."""
    if repeat == 1:
        return video
    groups = video.unflatten(2, (video.shape[2] // repeat, repeat))
    positions = torch.arange(repeat, device=video.device, dtype=torch.float32) - (repeat - 1) / 2
    weights = torch.exp(-0.5 * positions.square())
    weights = weights / weights.sum()
    return (groups.float() * weights.view(1, 1, 1, repeat, 1, 1)).sum(dim=3).to(video.dtype)


def _low_frequency(x, levels):
    weight = x.new_tensor(_GAUSSIAN_3X3).expand(x.shape[1], 1, 3, 3)
    for level in range(levels):
        radius = 2 ** level
        x = F.conv2d(F.pad(x, (radius,) * 4, mode="replicate"), weight, dilation=radius, groups=x.shape[1])
    return x


def wavelet_color_correction(generated, reference, levels=5, chunk=16):
    """Replaces the low frequencies of generated [B,3,F,H,W] in [0, 1] with those of reference."""
    out = torch.empty_like(generated)
    for start in range(0, generated.shape[2], chunk):
        content = generated[:, :, start:start + chunk].transpose(1, 2).flatten(0, 1).float()
        style = reference[:, :, start:start + chunk].to(generated.device, torch.float32).transpose(1, 2).flatten(0, 1)
        # the low-pass is linear, so one pass over the difference is enough
        corrected = _low_frequency(style - content, levels).add_(content).clamp_(0.0, 1.0)
        out[:, :, start:start + chunk] = corrected.unflatten(0, (generated.shape[0], -1)).transpose(1, 2)
    return out
