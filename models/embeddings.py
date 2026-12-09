import torch

import comfy.model_management
from comfy.ldm.flux.math import rope


def sinusoidal_embedding_1d(dim, position):
    # computed in float64 and cast back to the timestep dtype like Wan, needed for bf16 parity; on the CPU for devices without float64
    device = position.device if comfy.model_management.supports_fp64(position.device) else torch.device("cpu")
    frequencies = torch.outer(position.to(device, torch.float64).flatten(), torch.pow(10000.0, -torch.arange(dim // 2, device=device, dtype=torch.float64) / (dim // 2)))
    return torch.cat([frequencies.cos(), frequencies.sin()], dim=-1).to(position.device, position.dtype)


def rope_freqs_3d(shape, head_dim, device, temporal_offset=0):
    """Wan 3D RoPE as ComfyUI freqs_cis [1,1,S,head_dim/2,2,2] for comfy.ldm.flux.math.apply_rope."""
    frames, height, width = shape
    pairs = head_dim // 2
    axes_dim = (2 * (pairs - 2 * (pairs // 3)), 2 * (pairs // 3), 2 * (pairs // 3))
    ids = torch.stack(torch.meshgrid(
        torch.arange(temporal_offset, temporal_offset + frames, device=device),
        torch.arange(height, device=device),
        torch.arange(width, device=device),
        indexing="ij",
    ), dim=-1).reshape(1, -1, 3)
    return torch.cat([rope(ids[..., i], axes_dim[i], 10000) for i in range(3)], dim=-3).unsqueeze(1)
