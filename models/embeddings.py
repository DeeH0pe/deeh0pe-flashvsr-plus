from __future__ import annotations

import torch

from comfy.ldm.flux.math import rope


def sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    if dim % 2:
        raise ValueError("Sinusoidal embedding dimension must be even")
    # FlashVSR 1.1/Wan computes this in float64 and casts back to the
    # timestep dtype. Keeping that detail matters for BF16 checkpoint parity.
    frequencies = torch.outer(
        position.to(torch.float64).flatten(),
        torch.pow(
            10000.0,
            -torch.arange(dim // 2, device=position.device, dtype=torch.float64)
            / (dim // 2),
        ),
    )
    return torch.cat([frequencies.cos(), frequencies.sin()], dim=-1).to(position.dtype)


def rope_freqs_3d(
    shape: tuple[int, int, int],
    head_dim: int,
    device: torch.device,
    temporal_offset: int = 0,
) -> torch.Tensor:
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
