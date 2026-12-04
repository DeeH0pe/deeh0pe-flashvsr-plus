# FlashVSR+ for ComfyUI

Unofficial ComfyUI nodes for [FlashVSR+](https://github.com/OpenImagingLab/FlashVSR_Plus), a one-step diffusion model for video super-resolution.

> Modified version of [OpenImagingLab/FlashVSR_Plus](https://github.com/OpenImagingLab/FlashVSR_Plus) (Apache-2.0). Not affiliated with or endorsed by the original authors. The model, paper and weights are theirs.

## Highlights

- ComfyUI model management, including DynamicVRAM.
- Tuned for AMD ROCm on Windows.
- Triton sparse attention kernel, with ComfyUI attention as fallback.
- Spatial tiling, set separately for the DiT and the decoder.
- Optional int8 DiT weights.

## Changelog

### Unreleased

- 💾 Update peak RAM: about 50% lower.
- 🐛 Fix RGBA images.
- 🐛 Fix `auto` picking Triton without a GPU.
- 🐛 Fix the hint for missing int8 weights.

### 1.0.1

- 💾 Update peak VRAM: about 30% lower.
- ⚡ Update speed: about 18% faster.
- ✨ Support ComfyUI model management, including DynamicVRAM.
- ✨ Add loader input `implementation`.
- 🗑️ Remove the `einops` requirement.

### 1.0.0

- ✨ Add Loader and Upscale nodes.

## Requirements

- A recent ComfyUI with `comfy-kitchen`.
- A GPU. Tested on an AMD RX 9070 XT (ROCm on Windows). NVIDIA should work but is untested.
- Triton (optional, strongly recommended). Without it the node uses ComfyUI attention, which is several times slower.

## Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/DeeH0pe/deeh0pe-flashvsr-plus
pip install -r deeh0pe-flashvsr-plus/requirements.txt
```

Use the Python environment that runs ComfyUI.

## Model files

Missing files are downloaded from [ruchangyao/FlashVSR_plus](https://huggingface.co/ruchangyao/FlashVSR_plus) on first use: about 6.8 GB per mode plus 190 MB for the decoder. Set `HF_HUB_OFFLINE=1` to turn this off.

```text
ComfyUI/models/FlashVSR_Plus/
├── turbo/  dit.safetensors, lq_proj_in.safetensors
├── base/   dit.safetensors, lq_proj_in.safetensors
└── TCDecoder.ckpt
```

### Optional: int8 DiT

About 1.4 GB less VRAM. After one bf16 run has downloaded `dit.safetensors`, run from the ComfyUI folder:

```bash
python custom_nodes/deeh0pe-flashvsr-plus/convert_int8.py turbo   # or: base
```

Then select `weights = int8`.

## Nodes

### FlashVSR+ Loader

| Input | Description |
|---|---|
| `mode` | `turbo` or `base`. |
| `weights` | `bf16` or `int8`. |
| `implementation` | `own`: Triton kernel. `comfy`: ComfyUI attention, slower. `auto`: `own` when Triton and a CUDA or ROCm GPU are available. |

### FlashVSR+ Upscale

| Input | Default | Description |
|---|---:|---|
| `scale` | `4.0` | Upscale factor. |
| `temporal_compression` | `4` | Lower to `2` or `1` for large motion. Slower. |
| `color_correction` | off | Matches low-frequency color to the input. |
| `seed` | `1` | Noise seed. |
| `dit_tiled` / `dit_tile_size` / `dit_overlap` | off / 128 / 24 | DiT spatial tiles, in input pixels. |
| `vae_tiled` / `vae_tile_size` / `vae_overlap` | off / 128 / 24 | Decoder spatial tiles, in input pixels. |
| `cache_text_context` | on | Computes the text K/V once per run. |

An example workflow is in `example_workflow/`.

## Tips

- Out of VRAM: enable `dit_tiled` and `vae_tiled`; 128/24 is a safe start.
- All frames are held in memory, so split very long videos.

## Credits

FlashVSR+ by Ruchang Yao, Shi Guo, Junhao Zhuang, Mingde Yao, Xin Cai, Jiahao Zhan, Bin Fu, Xinyuan Chen, Yu Qiao and Tianfan Xue. [Project page](https://flashvsr.tech) · [Paper](https://arxiv.org/abs/2610.17552) · [Weights](https://huggingface.co/ruchangyao/FlashVSR_plus)

## License

Apache-2.0, see [LICENSE](LICENSE). The weights are distributed by their authors under their own terms.
