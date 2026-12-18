<p align="center"><img src="assets/banner.svg" alt="FlashVSR+: video upscaling for ComfyUI" width="600"></p>

# FlashVSR+ for ComfyUI

Upscale videos in ComfyUI with [FlashVSR+](https://github.com/OpenImagingLab/FlashVSR_Plus), tuned for AMD GPUs with ROCm on Windows and tested on an RX 9070 XT.

It includes a Triton sparse attention kernel with RDNA4 tuning, and ComfyUI handles model loading and offloading, so it shares VRAM with the rest of your workflow.

> This repository is a modified, independently maintained fork of [FlashVSR+](https://github.com/OpenImagingLab/FlashVSR_Plus), originally developed by OpenImagingLab. It retains and adapts portions of the upstream implementation and model architecture for ComfyUI, alongside new integration code and additional inference optimizations, including AMD ROCm optimizations. The upstream source code is licensed under Apache-2.0. This project is not affiliated with, maintained by, or endorsed by OpenImagingLab or the original FlashVSR+ authors. Original code, research, and pretrained assets are credited to their respective authors and remain subject to their applicable licenses and terms.

## Highlights

- Tuned for AMD ROCm on Windows.
- ComfyUI model management, including DynamicVRAM.
- Memory-saving frame handling: input frames are upscaled on the GPU in 16-frame chunks, so longer clips fit in RAM.
- Triton sparse attention kernel, with ComfyUI attention as fallback.
- Spatial tiling, set separately for the DiT and the decoder.
- Optional int8 DiT weights.

## Changelog

### 1.0.5

- 🐛 Fix Save Video failing on odd output sizes such as x2.5.
- 🐛 Fix the previous decoded chunk staying in VRAM while the next one decodes.
- 🐛 Fix the DiT K/V cache spilling into shared GPU memory at large output sizes.
- 🐛 Fix too large DiT tiles filling the RAM: the run stops with a dit_tile_size that fits.
- 🐛 Fix later DiT tiles keeping less K/V cache in RAM and spilling into shared GPU memory.
- 🐛 Fix the DiT progress bar reaching 100% while the GPU still runs the DiT.
- ✨ Add `resize_factor` to downscale the input before upscaling, saves VRAM on large videos.
- ✨ Add `trim_video` to the example workflow to upscale only a part of the video.
- ✨ Add a decoding progress bar to the node and the console, it restarts after the DiT.
- ⚡ Update the Tiny Decoder: with Triton, bias, residual and ReLU run in one fused pass.
- ⚡ Update CPU/GPU frame copies to run while the GPU works instead of stalling it.
- ⚡ Update the DiT: fewer copies in the sparse attention, fused FFN step with bf16 weights.
- ⚡ Update the decoder to skip most of the padding on sizes off the 128 px grid.
- ⚡ Update tiled DiT runs to compute the text K/V once instead of for every tile.
- ⚡ Update the DiT: with Triton, Q/K norm and RoPE run in one fused pass.
- ⚡ Info: about 10% faster decoding, about 7% faster DiT with bf16, about 9% faster overall.

### 1.0.4

- 🐛 Fix hard tile borders at video edges and on narrow clips.
- 🐛 Fix int8 conversion with `--models-directory` converting the wrong folder.
- 🐛 Fix Apple MPS and Intel XPU failing at the first chunk.
- 🐛 Fix incomplete int8 files crashing mid-run.
- 🐛 Fix cancelling during color correction.
- 🐛 Fix the example workflow missing from ComfyUI's Templates.
- 🐛 Fix an empty image batch failing with an unrelated tensor error.
- 🗑️ Remove the forced MIOpen switch: on AMD RX 7000/9000 set `COMFYUI_ENABLE_MIOPEN=1`.

### 1.0.3

- ✨ Update the Tiny Decoder to fp16: finer highlights; ComfyUI's `--*-vae` flags apply.
- ⚡ Info: about 35% faster, 25% less VRAM, 40% less RAM: Winograd decoder, bf16/fp16 weights.

### 1.0.2

- 🐛 Fix RGBA input such as PNGs with transparency failing with a channel error.
- 🐛 Fix `implementation = auto` crashing without a CUDA or ROCm GPU.
- 🐛 Fix the missing int8 weights error.
- 🐛 Fix the example workflow loading wrong values when widgets restore by name.
- 🐛 Fix decoder tile blending at fractional scales.
- 💾 Info: about 50% less peak RAM: input frames stored once in bf16, fetched per chunk.

### 1.0.1

- ✨ Support ComfyUI model management: loading, offloading and DynamicVRAM.
- ✨ Add loader input `implementation`: `own` Triton kernel, `comfy` ComfyUI attention.
- 🗑️ Remove the `einops` requirement.
- 🐛 Fix blank areas with large tile overlaps.
- 🐛 Fix the missing `control after generate` option on `seed`.
- ⚡ Info: about 18% faster and 30% less VRAM: the Tiny Decoder batches its per-frame layers.

### 1.0.0

- ✨ Add FlashVSR+ Loader and Upscale nodes: one-step tiled video upscaling, int8, ROCm.

## Requirements

- ComfyUI 0.38.0 or newer with `comfy-kitchen`.
- A GPU. Tested on an AMD RX 9070 XT (ROCm on Windows). NVIDIA and Linux should work but are untested. Feedback is welcome.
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

With `--models-directory`, add the `FlashVSR_Plus` folder as a second argument; the loader's error message shows the full command. Then select `weights = int8`.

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
| `scale` | `4.0` | Upscale factor; odd output sizes are rounded up to even. |
| `temporal_compression` | `4` | Lower to `2` or `1` for large motion. Slower. |
| `color_correction` | off | Matches low-frequency color to the input. |
| `seed` | `1` | Noise seed. |
| `dit_tiled` / `dit_tile_size` / `dit_overlap` | off / 128 / 24 | DiT spatial tiles, in input pixels. Lowers quality, use only as a last resort. |
| `vae_tiled` / `vae_tile_size` / `vae_overlap` | off / 128 / 24 | Decoder spatial tiles, in input pixels. |
| `cache_text_context` | on | Computes the text K/V once per run. |
| `resize_factor` | `1.0` | Downscales the input first (area), e.g. `0.5` for 1080p. `scale` and tile sizes apply to the result. |

An example workflow is in `example_workflows/` and appears in ComfyUI under Templates. Its Trim Video box upscales only a part of the video: turn on `trim_video` and set `trim_start_time` and `duration` in seconds (`0` = to the end).

## Tips

- On AMD RX 7000/9000 GPUs, start ComfyUI with the environment variable `COMFYUI_ENABLE_MIOPEN=1`: the LQ projection and the decoder run several times faster.
- Out of VRAM: enable `vae_tiled` first; 128/24 is a safe start.
- The DiT's temporal cache moves to RAM by itself when VRAM is too small, up to 60% total RAM use. Close other programs if RAM is nearly full, otherwise part of the cache stays in VRAM.
- Use `dit_tiled` only if it still runs out of VRAM. It lowers quality because the DiT processes each tile without seeing the rest of the frame. Use the largest `dit_tile_size` that fits.
- All frames are held in memory, so split very long videos.

## Credits

FlashVSR+ by Ruchang Yao, Shi Guo, Junhao Zhuang, Mingde Yao, Xin Cai, Jiahao Zhan, Bin Fu, Xinyuan Chen, Yu Qiao and Tianfan Xue. [Project page](https://flashvsr.tech) · [Paper](https://arxiv.org/abs/2610.17552) · [Weights](https://huggingface.co/ruchangyao/FlashVSR_plus)

## License

Apache-2.0, see [LICENSE](LICENSE). The weights are distributed by their authors under their own terms.
