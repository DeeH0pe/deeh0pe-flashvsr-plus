<p align="center"><img src="assets/banner.svg" alt="FlashVSR+: video upscaling for ComfyUI" width="600"></p>

# FlashVSR+ for ComfyUI

Upscale videos in ComfyUI with [FlashVSR+](https://github.com/OpenImagingLab/FlashVSR_Plus), tuned for AMD GPUs with ROCm on Windows and tested on an RX 9070 XT.

It includes a Triton sparse attention kernel with RDNA4 tuning, and ComfyUI handles model loading and offloading, so it shares VRAM with the rest of your workflow.

> This repository is a modified, independently maintained fork of [FlashVSR+](https://github.com/OpenImagingLab/FlashVSR_Plus), originally developed by OpenImagingLab. It retains and adapts portions of the upstream implementation and model architecture for ComfyUI, alongside new integration code and additional inference optimizations, including AMD ROCm optimizations. The upstream source code is licensed under Apache-2.0. This project is not affiliated with, maintained by, or endorsed by OpenImagingLab or the original FlashVSR+ authors. Original code, research, and pretrained assets are credited to their respective authors and remain subject to their applicable licenses and terms.

## Highlights

- Tuned for AMD ROCm on Windows.
- ComfyUI model management, including DynamicVRAM.
- Memory-saving frame handling: input frames are upscaled on the GPU in 16-frame chunks and not stored, so longer clips fit in RAM.
- Triton sparse attention kernel, with ComfyUI attention as fallback.
- Spatial tiling, set separately for the DiT and the decoder.
- Optional int8 DiT weights.

## Changelog

### 1.0.4

- 🐛 Fix tile blending at the frame edges: with `vae_tiled` or `dit_tiled`, tile borders could show as hard steps near the edges of the video, now they blend smoothly up to the edge.
- 🐛 Fix the int8 conversion with `--models-directory`: the command from the error message converted the wrong folder and broke on paths with spaces, now it converts the folder the loader reads.
- 🐛 Fix Apple MPS and Intel XPU: the run failed at the first chunk because these devices have no float64, now it runs.
- 🐛 Fix incomplete int8 files: a missing layer weight was accepted and crashed during the run, now loading stops with an error naming the layer.
- 🐛 Fix cancelling during color correction: the remaining frames were still processed, now the run stops right away.
- 🐛 Fix the example workflow missing from ComfyUI's Templates: it now appears there.
- 🐛 Fix tile blending on very narrow videos: with `dit_tiled` or `vae_tiled` on a clip thinner than one tile, tiles blended over less than the set overlap, now they blend over the full overlap.
- 🐛 Fix an empty image batch: it failed with an unrelated tensor error after loading the model, now it stops right away with a clear message.
- 🗑️ Remove the forced MIOpen switch: FlashVSR+ now follows ComfyUI's cuDNN/MIOpen setting; on AMD RX 7000/9000 set `COMFYUI_ENABLE_MIOPEN=1` for full speed.
- ⚡ Info: decoding is about 10% faster with Triton.
- ⚡ Info: the decoder's MemBlock convolutions skip the channel concat and apply bias, residual and ReLU in one Triton pass.
### 1.0.3

- ✨ Update the Tiny Decoder to fp16: finer tone steps in bright areas, and ComfyUI's `--fp16-vae`, `--bf16-vae` and `--fp32-vae` flags now apply to it.
- ⚡ Info: about 35% faster per run.
- ⚡ Info: the decoder convolutions use Winograd kernels on AMD, padding after the last frame is no longer decoded, and the upscale and color correction run on the GPU.
- ⚡ Info: the LQ projection runs in fp16 as 2D convolutions, the DiT keeps its tokens in attention window order, and fixed attention masks are no longer scored.
- 💾 Info: about 25% less peak VRAM with 128 px tiles, so more fits next to FlashVSR+.
- 💾 Info: the weights are kept in bf16 and fp16 instead of float32, and the LQ projection handles one output frame at a time.
- 💾 Info: about 40% less peak RAM for the video frames than in 1.0.2 at the same settings, so longer clips fit before RAM runs out. Runs with `temporal_compression` 1 or color correction needed the most extra RAM and now save about 75%.
- 💾 Info: decoded chunks are blended straight into the output instead of being collected as a second full clip, and the upscaled input frames are no longer stored.
- 💾 Info: large resolutions need less VRAM without `dit_tiled` and with identical output: if the DiT's temporal cache does not fit in VRAM, it is kept in RAM, as long as total RAM use stays below 60%. Such runs need more RAM.

### 1.0.2

- 🐛 Fix RGBA input such as PNG sequences with transparency: it failed with a channel error, now the alpha channel is ignored.
- 🐛 Fix `implementation = auto` without a CUDA or ROCm GPU: it picked the Triton kernel and crashed, now it uses ComfyUI attention.
- 🐛 Fix the error for missing int8 weights: it now says to run the mode once with `bf16` and gives the path to `convert_int8.py`.
- 🐛 Fix the example workflow loading wrong values (`seed`, `dit_tiled` and later inputs) when the frontend restores widget values by name.
- 🐛 Fix decoder tile blending at scales such as 1.5 or 2.5: the blend now covers exactly the tile overlap, and the console shows the overlap that is actually used.
- 💾 Info: about 50% less peak system RAM, so longer clips fit before RAM runs out.
- 💾 Info: the upscaled input frames are stored once in bf16 and fetched per 16-frame chunk instead of being held as several full float32 copies; decoding and the final image conversion also run chunk by chunk.

### 1.0.1

- ✨ Support ComfyUI model management: FlashVSR+ is loaded, offloaded and freed like any other ComfyUI model, DynamicVRAM included, so it shares VRAM with the rest of the workflow.
- ✨ Add loader input `implementation` to choose the attention backend: `own` is the fast Triton kernel, `comfy` uses ComfyUI attention (several times slower, no Triton needed), `auto` picks `own` when possible.
- 🗑️ Remove the `einops` requirement: one package less to install.
- 🐛 Fix blank areas and huge tile counts with large tile overlaps: the overlap is now capped at half a tile.
- 🐛 Fix the missing `control after generate` option on `seed`: the seed can now be randomized or incremented per run.
- 💾 Info: about 30% less peak VRAM, so larger tiles or resolutions fit on the same GPU.
- 💾 Info: the Tiny Decoder copies its temporal memory instead of keeping views of whole activations and runs its full-resolution output layers on two frames at a time; the noise stays in RAM and only the current chunk goes to the GPU.
- ⚡ Info: about 18% faster per run.
- ⚡ Info: the Tiny Decoder runs its per-frame layers before and after the temporal blocks on whole frame groups instead of frame by frame.

### 1.0.0

- ✨ Add FlashVSR+ Loader and Upscale nodes: one-step video upscaling with spatial tiling, optional int8 DiT weights and ROCm support on Windows.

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
| `scale` | `4.0` | Upscale factor. |
| `temporal_compression` | `4` | Lower to `2` or `1` for large motion. Slower. |
| `color_correction` | off | Matches low-frequency color to the input. |
| `seed` | `1` | Noise seed. |
| `dit_tiled` / `dit_tile_size` / `dit_overlap` | off / 128 / 24 | DiT spatial tiles, in input pixels. Lowers quality, use only as a last resort. |
| `vae_tiled` / `vae_tile_size` / `vae_overlap` | off / 128 / 24 | Decoder spatial tiles, in input pixels. |
| `cache_text_context` | on | Computes the text K/V once per run. |

An example workflow is in `example_workflows/` and appears in ComfyUI under Templates.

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
