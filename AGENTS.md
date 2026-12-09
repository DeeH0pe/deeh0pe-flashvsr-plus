# AGENTS.md

ComfyUI custom nodes for FlashVSR+ video upscaling: Loader and Upscale nodes in `nodes.py`, the DiT, sparse attention and Tiny Decoder in `models/`, frame handling in `video.py`.

Follow the ComfyUI [`AGENTS.md`](../../AGENTS.md) (`ComfyUI/AGENTS.md`) as the base rules. This file adds only what is specific to FlashVSR+.

## Code growth

- Put new logic in the file that owns the concept (`nodes.py`, `models/`, `video.py`, `convert_int8.py`). Add a module only when none owns it.
- A change should keep the line count flat or lower. A net increase needs a user-visible reason.
- Copy ComfyUI code only to optimize it. Name the source function and keep the math. Delete the copy when it no longer wins.
- Do not look up upstream FlashVSR code unless the user asks for it.
- One fast path plus at most one fallback per operation. Remove a path once measurements show it never wins.

## Platform

- Tune for Windows with AMD ROCm on gfx1201 (RX 9070 XT). Keep NVIDIA, Linux, CPU, MPS and XPU running.

## Models and memory

- ComfyUI loads, offloads and frees both models through `CoreModelPatcher` and `load_models_gpu`, DynamicVRAM included. The one local placement decision is the DiT K/V cache, which moves to RAM within `CACHE_RAM_LIMIT` when VRAM is short.
- Per-run state (LQ frames, K/V caches, decoder memory) lives for one `execute` call and is passed explicitly.
- `_dit_memory`, `_decoder_memory` and `_frame_memory` in `nodes.py` are measured on gfx1201; re-measure them when a change moves the peak.
- `implementation` selects attention: `own` is the Triton kernel in `models/triton_attention.py`, `comfy` is ComfyUI attention, `auto` picks `own` when Triton and a CUDA/ROCm GPU are present. Keep `own` and `comfy` working; add no third attention path.
- QK RMSNorm spans the full 1536-dim hidden state, so both paths keep `operations.RMSNorm`; per-head `ck.rms_rope` does not match it.
- Keep `convert_int8.py` and the int8 loading path in step.

## Nodes

- A change to node inputs, outputs, defaults or names updates `example_workflows/flashvsr_plus_example_workflow.json` and the README node tables in the same commit.

## Tests

- Run `python -m pytest custom_nodes/FlashVSR_Plus/tests` from the ComfyUI root with the ComfyUI venv.
- Fix bugs test-first: add a test to `tests/test_regressions.py` that fails for the bug, then make it pass. No test-only hooks in production code.
- Run GPU workloads only while ComfyUI is stopped.

## Size limits

- This file: at most 580 words, under 150 lines. Replace, never append.
- `README.md`: at most 1000 words, the `## Changelog` section not counted; no dev docs, history or personal paths.
- Verify with `wc -w -l AGENTS.md` and `awk '/^## /{c=($0=="## Changelog")} !c' README.md | wc -w`.
