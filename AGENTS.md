# AGENTS.md

ComfyUI custom nodes for FlashVSR+. The ComfyUI repository's `AGENTS.md` also applies.

## Target

- Optimize for Windows + AMD ROCm (HIP, gfx1201) first. NVIDIA and Linux must keep working; do not tune for them.
- Serial execution only. No parallel decoder, batched DiT tiles or multi-stream paths.

## Layout

- `nodes.py`: Loader and Upscale nodes, tiling, VRAM estimates (`_dit_memory`, `_decoder_memory`).
- `video.py`: frame expansion/merge, color correction.
- `models/`: DiT, sparse mask, Triton kernel (`triton_attention.py`), Tiny Decoder.
- `convert_int8.py`: bf16 → int8 ConvRot DiT conversion.

## Memory and models

- ComfyUI owns loading, offloading and VRAM policy (`CoreModelPatcher`, `load_models_gpu`, DynamicVRAM). No own offload, pinning, `empty_cache`, OOM retry or persistent caches.
- Per-run state (LQ caches, K/V caches, decoder memory) is created per call and passed explicitly.
- Recalibrate `_dit_memory` / `_decoder_memory` when a change moves the measured peak.
- `implementation`: `own` = Triton kernel, `comfy` = ComfyUI attention. Keep both paths working.
- Do not apply `ck.rms_rope`: QK RMSNorm here spans the full 1536 dim, not per head.

## Performance work

- Keep a change only if measured faster or leaner; record dead ends in the commit body.
- Compare outputs against the previous version (bit-identical, or report max abs / PSNR).
- Tests stay short: turbo bf16, tiles 128/24, `set_per_process_memory_fraction(0.65)`.
- Never run GPU tests while ComfyUI is running.
- After kernel changes, time the second run (Triton compile).

## Nodes and example workflow

- Any change to node inputs, outputs, defaults or names updates `example_workflows/flashvsr_plus_example_workflow.json` in the same commit.
- New inputs get defaults; keep existing workflows loading.

## Commits

- English. Subject: one short line; release commits follow the history pattern.
- One commit per logically distinct change; all files of one fix in one commit.
- Body sections, in order:
  - `## Problem`: one terse bullet per finding; docs/metadata drift counts.
  - `## Fix`: one bullet per change, mirroring the Problem order.
  - `## Summary`: files changed, new tests + pass count, API/behavior impact ("none" if none).
- Docs/metadata-only commits need no body sections.

## Changelog (`README.md`)

- Only user-relevant changes; one entry per fix, feature or removal, and per version one speed/VRAM/RAM entry per component (DiT, decoder): extend an existing entry, never add a similar line. Each at most one rendered line (~90 characters), emoji first (✨ new, ⚡ faster, 💾 less VRAM, 🐛 fix, 🗑️ removed), then a verb: `Fix`, `Add`, `Support`, `Remove` or `Update`; gains share one `Info:` line per version, last, percentages only; no legend in the README. Each entry says what changes for the user: what broke, what a new input does, what changed for speed or memory. No implied words ("now it runs").
- Speed and VRAM changes as a rounded percentage only, no measured values or test setup.
- No entries for changes to `.md` files.
- Remove stale instructions and deprecated sections when behavior changes. No duplicate explanations, no empty categories.

## Size limits

- This file: 335–535 words, under 150 lines. Replace, never append.
- `README.md`: at most 1000 words, the `## Changelog` section not counted; no dev docs, history or personal paths.
- Verify with `wc -w -l AGENTS.md` and `awk '/^## /{c=($0=="## Changelog")} !c' README.md | wc -w`.
