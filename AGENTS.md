# AGENTS.md

FlashVSR+ as ComfyUI custom nodes. The ComfyUI repository's `AGENTS.md` also
applies; this file adds the rules for this repository.

## Scope

- Primary target is Windows with AMD ROCm (HIP, gfx1201). Optimize for that
  first; NVIDIA and Linux must keep working but are not tuned.
- Loading, offloading and VRAM policy belong to ComfyUI (`CoreModelPatcher`,
  `load_models_gpu`, DynamicVRAM). Do not add own offload, pinning,
  `empty_cache` or OOM-retry code.
- The Tiny Decoder runs serially. Do not add parallel or batched-tile paths.
- Speed changes are kept only when measured. Tests stay short: tiles 128/24,
  no GPU runs while ComfyUI is running.

## Nodes and example workflow

- Any change to node inputs, outputs, defaults or names must update
  `example_workflow/flashvsr_plus_example_workflow.json` in the same commit.
- Keep node changes backward compatible; new inputs get defaults.

## Commit conventions

Commit messages are in **English**. Subject: one short line (release
commits follow the pattern used in the history).
Create one commit per logically distinct change, grouping all files
required for the same fix into a single commit and separating
unrelated changes into separate commits.

The body uses three sections, in this order:

- **`## Problem`**: what was wrong before (one terse bullet per finding;
  docs/metadata drift counts as a problem).
- **`## Fix`**: what changed (one bullet per change; mirror the Problem
  order where the items correspond).
- **`## Summary`**: files changed, new tests + pass count, and the
  API/behavior impact ("none" if none).

Docs/metadata-only commits do not need the body sections.

## Changelog

- The changelog in `README.md` lists only selected, user-relevant changes,
  not the unfiltered commit history.
- One user-facing line per change, legend emoji first; no internals.
- Changes to the `.md` documentation files themselves never get a
  changelog entry.
- Remove stale instructions and deprecated sections when behavior changes.
  Do not keep duplicate explanations or empty changelog categories.

## Size limits

- This file: 335–535 words, under 150 lines. Replace, never append.
- `README.md`: same limits; no dev docs, history or personal paths.
- Verify with `wc -w -l AGENTS.md README.md`.
