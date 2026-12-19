---
title: Fix ChronoSR handover v3.0 issues
date: 2026-12-19
status: done
---

# Fix ChronoSR handover v3.0 issues

## Summary

Fix Priority 1 high-motion blocky/stair-step tearing in `vidboost/src/gpu.rs`, Priority 2 `--live` ALSA hang / PulseAudio duration drift and PipeWire audio detection, and Priority 3 `--live` default QP (23) and MJPEG color-range normalization in `vidboost/src/lib.rs`. Priority 4 is already committed in `3fd5ea8`.

## Reason

Resolve remaining open bugs in `HANDOVER.md` section 6 verified against `chronosr_handoff_v3.zip` snapshots (`02_interp_1080p60_sgsr_highmotion.png`, `07_live_odd_highmotion.png`) and `handoff/diagnostics.txt`.

## Scope

- In scope:
  - `vidboost/src/gpu.rs`: tighten `occ_thresh` (`min(2.5 + 0.08 * v_len, 6.0)`) and add `flow_spread` discontinuity + midpoint photometric fallback in `gather_quad_flow`/`eval_pixel_flow`; replace nearest-neighbor `sh_flow` lookup in `tile_fill_y` with bilinear interpolation across coherent 2x2 quads plus boundary best-candidate selection and discontinuity fallback; add median consensus candidates/penalty in `mid_init_l1`, include median candidate in `mid_refine_l1`, run 2 `mid_refine_l1` ping-pong passes in `estimate()` with zero extra textures, raise `dp_l3.range` 10->12 and `dp_l1.lambda` 4->5.
  - `vidboost/src/lib.rs`: initialize `InterpEngine` before spawning `cap`/`enc` in `run_live_capture`; add `-shortest` to `spawn_nv12_encoder` when `audio_live.is_some()`; add bounded encoder wait + Unix `SIGINT` graceful fallback before hard kill in `run_live_capture`; route auto-detected Linux `hw:`/`plughw:` audio devices to matching PipeWire/PulseAudio source via `pactl` when available; default `cfg.qp` to `23` in `--live` mode when `--qp` is omitted (update `print_usage`); normalize V4L2 `mjpeg` color range with `scale=in_range=pc:out_range=tv` before `format=nv12`; add unit tests for new helpers and CLI defaults.
- Out of scope: `HANDOVER.md`/`README.md` edits, `vidboost-gui/`, `web/`, unpacking `chronosr_handoff_v3.zip` into repo, running tests or benchmarks.

## Files Affected

| File | Change |
| --- | --- |
| `vidboost/src/gpu.rs` | Tighten occlusion threshold, add flow spread discontinuity and midpoint photometric fallback, replace nearest-neighbor `tile_fill_y` lookup with coherent bilinear interpolation + boundary best-candidate selection, add median consensus in `mid_init_l1`/`mid_refine_l1`, run 2 `mid_refine_l1` ping-pong passes, tune `dp_l3.range` and `dp_l1.lambda`. |
| `vidboost/src/lib.rs` | Init `InterpEngine` before spawning `cap`/`enc`, add `-shortest` for live audio, add bounded encoder wait + Unix `SIGINT` fallback, map Linux `hw:`/`plughw:` to PipeWire/PulseAudio via `pactl`, default `--live` QP to 23 + update `print_usage`, normalize V4L2 `mjpeg` range to `tv`, add unit tests. |

## Steps

1. [x] Parallel batch:
   - Fix high-motion tearing and stair-stepping in `vidboost/src/gpu.rs` (model: `codex` / `gpt-6.3-astra`, `reasoningEffort=medium`)
   - Fix `--live` audio hang/duration drift, PipeWire detection, live default QP, and MJPEG color-range normalization + unit tests in `vidboost/src/lib.rs` (model: `claudeAgent` / `claude-sonnet-5-5`, `effort=medium`)
2. [x] Read-only review of diff against plan (model: `claudeAgent` / `claude-opus-5-5`, `effort=medium`)
3. [x] Apply review fixes if any (by work type) and update plan status to `done` (model: `antigravity` / `gemini-4-neon`, `thought_level=medium`)

## Side Effects

- Stronger fallback blending on extreme motion discontinuities trades blocky tearing for soft co-located blend on unmatchable edges.
- `--live` without `--qp` uses QP 23 instead of 20 (pass `--qp 20` to restore previous bitrate).
- Linux `--live` with `hw:`/`plughw:` without explicit `--audio-backend alsa` prefers PipeWire/PulseAudio source when active.
- V4L2 `mjpeg` live capture outputs normalized `tv` limited-range NV12 matching `cfg.color.range`.

## Notes

- Priority 4 pending `vidboost/src/gpu.rs` diff from `HANDOVER.md` is already committed in `3fd5ea8`.
- Keep WGSL `flt` (`f16`/`f32`) alias compatibility and zero extra GPU textures.
- Opus review findings resolved: gated `mid_perr > 0.08` fallback in `gpu.rs` with `(spread > 2.0 || min_err > 1.5)` (`codex` / `gpt-6.3-astra`); tightened `wait_live_encoder` SIGINT flag to Unix post-SIGINT exit only, added `LC_ALL=C` + `alsa.device` matching in `lib.rs`, and used `is_ok_and` (`claudeAgent` / `claude-sonnet-5-5`).
