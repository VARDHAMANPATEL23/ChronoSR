---
title: Fix remaining blocky/chunky flow artifacts and macOS live capture pacing
date: 2026-12-19
status: done
---

# Fix remaining blocky/chunky flow artifacts and macOS live capture pacing

## Summary

Eliminate 32x32/8x8 blocky chunks in `vidboost/src/gpu.rs` via L3/L2 Jacobi smoothing, midpoint-to-directional flow consistency, and non-stealing boundary selection; fix macOS `avfoundation` pixel format, frame pacing, and `prep_samples` GPU timing in `vidboost/src/lib.rs` and `vidboost/src/gpu.rs`.

## Reason

Cropped inspection of `temp/repro_n73.png` and `repro_odd_1.png` showed remaining 32x32 L3 outlier chunks and 8x8 flat-background-to-flat-background false matches bypassing `|ya-yb|`. Live macOS capture test showed `yuv420p` warning, ~1450 fps burst duplicate flooding, and inflated `prep` average on static frames.

## Scope

- In scope:
  - `vidboost/src/gpu.rs`:
    1. Add tiny L3 scratch texture (`flow_l3_tmp`, `bw3 x bh3`) and run 2 `refine_jacobi` passes at L3 + 2nd `refine_jacobi` pass at L2 in `dispatch_dir` to remove 32x32 L3 outlier islands before upsampling.
    2. In `eval_pixel_flow`, include midpoint-to-directional disagreement (`length(vec2<f32>(v - f_at_0))` in `err_0`, `length(vec2<f32>(v + b_at_1))` in `err_1`) with zero extra texture fetches so rogue vectors teleporting into uniform regions fail even when `|ya - yb| == 0`.
    3. Raise `reg` from `0.0020` to `0.012` in `eval_pixel_flow` and add spatial-distance + `sh_fb` reliability penalty in `tile_fill_y` boundary candidate scoring so flat-background neighbors cannot steal foreground silhouette pixels.
    4. Add `pub prep_samples: u64` to `GpuPassTimings` and increment on `ts_prep_pending`.
  - `vidboost/src/lib.rs`:
    1. In macOS `avfoundation` branch of `run_live_capture`, pass `-pixel_format nv12` before `-i` and extract/use `build_macos_avfoundation_vf_filter(in_fps, sw, sh)` emitting `fps={in_fps},scale={sw}:{sh},format=nv12` so `avfoundation` paces frames at `in_fps` without `yuv420p` fallback warning.
    2. Update `format_gpu_timings` to divide `st.prep_ms` by `st.prep_samples.max(1) as f64`.
    3. Add unit tests for `build_macos_avfoundation_vf_filter` and `format_gpu_timings` with `warp_a_samples == 0`.
- Out of scope: `vidboost-gui/`, `web/`, `HANDOVER.md`, committing changes.

## Files Affected

| File | Change |
| --- | --- |
| `vidboost/src/gpu.rs` | Add `flow_l3_tmp`, L3/L2 Jacobi passes, midpoint-to-directional flow consistency, `reg`/boundary scoring updates, `prep_samples` tracking |
| `vidboost/src/lib.rs` | Add `-pixel_format nv12`, `build_macos_avfoundation_vf_filter`, `prep_samples` divisor in `format_gpu_timings`, unit tests |

## Steps

1. [x] Parallel batch:
   - Fix L3/L2 Jacobi smoothing, midpoint-to-directional consistency, boundary scoring, and `prep_samples` in `vidboost/src/gpu.rs` (model: `codex` / `gpt-6.3-astra`, `reasoningEffort=medium`)
   - Fix macOS `avfoundation` `-pixel_format nv12` + `fps` pacing, `format_gpu_timings` `prep_samples`, and unit tests in `vidboost/src/lib.rs` (model: `claudeAgent` / `claude-sonnet-5-5`, `effort=medium`)
2. [x] Read-only review of diff against plan (model: `claudeAgent` / `claude-opus-5-5`, `effort=medium`)
3. [x] Apply review fixes if any and mark plan `done` (model: `antigravity` / `gemini-4-neon`, `thought_level=medium`)

## Side Effects

- Adds one tiny `bw3 x bh3` (`~8 KB` at 1080p) L3 scratch texture and ~0.1-0.4 ms Jacobi smoothing.
- macOS `avfoundation` explicitly requests `nv12` and caps rawvideo output to `in_fps`.

## Notes

- User loading PS5 game (~5 min wait) for real 60s capture verification after fixes.
- Opus review passed with no blockers (WGSL f16/f32 valid, zero bind-group aliasing).
- Tuning note: watch uniform pans for false occlusion from 2px L1 directional quantization in `|v - f_at_0|` / `|v + b_at_1|`; add ~1px deadzone if needed after PS5 verification.
- `tile_fill_y` uses constant `0.03` non-nearest bias; `vidboost-gui/src/main.rs:1775` still divides `prep_ms` by `warp_a_samples` (out of scope).
