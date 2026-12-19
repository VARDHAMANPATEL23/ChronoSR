---
title: Gate input thread_queue_size for FFmpeg 9+
date: 2026-12-19
status: done
---

# Gate input thread_queue_size for FFmpeg 9+

## Summary

Omit input-side `-thread_queue_size` when FFmpeg major version >= 9 (or git master `N-*`) across live capture and live audio inputs in `vidboost/src/lib.rs`.

## Reason

FFmpeg 9.1 removed `-thread_queue_size` as input option (muxer-only now), causing `--live` capture and audio inputs to fail with exit status 234 on macOS/FFmpeg 9+.

## Scope

- In scope: `vidboost/src/lib.rs` (version parser + `OnceLock` cache, gate all 4 input `-thread_queue_size` sites in `spawn_nv12_encoder` and `run_live_capture`, add unit test).
- Out of scope: other FFmpeg flags, `gpu.rs`, `vidboost-gui/`, `web/`, running tests.

## Files Affected

| File | Change |
| --- | --- |
| vidboost/src/lib.rs | Parse and cache FFmpeg version via `OnceLock`, gate 4 input `-thread_queue_size` sites, add unit test |

## Steps

1. [x] Gate input `-thread_queue_size` on FFmpeg < 9 and add unit test in `vidboost/src/lib.rs` (model: `codex` / `gpt-6.3-astra`, `reasoningEffort=medium`)
2. [x] Read-only review of diff against plan (model: `claudeAgent` / `claude-opus-5-5`, `effort=medium`)
3. [x] Apply review fixes if any and mark plan `done` (model: `antigravity` / `gemini-4-neon`, `thought_level=medium`)

## Side Effects

FFmpeg 8 and older retain existing `-thread_queue_size` flags; FFmpeg 9+ omits input `-thread_queue_size` cleanly.

## Notes

Verified `ffmpeg -h full` on FFmpeg 9.1 confirms `-thread_queue_size` is muxer-only while `-use_wallclock_as_timestamps` and `-shortest` remain valid.

Opus review passed with no blockers; date-style/N-* snapshot builds safely omit input `-thread_queue_size`.
