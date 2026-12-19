#!/usr/bin/env bash
# Resumable post-processing wrapper for pre-demos/2026-12-19 15-42-03.mp4 (2h 04m 31s)
# Uses the optimized workspace binary (./target/release/vidboost) with VA-API encode + HW decode (hwdecode=1)
# and delegates sleep-inhibit, logging, retries, and chunk resume to scripts/run_full.sh.
#
# Usage:
#   ./scripts/process_2hr.sh               # default: 1440-fsr1 (sharpest YouTube 1440p60, ~2h 49m, ~25 GB)
#   ./scripts/process_2hr.sh 1440-sgsr     # ~2h 37m, ~25 GB final (fast 1440p60)
#   ./scripts/process_2hr.sh 1080-sgsr     # ~2h 07m, ~22-32 GB final (best 1080p60 speed+sharpness)
#   ./scripts/process_2hr.sh 1080-fsr1     # ~2h 20m, ~21 GB final (sharpest 1080p60)
#   ./scripts/process_2hr.sh 1080-none     # ~1h 55m, ~20 GB final (fastest 1080p60)
#
# Press Ctrl+C anytime to pause; re-run the exact same command to resume finished chunks.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-1440-fsr1}"
INPUT="${INPUT:-$ROOT/pre-demos/2026-12-19 15-42-03.mp4}"
BIN="${VIDBOOST:-$ROOT/target/release/vidboost}"

if [[ ! -x "$BIN" ]]; then
  echo "ERROR: $BIN not found. Run: cargo build --release --workspace" >&2
  exit 1
fi
if [[ ! -f "$INPUT" ]]; then
  echo "ERROR: input video not found: $INPUT" >&2
  exit 1
fi

EXTRA=()
case "$MODE" in
  1080-none)
    OUT="$ROOT/pre-demos/2026-12-19_15-42-03_1080p60_none.mp4"
    WORK="$ROOT/vidboost_work_1080_none"
    EXTRA=(--upscale none --qp 23)
    ;;
  1080-sgsr)
    OUT="$ROOT/pre-demos/2026-12-19_15-42-03_1080p60_sgsr.mp4"
    WORK="$ROOT/vidboost_work_1080_sgsr"
    EXTRA=(--upscale sgsr --sharpness 0.25 --qp 23)
    ;;
  1080-fsr1)
    OUT="$ROOT/pre-demos/2026-12-19_15-42-03_1080p60_fsr1.mp4"
    WORK="$ROOT/vidboost_work_1080_fsr1"
    EXTRA=(--upscale fsr1 --sharpness 0.25 --qp 23)
    ;;
  1440-sgsr)
    OUT="$ROOT/pre-demos/2026-12-19_15-42-03_1440p60_sgsr.mp4"
    WORK="$ROOT/vidboost_work_1440_sgsr"
    EXTRA=(--out-res 2560x1440 --upscale sgsr --sharpness 0.25 --qp 24)
    ;;
  1440-fsr1)
    OUT="$ROOT/pre-demos/2026-12-19_15-42-03_1440p60_fsr1.mp4"
    WORK="$ROOT/vidboost_work_1440_fsr1"
    EXTRA=(--out-res 2560x1440 --upscale fsr1 --sharpness 0.25 --qp 24)
    ;;
  *)
    echo "Usage: $0 [1440-fsr1|1440-sgsr|1080-sgsr|1080-fsr1|1080-none]" >&2
    exit 2
    ;;
esac

# Preflight free space check (need ~55-65 GB peak for chunks + final join)
FREE_GB="$(df -BG "$ROOT" | awk 'NR==2 {gsub(/G/,"",$4); print $4}')"
echo "[process_2hr] mode=$MODE | free=${FREE_GB}GB"
echo "[process_2hr] input : $INPUT"
echo "[process_2hr] output: $OUT"
echo "[process_2hr] work  : $WORK"
if [[ "$FREE_GB" -lt 60 ]]; then
  echo "WARNING: less than 60 GB free on $ROOT (${FREE_GB} GB). Peak chunks + final MP4 may need 50-65 GB." >&2
fi

exec env \
  VIDBOOST="$BIN" \
  INPUT="$INPUT" \
  OUTPUT="$OUT" \
  AUDIO="$INPUT" \
  WORK="$WORK" \
  BACKEND=vulkan \
  ENCODER="${ENCODER:-vaapi}" \
  HWDECODE="${HWDECODE:-1}" \
  WORKERS="${WORKERS:-2}" \
  CHUNK="${CHUNK:-30}" \
  FPS=60 \
  "$ROOT/scripts/run_full.sh" "${EXTRA[@]}"
