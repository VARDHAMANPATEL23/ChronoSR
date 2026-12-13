#!/usr/bin/env bash
set -euo pipefail

# Simple local Mac terminal runner using RIFE on Apple Silicon Metal (MPS) + VideoToolbox.
# Usage:
#   ./scripts/mac_rife.sh <input.mp4> [output.mp4] [extra colab_rife.py flags...]
# Example:
#   ./scripts/mac_rife.sh pre-demos/2026-12-07_22-10-26_clean.mp4
#   ./scripts/mac_rife.sh input.mp4 output_60fps.mp4 --vt-q 72 --batch 6

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY_BIN="$ROOT/.venv-mac/bin/python"

if [ ! -x "$PY_BIN" ]; then
  echo "Run ./scripts/mac_setup.sh first." >&2
  exit 1
fi

if [ $# -lt 1 ]; then
  echo "Usage: $0 <input.mp4> [output.mp4] [extra colab_rife.py args...]" >&2
  exit 2
fi

INPUT="$1"
shift

OUT_ARGS=()
if [ $# -ge 1 ] && [[ "$1" != -* ]]; then
  OUT_ARGS=(-o "$1")
  shift
fi

WORK_NAME="$(basename "${INPUT%.*}" | tr ' ' '_')"
exec "$PY_BIN" "$ROOT/scripts/colab_rife.py" \
  -i "$INPUT" \
  "${OUT_ARGS[@]}" \
  --work "$ROOT/rife_work_${WORK_NAME}" \
  --encoder auto \
  --vt-q 68 \
  --scale 1.0 \
  --batch 8 \
  --chunk 60 \
  "$@"
