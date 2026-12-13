#!/usr/bin/env bash
set -euo pipefail

# Native macOS VideoToolbox (Apple Neural Engine + GPU) 30->60fps interpolator.
# Auto-compiles scripts/mac_vt.swift on macOS 15.4+ with zero Python dependencies.
#
# Usage:
#   ./scripts/mac_vt.sh <input.mp4> [output.mp4] [extra mac_vt flags...]
# Example:
#   ./scripts/mac_vt.sh 2026-12-07_22-10-26_clean.mp4 temp/test_vt_60s.mp4 --start 310 --limit 60

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC="$ROOT/scripts/mac_vt.swift"
BIN="$ROOT/.build/mac_vt"

if [ $# -lt 1 ]; then
  echo "Usage: $0 <input.mp4> [output.mp4] [extra mac_vt args...]" >&2
  exit 2
fi

if ! command -v swiftc >/dev/null 2>&1; then
  echo "ERROR: swiftc not found. Run: xcode-select --install" >&2
  exit 1
fi

mkdir -p "$ROOT/.build"
if [ ! -x "$BIN" ] || [ "$SRC" -nt "$BIN" ]; then
  echo "==> Compiling native Apple VideoToolbox CLI ($BIN)..."
  swiftc -O -parse-as-library "$SRC" -o "$BIN"
fi

INPUT="$1"
shift

OUT_ARGS=()
if [ $# -ge 1 ] && [[ "$1" != -* ]]; then
  OUT_ARGS=(-o "$1")
  shift
fi

exec "$BIN" -i "$INPUT" "${OUT_ARGS[@]}" "$@"
