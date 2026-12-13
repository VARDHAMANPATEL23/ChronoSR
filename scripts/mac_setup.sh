#!/usr/bin/env bash
set -euo pipefail

# One-time setup for running ChronoSR locally on Apple Silicon (M4 Pro / Metal + VideoToolbox).
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "==> ChronoSR Mac setup in: $ROOT"

if ! command -v brew >/dev/null 2>&1; then
  echo "ERROR: Homebrew is required on macOS (https://brew.sh)." >&2
  exit 1
fi

if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  echo "==> Installing ffmpeg via Homebrew..."
  brew install ffmpeg
fi

if ! ffmpeg -hide_banner -encoders 2>/dev/null | grep -q h264_videotoolbox; then
  echo "WARNING: h264_videotoolbox not found in ffmpeg; x264 will be used."
fi

VENV_DIR="$ROOT/.venv-mac"
if [ ! -d "$VENV_DIR" ]; then
  echo "==> Creating Python virtualenv at $VENV_DIR..."
  python3 -m venv "$VENV_DIR"
fi

echo "==> Installing PyTorch (Metal MPS) + numpy..."
"$VENV_DIR/bin/python" -m pip install --upgrade pip
"$VENV_DIR/bin/pip" install --upgrade torch torchvision numpy

"$VENV_DIR/bin/python" - <<'PY'
import torch
print("PyTorch:", torch.__version__, "| MPS built:", torch.backends.mps.is_built(), "| MPS available:", torch.backends.mps.is_available())
assert torch.backends.mps.is_available(), "Apple Metal MPS is not available on this Python/macOS."
PY

if [ ! -d "$ROOT/Practical-RIFE" ]; then
  echo "==> Cloning Practical-RIFE..."
  git clone --depth 1 https://github.com/hzwer/Practical-RIFE.git "$ROOT/Practical-RIFE"
fi

install_rife_model() {
  local zip_name="$1"
  local dst_dir="$2"
  if [ -f "$dst_dir/flownet.pkl" ]; then
    echo "==> Model already present: $dst_dir"
    return
  fi
  echo "==> Downloading $zip_name -> $dst_dir..."
  mkdir -p "$dst_dir"
  local tmp_zip="/tmp/${zip_name}"
  local tmp_dir="/tmp/rife_extract_$$"
  curl -L --fail --progress-bar "https://huggingface.co/Bash2X/RIFE-Models/resolve/main/${zip_name}" -o "$tmp_zip"
  rm -rf "$tmp_dir"
  unzip -q -o "$tmp_zip" -d "$tmp_dir"
  find "$tmp_dir" -type f \( -name '*.pkl' -o -name '*.py' \) ! -path '*/__MACOSX/*' -exec cp {} "$dst_dir/" \;
  rm -rf "$tmp_dir" "$tmp_zip"
}

install_rife_model "RIFE_v4.6.zip" "$ROOT/models/rife_v46"
if [ "${1:-}" = "--with-v425" ]; then
  install_rife_model "RIFE_v4.25.zip" "$ROOT/models/rife_v425"
fi

if command -v cargo >/dev/null 2>&1; then
  echo "==> Building vidboost (Metal compute backend)..."
  (cd "$ROOT/vidboost" && cargo build --release --features metal)
else
  echo "==> Rust/cargo not found; skipping optional vidboost Metal build (RIFE MPS is ready)."
fi

echo ""
echo "Setup complete! Run interpolation on any gameplay video with:"
echo "  ./scripts/mac_rife.sh /path/to/video.mp4"
