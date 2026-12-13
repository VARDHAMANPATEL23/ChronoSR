#!/usr/bin/env bash
set -euo pipefail

# Compare two interpolated clips (or inspect one clip) and write side-by-side PNGs into ./temp/
# Usage:
#   ./scripts/mac_check.sh <clip_a.mp4> [clip_b.mp4]
# Example:
#   ./scripts/mac_check.sh temp/test_s1.mp4 temp/test_s05.mp4

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$ROOT/temp"
mkdir -p "$OUT_DIR"

if [ $# -lt 1 ]; then
  echo "Usage: $0 <clip_a.mp4> [clip_b.mp4]" >&2
  exit 2
fi

CLIP_A="$1"
CLIP_B="${2:-}"

echo "=== Stream Info ==="
for f in "$CLIP_A" ${CLIP_B:+"$CLIP_B"}; do
  echo -n "$(basename "$f"): "
  ffprobe -v error -show_entries format=size,bit_rate,duration \
    -show_entries stream=codec_name,width,height,r_frame_rate,pix_fmt,color_space,nb_frames \
    -of csv=p=0 "$f" | tr '\n' ' | '
  echo ""
done

if [ -n "$CLIP_B" ]; then
  echo ""
  echo "=== SSIM & PSNR (A vs B) ==="
  ffmpeg -hide_banner -v info -y -i "$CLIP_A" -i "$CLIP_B" \
    -lavfi "[0:v][1:v]ssim;[0:v][1:v]psnr=stats_file=$OUT_DIR/psnr.log" -f null - 2>&1 | grep -E "SSIM|PSNR" || true

  WORST_N="$(python3 - <<PY
worst = min(open("$OUT_DIR/psnr.log"), key=lambda l: float(l.split("psnr_avg:")[1].split()[0]))
print(int(worst.split("n:")[1].split()[0]) - 1)
PY
)"
  echo "Worst-difference zero-based frame index: n=$WORST_N"

  HAS_DRAWTEXT=0
  if ffmpeg -hide_banner -filters 2>/dev/null | grep -qw drawtext; then
    HAS_DRAWTEXT=1
  fi

  for N in 185 "$WORST_N"; do
    if [ "$HAS_DRAWTEXT" -eq 1 ]; then
      FC="[0:v]select=eq(n\\,$N),setpts=PTS-STARTPTS,drawtext=text='A (n=$N)':x=20:y=20:fontsize=36:fontcolor=yellow:box=1:boxcolor=black@0.7[a];[1:v]select=eq(n\\,$N),setpts=PTS-STARTPTS,drawtext=text='B (n=$N)':x=20:y=20:fontsize=36:fontcolor=cyan:box=1:boxcolor=black@0.7[b];[a][b]hstack=inputs=2,scale=1920:-1[out]"
    else
      FC="[0:v]select=eq(n\\,$N),setpts=PTS-STARTPTS[a];[1:v]select=eq(n\\,$N),setpts=PTS-STARTPTS[b];[a][b]hstack=inputs=2,scale=1920:-1[out]"
    fi
    ffmpeg -v error -y -i "$CLIP_A" -i "$CLIP_B" \
      -filter_complex "$FC" \
      -map "[out]" -frames:v 1 -fps_mode passthrough "$OUT_DIR/compare_n${N}.png"
  done
  echo "Saved comparison images:"
  echo "  $OUT_DIR/compare_n185.png"
  echo "  $OUT_DIR/compare_n${WORST_N}.png"
  if command -v open >/dev/null 2>&1; then
    open "$OUT_DIR/compare_n185.png" "$OUT_DIR/compare_n${WORST_N}.png"
  fi
else
  for N in 185 301; do
    ffmpeg -v error -y -i "$CLIP_A" \
      -vf "select=eq(n\\,$N)" -frames:v 1 -fps_mode passthrough "$OUT_DIR/frame_n${N}.png"
  done
  echo "Saved frames in $OUT_DIR/frame_n185.png and $OUT_DIR/frame_n301.png"
fi
