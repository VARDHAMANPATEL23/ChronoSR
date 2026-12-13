#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 3 ]; then
    echo "Usage: $0 <input> <start_secs> <limit_secs>" >&2
    exit 2
fi

INPUT="$1"
START="$2"
LIMIT="$3"

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VIDBOOST="${VIDBOOST:-$ROOT/vidboost/target/release/vidboost}"

if [ ! -x "$VIDBOOST" ]; then
    echo "ERROR: vidboost binary not found or not executable: $VIDBOOST" >&2
    exit 1
fi

TMP="$(mktemp -d /tmp/vidboost_gt_eval.XXXXXX)"
cleanup() {
    rm -rf "$TMP"
}
trap cleanup EXIT

TRUTH="$TMP/truth.mp4"
TEST_IN="$TMP/test_in.mp4"

# 1. Clean 30 fps ground truth clip from input (high quality, no audio)
ffmpeg -y -v error -nostdin -ss "$START" -t "$LIMIT" -i "$INPUT" -an \
    -vf "fps=30,format=yuv420p" -c:v libx264 -preset veryfast -crf 10 "$TRUTH"

# 2. Take every second frame (even indices), retime to 30 fps, then double via fps=60
ffmpeg -y -v error -nostdin -i "$TRUTH" -an \
    -vf "select='not(mod(n,2))',setpts=N/(30*TB),fps=60" \
    -c:v libx264 -preset veryfast -crf 10 "$TEST_IN"

TRUTH_FRAMES="$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$TRUTH")"
IN_FRAMES="$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$TEST_IN")"

echo "Ground-truth eval: input=$INPUT start=${START}s limit=${LIMIT}s"
echo "Note: held-out gap is 2x the real gap (15 fps -> 30 fps), so absolute scores are lower than real 30->60."
echo "Frames: truth=${TRUTH_FRAMES} (30 fps), test_in=${IN_FRAMES} (60 fps doubled)"
printf "%-14s  %9s  %10s  %10s  %s\n" "Backend" "Wall (s)" "PSNR (dB)" "SSIM" "Frames (out==truth)"

BACKENDS=(ffmpeg-blend ffmpeg-fast native vulkan)

for b in "${BACKENDS[@]}"; do
    OUT="$TMP/out_${b}.mp4"
    WORK="$TMP/work_${b}"
    t0=$(date +%s.%N)
    "$VIDBOOST" -i "$TEST_IN" -o "$OUT" --work "$WORK" --backend "$b" >/dev/null 2>&1
    t1=$(date +%s.%N)
    WALL=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f", b-a}')

    OUT_FRAMES="$(ffprobe -v error -count_frames -select_streams v:0 -show_entries stream=nb_read_frames -of csv=p=0 "$OUT")"
    if [ "$OUT_FRAMES" = "$TRUTH_FRAMES" ]; then
        FC_STATUS="OK (${OUT_FRAMES}==${TRUTH_FRAMES})"
    else
        FC_STATUS="DIFF (${OUT_FRAMES}!=${TRUTH_FRAMES})"
    fi

    METRICS=$(ffmpeg -v info -nostdin -i "$OUT" -i "$TRUTH" -lavfi \
        "[0:v]setpts=N/TB,select='mod(n,2)',setpts=N/TB,split[a1][a2];[1:v]setpts=N/TB,select='mod(n,2)',setpts=N/TB,split[b1][b2];[a1][b1]psnr;[a2][b2]ssim" \
        -f null - 2>&1 || true)

    PSNR=$(printf '%s\n' "$METRICS" | grep -oE 'average:[0-9.]+' | tail -n 1 | cut -d: -f2)
    SSIM=$(printf '%s\n' "$METRICS" | grep -oE 'All:[0-9.]+' | tail -n 1 | cut -d: -f2)

    printf "%-14s  %9s  %10s  %10s  %s\n" "$b" "$WALL" "${PSNR:-N/A}" "${SSIM:-N/A}" "$FC_STATUS"
done
