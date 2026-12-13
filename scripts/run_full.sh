#!/usr/bin/env bash
set -u -o pipefail

# Re-exec under systemd-inhibit so the laptop will not sleep across retries/pauses.
if [ "${VIDBOOST_INHIBITED:-0}" != "1" ] && command -v systemd-inhibit >/dev/null 2>&1; then
    exec env VIDBOOST_INHIBITED=1 systemd-inhibit \
        --what=idle:sleep \
        --who=vidboost \
        --why="ChronoSR full-video interpolation" \
        "$0" "$@"
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VIDBOOST="${VIDBOOST:-$ROOT/vidboost/target/release/vidboost}"
INPUT="${INPUT:-$ROOT/pre-demos/output.mp4}"
OUTPUT="${OUTPUT:-$ROOT/pre-demos/output_60fps.mp4}"
AUDIO="${AUDIO:-$INPUT}"
WORK="${WORK:-$ROOT/vidboost_work}"
BACKEND="${BACKEND:-vulkan}"
ENCODER="${ENCODER:-x264}"
CRF="${CRF:-16}"
PRESET="${PRESET:-veryfast}"
FPS="${FPS:-60}"
CHUNK="${CHUNK:-60}"
WORKERS="${WORKERS:-2}"
HWDECODE="${HWDECODE:-1}"
LOG_DIR="${LOG_DIR:-$ROOT/logs}"
MAX_ATTEMPTS="${MAX_ATTEMPTS:-10}"
RETRY_PAUSE="${RETRY_PAUSE:-10}"

if [ ! -x "$VIDBOOST" ]; then
    echo "ERROR: vidboost binary not found or not executable: $VIDBOOST" >&2
    exit 1
fi

mkdir -p "$LOG_DIR"
TS="$(date +%Y%m%d_%H%M%S)"
LOG_FILE="$LOG_DIR/vidboost_${TS}.log"

CMD=(
    "$VIDBOOST"
    -i "$INPUT"
    -o "$OUTPUT"
    --audio "$AUDIO"
    --work "$WORK"
    --backend "$BACKEND"
    --encoder "$ENCODER"
    --crf "$CRF"
    --preset "$PRESET"
    --fps "$FPS"
    --chunk "$CHUNK"
    --workers "$WORKERS"
)
if [ "$HWDECODE" = "1" ]; then
    CMD+=(--hwdecode)
fi
CMD+=("$@")

ATTEMPT_LOG="$(mktemp)"
cleanup() {
    rm -f "$ATTEMPT_LOG"
}
trap cleanup EXIT

{
    echo "[$(date -Is)] Starting run_full.sh (max_attempts=$MAX_ATTEMPTS, pause=${RETRY_PAUSE}s)"
    echo "[$(date -Is)] Log file: $LOG_FILE"
    printf '[%s] Command:' "$(date -Is)"
    printf ' %q' "${CMD[@]}"
    printf '\n'
} | tee -a "$LOG_FILE"

last_err_chunk=""
same_chunk_streak=0

for ((attempt = 1; attempt <= MAX_ATTEMPTS; attempt++)); do
    : > "$ATTEMPT_LOG"
    echo "[$(date -Is)] === Attempt $attempt/$MAX_ATTEMPTS ===" | tee -a "$LOG_FILE"

    "${CMD[@]}" 2>&1 | tee "$ATTEMPT_LOG" | tee -a "$LOG_FILE"
    rc=${PIPESTATUS[0]}

    if [ "$rc" -eq 0 ]; then
        echo "[$(date -Is)] SUCCESS on attempt $attempt" | tee -a "$LOG_FILE"
        exit 0
    fi

    echo "[$(date -Is)] Attempt $attempt failed (exit code $rc)" | tee -a "$LOG_FILE"

    err_chunk="$(grep -oE 'ERROR chunk [0-9]+' "$ATTEMPT_LOG" | head -n 1 | awk '{print $3}')"
    if [ -n "$err_chunk" ]; then
        if [ "$err_chunk" = "$last_err_chunk" ]; then
            same_chunk_streak=$((same_chunk_streak + 1))
        else
            last_err_chunk="$err_chunk"
            same_chunk_streak=1
        fi
        echo "[$(date -Is)] Failing chunk: $err_chunk (consecutive streak: $same_chunk_streak/3)" | tee -a "$LOG_FILE"
        if [ "$same_chunk_streak" -ge 3 ]; then
            echo "[$(date -Is)] ABORTING EARLY: chunk $err_chunk failed $same_chunk_streak attempts in a row (deterministic failure)." | tee -a "$LOG_FILE"
            exit "$rc"
        fi
    else
        last_err_chunk=""
        same_chunk_streak=0
    fi

    if [ "$attempt" -lt "$MAX_ATTEMPTS" ]; then
        echo "[$(date -Is)] Sleeping ${RETRY_PAUSE}s before retry..." | tee -a "$LOG_FILE"
        sleep "$RETRY_PAUSE"
    fi
done

echo "[$(date -Is)] FAILED after $MAX_ATTEMPTS attempts. Inspect $LOG_FILE" | tee -a "$LOG_FILE"
exit 1
