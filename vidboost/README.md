# vidboost (v2.0)

Real-time GPU optical-flow frame interpolation, spatial upscaling, and live capture engine built on Rust, `wgpu` (Vulkan/Metal compute), and FFmpeg.

## Architecture (v2.0)

1. **NV12 Async Ring Pipeline:** 3 decoupled threads (`Ingest -> GPU/CPU Worker -> Encode/Mux`) connected by `crossbeam-channel` bounded rings (capacity `2`) and pre-allocated NV12 buffer pools for zero per-frame heap allocations.
2. **Hardware Video Encode (`vaapi`):** Defaults to `h264_vaapi` (`-qp 20 -bf 0`) on `/dev/dri/renderD128` to offload encoding to Intel Quick Sync silicon and preserve CPU/TDP headroom for GPU compute (with automatic fallback to `libx264` if VA-API is unavailable).
3. **Luma-Only Coarse-to-Fine Flow + Census:** Builds a 4-level Luma pyramid (`1/1 -> 1/2 -> 1/4 -> 1/8`), computes a 4×-packed 3×3 (8-bit) Census transform (`R32Uint`), and solves bidirectional + midpoint optical flow up to `1/2` resolution (`Rg16Float`, with hardware `f16` shaders when supported) using split command submissions to prevent desktop compositor starvation.
4. **Fused Warp + Upscale + Sharpen Uber-Shader:** Single compute pass performing joint-bilateral flow upsampling guided by full-res Luma edges, forward-backward occlusion masking, texture-gated 4×4 & thin-glyph Static HUD Lock, L3 MAD + 16-bin histogram Hard Scene-Cut Gate, and optional FSR 1.0 EASU + CAS sharpening (`--resolution WxH`).

## Build

    sudo apt install ffmpeg cargo        # needs Rust 1.87+ for wgpu; Cargo.lock is pinned
    cd vidboost
    cargo build --release                # binary: target/release/vidboost

## Usage

### File Mode (Chunked & Resumable)

    # Default v2.0 (Vulkan GPU compute + VA-API NV12 encode, 30 -> 60 fps)
    ./target/release/vidboost -i input.mp4 -o final.mp4 --audio input_fixed.mp4

    # Test on a 60s slice starting at 5:00
    ./target/release/vidboost -i input.mp4 -o test.mp4 --start 300 --limit 60

    # Interpolate 30 -> 60 fps and upscale 1080p -> 1440p (EASU + CAS)
    ./target/release/vidboost -i input.mp4 -o out_1440p.mp4 --resolution 2560x1440

    # Software x264 encode (smaller file size, higher CPU usage)
    ./target/release/vidboost -i input.mp4 -o final.mp4 --encoder x264 --crf 16

    # CPU fallback (no GPU required)
    ./target/release/vidboost -i input.mp4 -o final.mp4 --backend native --encoder x264

### Live Capture Mode (`v4l2` -> `.mkv`)

    # Live 1080p30 -> 1080p60 capture from a USB/PCIe capture card (recoverable .mkv)
    ./target/release/vidboost --live /dev/video0 -o live_capture.mkv

    # Live capture with PulseAudio/ALSA audio passthrough and 1440p upscale
    ./target/release/vidboost --live /dev/video0 --capture-size 1920x1080 --resolution 2560x1440 \
        --audio-device default -o live_1440p.mkv

Press `q` + `Enter` in live mode to stop cleanly and finalize the Matroska file. If the `crossbeam` ring is full in live mode, the ingest thread drops the oldest queued frame rather than stalling capture.

### Key Options

- `-i FILE`: Input video file (file mode).
- `--live DEV`: Live `v4l2` capture device (e.g. `/dev/video0`); tries `nv12`, falls back to `mjpeg` (`vaapi` decode if available).
- `-o FILE`: Output path (default: `<input>_boosted.mp4` in file mode, `live_capture.mkv` in live mode).
- `--resolution WxH`: Target output resolution (enables GPU EASU + CAS upscaling when larger than input).
- `--capture-size WxH`: Capture resolution in `--live` mode (default: `1920x1080`).
- `--in-fps N` / `--fps N`: Input and target output framerates (defaults: `30` and `60`).
- `--backend NAME`: `vulkan` (or `metal`/`gpu`, default), `native` (CPU fallback), `ffmpeg-mci`, `ffmpeg-fast`, `ffmpeg-blend`.
- `--encoder NAME`: `vaapi` (default when `/dev/dri/renderD128` exists), `x264`, `nvenc`, `videotoolbox`.
- `--hwdecode` / `--no-hwdecode`: Toggle GPU video decode (default: `off`; CPU decode leaves more shared-TDP headroom for Vulkan compute on iGPUs).
- `--audio FILE`: Audio source file in file mode (default: input file).
- `--audio-device DEV` / `--audio-backend pulse|alsa`: Live audio capture muxed as `aac` `192k`.
- `--qp N` / `--crf N` / `--cq N` / `--vt-q N`: Quality parameters (`--qp 20` default for VA-API, `--crf 16` default for x264).
- `--chunk SECS` / `--workers N` / `--work DIR` / `--keep`: Chunked resume controls (`--chunk 60`, `--work ./vidboost_work`).

Resume in file mode is automatic: re-running the identical command with the same `--work` directory skips finished `chunk_XXXXX.mp4` chunks. `<work>/params.txt` records the input identity and parameters and exits non-zero if a mismatched run tries to reuse an existing work directory.

## Safe Long-Run Wrapper (`scripts/run_full.sh`)

For multi-hour full-video runs, use [`../scripts/run_full.sh`](../scripts/run_full.sh) from the workspace root:

    # Default wrapper run (pre-demos/output.mp4 -> pre-demos/output_60fps.mp4, x264 crf 16)
    ./scripts/run_full.sh

    # Use VA-API hardware encode and test a short slice
    ENCODER=vaapi HWDECODE=0 WORKERS=1 OUTPUT=/tmp/test_12s.mp4 WORK=/tmp/work_12s CHUNK=6 \
        ./scripts/run_full.sh --start 310 --limit 12

`run_full.sh` wraps the run with `systemd-inhibit --what=idle:sleep`, logs to `logs/`, retries transient failures up to 10 times (`10s` pause between attempts), and aborts early if the exact same chunk fails 3 times in a row.

## Measured Performance (Intel Core i5-8365U / UHD Graphics 620, 15W TDP)

Benchmarked on a 10-second `1920x1080` 30→60 fps clip (scrolling motion + static HUD + hard scene cut):

- **v1.0 Baseline (`vulkan` + `h264_vaapi`):** `36.31s` wall (`120.3 ms/frame`, `0.28x` realtime, `41%` total CPU).
- **v2.0 (`vulkan` + `h264_vaapi`):** **`6.80s` wall (`6.50s` chunk, `21.7 ms/frame`, `1.54x` realtime, ~`18.4%` total CPU)**.
- **v2.0 1080p30 → 1440p60 Upscale (`--resolution 2560x1440`):** `20.92s` wall (~`7.6%` total CPU).

## Known Limitations

- **Live Capture Testing:** `--live <device>` `v4l2` capture requires a compatible V4L2 device (`nv12` or `mjpeg`) and hardware permissions to `/dev/video*` and `/dev/dri/renderD128`.
- **Flat/Noisy Synthetic Patterns:** Pure Census Hamming matching is designed for exposure/compression invariance on real-world and game footage; synthetic salt-and-pepper noise patterns inside uniform blocks (e.g. `testsrc2` noise checkerboards) can still produce local block mismatch.
- **Hardware Encode/Compute:** `--encoder vaapi` requires `/dev/dri/renderD128` (`intel-media-va-driver-non-free` on Intel). On 15W shared-TDP iGPUs, `h264_vaapi -qp 20 -bf 0` achieves real-time throughput with low CPU usage, while `libx264 -crf 16` produces smaller files at lower speed.
