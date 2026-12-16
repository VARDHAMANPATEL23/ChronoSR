# vidboost (v2.5)

Real-time GPU optical-flow frame interpolation, multi-mode super-resolution (`sgsr`, `fsr1`, `tsr`), and live capture engine built on Rust, `wgpu` (Vulkan/Metal compute), and FFmpeg.

## Architecture (v2.5)

1. **NV12 Async Ring Pipeline:** 3 decoupled threads (`Ingest -> GPU/CPU Worker -> Encode/Mux`) connected by `crossbeam-channel` bounded rings (capacity `2`) and pre-allocated NV12 buffer pools at decoupled `in_w x in_h` and `out_w x out_h` dimensions.
2. **Hardware Video Encode (`vaapi`):** Defaults to `h264_vaapi` (`-qp 20 -bf 0`) on `/dev/dri/renderD128` to offload encoding to Intel Quick Sync silicon and preserve CPU/TDP headroom for GPU compute (with automatic fallback to `libx264` if VA-API is unavailable).
3. **Low-Res Optical Flow (`in_w x in_h`, Never Upscaled Before Flow):** Builds a 4-level Luma pyramid (`1/1 -> 1/2 -> 1/4 -> 1/8`), computes a 4×-packed 3×3 (8-bit) Census transform (`R32Uint`), and solves bidirectional (`F_0to1`, `F_1to0`) + midpoint optical flow up to `1/2` resolution (`Rg16Float`, with hardware `f16` shaders when supported).
4. **Dual-Resolution Fused Synthesis & Super-Resolution (`out_w x out_h`):** Runs unified synthesis across both interpolated (`Pass A`, `t = 0.5`) and original (`Pass B`, `t = 1.0`) frames when scaling is active, using cooperative workgroup shared-memory caching (`sh_flow` + `sh_tile`), `R8Unorm`/`Rg8Unorm` history/RCAS storage textures, occlusion masking, Static HUD Lock, and Hard Scene-Cut Gate across four modes:
   - `none`: Joint-bilateral flow warp + bilinear upscale.
   - `sgsr`: Single-pass Qualcomm SGSR v1-style 12-tap edge-directed spatial reconstruction + clamped contrast sharpening (`--sharpness`).
   - `fsr1`: Two-pass AMD FSR 1.0 EASU 12-tap elliptical Lanczos-2 + 32×8 4-pixel-per-thread RCAS adaptive sharpening pass.
   - `tsr`: Flow-guided Temporal Super-Resolution combining 12-tap spatial reconstruction with 5-tap Catmull-Rom ping-pong history reprojection (`hist_y`/`hist_uv`), algebraic 3×3 YCoCg variance clamping (`gamma = 1.25`), neighborhood chroma clamping, occlusion/OOB/scene-cut history resets, and static HUD locking.

## Build (CLI & Native GUI)

    # Workspace build from repository root (Rust 1.95+ / Cargo.lock pinned)
    cargo build --release --workspace
    # Outputs:
    #   target/release/vidboost      (CLI binary)
    #   target/release/vidboost-gui  (Native cross-platform GUI via eframe/egui + rfd)

Launch the desktop GUI directly with `./target/release/vidboost-gui` (or `vidboost-gui.exe` on Windows). Cross-OS native builds for Linux, macOS (Apple Silicon & Intel), and Windows are configured in [`../.github/workflows/build.yml`](../.github/workflows/build.yml).

    # Cross-target typecheck across Linux, Windows, macOS Intel, and macOS Apple Silicon:
    cargo check --workspace --target x86_64-pc-windows-gnu
    cargo check --workspace --target x86_64-apple-darwin
    cargo check --workspace --target aarch64-apple-darwin

## Usage

### File Mode (Chunked & Resumable)

    # Default v2.5 (Vulkan GPU compute + VA-API NV12 encode, 30 -> 60 fps)
    ./target/release/vidboost -i input.mp4 -o final.mp4 --audio input_fixed.mp4

    # Test on a 60s slice starting at 5:00
    ./target/release/vidboost -i input.mp4 -o test.mp4 --start 300 --limit 60

    # Interpolate 720p30 -> 1080p60 using fast single-pass SGSR (default when scaling)
    ./target/release/vidboost -i input_720p.mp4 -o out_1080p_sgsr.mp4 --out-res 1920x1080 --upscale sgsr

    # Upscale 1.5x using AMD FSR 1.0 (EASU + RCAS) or Temporal Super-Resolution (TSR)
    ./target/release/vidboost -i input_720p.mp4 -o out_1080p_fsr1.mp4 --scale 1.5 --upscale fsr1 --sharpness 0.2
    ./target/release/vidboost -i input_720p.mp4 -o out_1080p_tsr.mp4 --out-res 1920x1080 --upscale tsr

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
- `--upscale MODE`: Upscaling algorithm: `none`, `sgsr`, `fsr1`, or `tsr` (default: `none` at 1:1, `sgsr` when scaling).
- `--scale F` / `--out-res WxH` (`--resolution WxH`): Target output scale factor or even NV12 resolution.
- `--sharpness F`: Adaptive sharpening strength in `0.0..=1.0` for `sgsr`/`fsr1`/`tsr` (default: `0.2`).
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

Benchmarked with `vulkan` + `h264_vaapi` (`-qp 20 -bf 0`, `--no-hwdecode`):

- **v1.0 Baseline (`1080p30 -> 1080p60`):** `36.31s` wall (`120.3 ms/frame`, `0.28x` realtime).
- **v2.0 (`1080p30 -> 1080p60`):** `6.50s` chunk (`21.7 ms/frame`, `1.54x` realtime).
- **v2.5 `720p30 -> 1080p60` (`--out-res 1920x1080`, 10s scrolling + HUD + hard cut):**
  - `--upscale none`: `5.44s` chunk (`18.1 ms/frame` pair, `1.84x` realtime) | GPU pass avg: `warp_a=5.67 ms`, `warp_b=3.13 ms`
  - `--upscale sgsr`: **`6.23s` chunk (`20.8 ms/frame` pair, `1.60x` realtime)** | GPU pass avg: `prep=0.43`, `flow_fwd=1.18`, `flow_bwd+mid=1.76`, `warp_a=8.06`, `warp_b=3.44 ms` (`max_pass=11.65 ms`)
  - `--upscale fsr1`: **`6.55s` chunk (`21.8 ms/frame` pair, `1.53x` realtime)** | GPU pass avg: `prep=0.47`, `flow_fwd=1.14`, `flow_bwd+mid=1.65`, `warp_a=7.72`, `warp_b=3.26`, `rcas=1.35 ms` (`max_pass=12.03 ms`)
  - `--upscale tsr`: **`9.65s` chunk (`32.2 ms/frame` pair, `1.04x` realtime)** | GPU pass avg: `prep=0.42`, `flow_fwd=1.07`, `flow_bwd+mid=1.55`, `warp_a=13.24`, `warp_b=11.76 ms`
- **v2.5 `720p30 -> 1080p60` Real COD Mobile Gameplay (6s slice):**
  - `sgsr`: `21.1 ms/frame` (`1.58x` realtime) | `fsr1`: `23.3 ms/frame` (`1.43x` realtime) | `tsr`: `32.9 ms/frame` (`1.01x` realtime).

## Known Limitations

- **Live Capture Testing:** `--live <device>` `v4l2` capture requires a compatible V4L2 device (`nv12` or `mjpeg`) and hardware permissions to `/dev/video*` and `/dev/dri/renderD128`.
- **Flat/Noisy Synthetic Patterns:** Pure Census Hamming matching is designed for exposure/compression invariance on real-world and game footage; synthetic salt-and-pepper noise patterns inside uniform blocks (e.g. `testsrc2` noise checkerboards) can still produce local block mismatch.
- **Hardware Encode/Compute:** `--encoder vaapi` requires `/dev/dri/renderD128` (`intel-media-va-driver-non-free` on Intel). On 15W shared-TDP iGPUs, `h264_vaapi -qp 20 -bf 0` achieves real-time throughput with low CPU usage, while `libx264 -crf 16` produces smaller files at lower speed.
