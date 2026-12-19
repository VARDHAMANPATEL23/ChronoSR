# ChronoSR (`v3.0`)

Cross-platform **60 fps optical-flow frame generation**, **super-resolution** (`SGSR v1`, `AMD FSR 1.0`, `TSR`), **live capture**, and **zero-upload browser GPU processing**, powered by Rust, `wgpu` (`Vulkan` / `Metal` / `DX12`), FFmpeg, and **WebGPU + WebCodecs**.

---

## Components

| Component | Target | Purpose |
| --- | --- | --- |
| **`vidboost`** | Linux, macOS, Windows | Multi-threaded CLI engine with chunked resume, live capture, `--probe`, and `--auto-tune` |
| **`vidboost-gui`** | Linux, macOS, Windows | Responsive native desktop UI (`eframe`/`egui`) with hardware preset auto-tuning and Studio launcher |
| **ChronoSR WebGPU Studio** | Desktop & Mobile Browsers | Client-side WebGPU compute shaders + hardware `WebCodecs VideoEncoder` + EBML WebM export (`web/index.html`) |

---

## Quick Start

### 1. Browser Studio & Installable App (PWA — Android, iOS, Desktop)

ChronoSR's WebGPU Studio includes a Progressive Web App setup (`web/manifest.webmanifest` + `web/sw.js` + [web/vercel.json](web/vercel.json)) so you can run it immediately in a browser or install it as a standalone offline-capable app on **Android, iPhone/iPad, macOS, Windows, and Linux**.

- **Live Hosted App:** [https://chronosr.vercel.app/](https://chronosr.vercel.app/)
- Or run locally over HTTP:

```bash
python3 -m http.server 8080 --directory web
# Open http://localhost:8080
```

Inside the browser Studio:
1. Click **Install App** (or use **Share → Add to Home Screen** on iOS Safari / **Install app** in Android Chrome or Edge/Chrome desktop).
2. Click **Probe Hardware APIs** to inspect your browser's WebGPU adapter, `shader-f16` support, and `VideoEncoder` support.
3. Under **Run ChronoSR right inside your browser**, click **Pick Video File**, **Run Demo Motion**, or **Live Camera**.
4. Drag the **Before / After Wipe** slider to compare input vs. interpolated/upscaled output, or click **Boost & Download 60fps** to render and save `chronosr_boosted_60fps.webm` locally without uploading your video.

---

### 2. Build Native CLI & Desktop GUI from Source

#### Prerequisites
- **Rust toolchain** (edition 2021, stable toolchain; built and tested with `Cargo.lock`)
- **`ffmpeg` & `ffprobe`** installed and available on `PATH` (for decode, encode, muxing, and hardware encoder acceleration)
- **Linux system libraries** (for `vidboost-gui` / Wayland & X11):
  ```bash
  sudo apt-get update
  sudo apt-get install -y libxkbcommon-dev libwayland-dev libx11-dev libfontconfig1-dev pkg-config
  ```
- Optional GPU encode drivers:
  - **Linux Intel/AMD VA-API:** `/dev/dri/renderD128` + VA-API user-mode driver (e.g. `intel-media-va-driver-non-free` on Intel)
  - **NVIDIA:** `h264_nvenc`
  - **macOS:** Apple `VideoToolbox` (`h264_videotoolbox`, built into macOS)

#### Build & Test

```bash
cargo test --workspace --locked
cargo build --release --workspace --locked
```

Compiled release binaries:
- `target/release/vidboost` (`vidboost.exe` on Windows)
- `target/release/vidboost-gui` (`vidboost-gui.exe` on Windows)

#### Prebuilt Release Matrix (CI)
GitHub Actions ([.github/workflows/build.yml](.github/workflows/build.yml)) builds native archives on push/PR/dispatch for:
- `x86_64-unknown-linux-gnu` (`chronosr-vidboost-linux-x86_64.tar.gz`)
- `x86_64-pc-windows-msvc` (`chronosr-vidboost-windows-x86_64.zip`)
- `aarch64-apple-darwin` (`chronosr-vidboost-macos-arm64.tar.gz`)
- `x86_64-apple-darwin` (`chronosr-vidboost-macos-x86_64.tar.gz`)

---

## Native Desktop GUI (`vidboost-gui`)

Launch the desktop application:

```bash
./target/release/vidboost-gui
```

- **Adaptive Layout:** Switches cleanly across Compact (`< 640 px`), Medium (`640–1019 px`), and Expanded (`>= 1020 px`) window widths.
- **Auto-Tune Hardware:** Inspects the detected `DeviceTier` (`Discrete Workstation GPU`, `Integrated Shared-TDP GPU`, `Mobile / Tile GPU`, or `CPU Fallback`) and configures optimal `--upscale`, `--encoder`, `--workers`, and decode mode automatically.
- **Open WebGPU Studio:** Launches `web/index.html` in your default system browser.

---

## CLI Usage (`vidboost`)

### Hardware Probe & Auto-Tune (`v3.0`)

Inspect detected GPU compute adapter, `shader-f16` / storage limits, FFmpeg encoders, and recommended flags:

```bash
./target/release/vidboost --probe
```

Let `vidboost` automatically configure optimal flags for your detected hardware tier:

```bash
./target/release/vidboost -i input.mp4 -o output_60fps.mp4 --auto-tune
```

### Video File Interpolation & Super-Resolution

```bash
# Default 30fps -> 60fps on Vulkan/Metal/DX12
./target/release/vidboost -i input.mp4 -o output_60fps.mp4

# 720p30 -> 1080p60 with fast single-pass SGSR v1 upscaling
./target/release/vidboost -i input_720p.mp4 -o out_1080p_sgsr.mp4 --out-res 1920x1080 --upscale sgsr

# 1.5x scale with AMD FSR 1.0 (EASU + RCAS) or Temporal Super-Resolution (TSR)
./target/release/vidboost -i input_720p.mp4 -o out_fsr1.mp4 --scale 1.5 --upscale fsr1 --sharpness 0.2
./target/release/vidboost -i input_720p.mp4 -o out_tsr.mp4 --out-res 1920x1080 --upscale tsr

# Test a 10-second slice starting at 1:00
./target/release/vidboost -i input.mp4 -o preview.mp4 --start 60 --limit 10

# Software x264 / CPU fallback (no GPU required)
./target/release/vidboost -i input.mp4 -o out_cpu.mp4 --backend native --encoder x264 --crf 16
```

### Live Capture Mode (`v4l2` / `avfoundation` / `dshow`)

```bash
# Linux V4L2 capture card (writes recoverable .mkv)
./target/release/vidboost --live /dev/video0 -o live_capture.mkv

# Live 1080p -> 1440p with audio capture
./target/release/vidboost --live /dev/video0 --capture-size 1920x1080 --out-res 2560x1440 \
    --audio-device default -o live_1440p.mkv
```

Press `q` + `Enter` in live mode to stop cleanly and finalize the Matroska container.

### Safe Multi-Hour Wrapper

For long batch jobs on Linux, use [scripts/run_full.sh](scripts/run_full.sh), which wraps `vidboost` with sleep inhibition (`systemd-inhibit`), retry logic, and chunked logging:

```bash
ENCODER=vaapi HWDECODE=0 WORKERS=1 OUTPUT=out_60fps.mp4 ./scripts/run_full.sh --start 0
```

### Common CLI Options

| Flag | Description | Default |
| --- | --- | --- |
| `-i FILE` | Input video file | — |
| `--live DEV` | Live capture device (`/dev/video0`, AVFoundation/DirectShow device) | — |
| `-o FILE` | Output path | `<input>_boosted.mp4` or `live_capture.mkv` |
| `--probe` | Print hardware capabilities and recommended preset | — |
| `--auto-tune` | Auto-select upscaler, decode mode, and worker count by GPU tier | Off |
| `--upscale MODE` | `none`, `sgsr`, `fsr1`, or `tsr` | `none` at 1:1, `sgsr` when scaling |
| `--scale F` / `--out-res WxH` | Output scale factor or target resolution (`--resolution WxH`) | Input resolution |
| `--sharpness F` | Adaptive sharpening strength (`0.0..=1.0`) | `0.2` |
| `--in-fps N` / `--fps N` | Source and target frame rates | `30` / `60` |
| `--backend NAME` | `vulkan`, `metal`, `dx12`, `gpu`, `native`, `ffmpeg-mci`, `ffmpeg-fast`, `ffmpeg-blend` | `vulkan` |
| `--encoder NAME` | `vaapi`, `x264`, `nvenc`, `videotoolbox` | Auto |
| `--hwdecode` / `--no-hwdecode` | Toggle GPU video decoding | Off (CPU decode preserves iGPU TDP) |
| `--qp` / `--crf` / `--cq` / `--vt-q` | Encoder quality parameter | `20` / `16` / `18` / `65` |
| `--chunk SECS` / `--workers N` / `--work DIR` | Chunked processing and resume directory | `60` / auto / `./vidboost_work` |

> **Automatic Chunk Resume:** Re-running the same file command with the same `--work` directory automatically skips completed `chunk_XXXXX.mp4` chunks (`<work>/params.txt` guards against mismatched parameters).

---

## Gameplay Demos (`v3.0`)

Captured from live **PS5 `1080p30`** gameplay on Intel UHD Graphics 620 (`Vulkan` + `h264_vaapi`, SGSR v1):

![ChronoSR 1440p60 SGSR Preview](demos/preview_1440p60_sgsr.jpg)

- **Side-by-Side Comparison (`30 fps` vs. ChronoSR `60 fps` SGSR):** [demos/gameplay_30fps_vs_60fps_sgsr.mp4](demos/gameplay_30fps_vs_60fps_sgsr.mp4)
- **Upgraded `2560×1440` `60 fps` SGSR Output:** [demos/gameplay_upgraded_1440p60_sgsr.mp4](demos/gameplay_upgraded_1440p60_sgsr.mp4)
- **Developer Handover & Known Issues:** [HANDOVER.md](HANDOVER.md)

---

## Engine Architecture & Benchmarks

1. **NV12 Async Ring Pipeline:** Decoupled Ingest → Worker → Encode/Mux threads connected via bounded `crossbeam-channel` rings and pooled NV12 buffers.
2. **Low-Resolution Bidirectional Optical Flow (`in_w × in_h`):** Builds a 4-level Luma pyramid (`1/1 → 1/2 → 1/4 → 1/8`), computes a 4×-packed 3×3 Census transform (`R32Uint`), solves forward/backward + occlusion-aware midpoint flow (`Rg16Float` / `f16`), and gates cuts via Hard Scene-Cut & Static HUD locks.
3. **Fused Synthesis & Super-Resolution (`out_w × out_h`):** Workgroup shared-memory caching drives bilinear/edge-directed **SGSR v1**, two-pass **AMD FSR 1.0 (EASU + RCAS)**, or flow-guided **TSR** with YCoCg variance clamping.

### Measured Performance (Intel Core i5-8365U / UHD Graphics 620, 15W TDP)

Benchmarked with `vulkan` + `h264_vaapi` (`-qp 20 -bf 0`, CPU decode):

| Mode | Workload | Pair Time / Frame Time | Speed vs. Realtime (60 fps) |
| --- | --- | --- | --- |
| `v1.0` Baseline | `1080p30 → 1080p60` | `120.3 ms/frame` | `0.28×` |
| `v2.0` Rewrite | `1080p30 → 1080p60` | `21.7 ms/frame` | `1.54×` |
| `v2.5` / `v3.0` (`none`) | `720p30 → 1080p60` | `18.1 ms/pair` | `1.84×` |
| `v2.5` / `v3.0` (`sgsr`) | `720p30 → 1080p60` | `20.8–23.6 ms/pair` | `1.41×–1.60×` |
| `v2.5` / `v3.0` (`fsr1`) | `720p30 → 1080p60` | `21.8 ms/pair` | `1.53×` |
| `v2.5` / `v3.0` (`tsr`) | `720p30 → 1080p60` | `32.2 ms/pair` | `1.04×` |
| `v3.0` `--auto-tune` (`sgsr`) | `1080p30 → 1080p60` (`edge_capture.mp4`) | `35.1 ms/frame` | `0.95×` |
| Browser WebGPU Studio (`sgsr`) | `640×360 → 960×540` (Chrome Vulkan WebGPU) | `26.4 ms/pair` | `60 fps live` |

---

## Repository Structure

```text
ChronoSR/
├── Cargo.toml                 # Workspace root (vidboost, vidboost-gui)
├── .github/workflows/build.yml# Cross-OS release CI (Linux, Windows, macOS)
├── vidboost/
│   ├── src/
│   │   ├── lib.rs             # Pipeline, CLI parser, hardware tier profiler & auto-tune
│   │   ├── main.rs            # CLI entry point
│   │   ├── gpu.rs             # wgpu Vulkan/Metal/DX12 WGSL optical flow + synthesis kernels
│   │   ├── interp.rs          # CPU native optical-flow fallback & tests
│   │   └── upscale.rs         # CPU SGSR/FSR1/TSR & YCoCg helpers
│   └── README.md              # Engine-specific v2.5 notes
├── vidboost-gui/
│   └── src/main.rs            # Native cross-platform eframe/egui GUI
├── web/
│   ├── index.html             # Responsive hardware probe UI & live WebGPU Studio page
│   ├── chronosr-webgpu.js     # WebGPU WGSL shaders, VideoEncoder pipeline, EBML WebMMuxer
│   └── assets/                # Brand & UI concept artwork
├── assets/brand/              # Master brand guidelines & UI mockups
└── scripts/run_full.sh        # Safe long-run retry wrapper
```
