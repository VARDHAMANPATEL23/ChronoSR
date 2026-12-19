# ChronoSR (`v3.0`) — Complete Developer Handover Document

> **Last updated:** 2026-12-19
> **Repository:** `https://github.com/VARDHAMANPATEL23/ChronoSR.git` (branch: `main`)
> **Committed `HEAD`:** `e53aed2` (`Use Vercel for web PWA hosting, add cache headers, remove failing GitHub Pages workflow`)
> **Live WebGPU Studio (PWA):** `https://chronosr.vercel.app/`
> **Uncommitted local change:** `vidboost/src/gpu.rs` (occlusion photometric fallback fix — passed `clippy`, `cargo test` 9/9, and release build; diff included below and in [handoff/diagnostics.txt](handoff/diagnostics.txt)).

This document transfers complete project context, architecture, hardware benchmarks, open bugs, and **console-free test artifacts** (`handoff/`) so another developer can continue immediately without needing a PS5 or capture card.

---

## 1. What ChronoSR Is

ChronoSR (`vidboost v3.0`) is a cross-platform **real-time optical-flow frame generation** (e.g., `30 → 60 fps`), **super-resolution** (`none`, `sgsr`, `fsr1`, `tsr`), and **live capture** toolkit consisting of three deliverables:

| Component | Path | Stack | Status |
| --- | --- | --- | --- |
| **Native CLI Engine (`vidboost`)** | `vidboost/` | Rust 2021, `wgpu 30.0.2` (Vulkan/Metal/DX12), `crossbeam-channel`, `rayon`, FFmpeg subprocesses | Functional; real-time on i5-8365U / UHD 620. Open artifact/live-audio bugs detailed in §6. |
| **Native Cross-Platform GUI (`vidboost-gui`)** | `vidboost-gui/` | Rust, `eframe 0.38.0` / `egui`, `rfd 0.18.0` | Functional; Compact/Medium/Expanded responsive UI, `Auto-Tune Hardware`, `Open WebGPU Studio`. |
| **Browser WebGPU + WebCodecs Studio (PWA)** | `web/` | Vanilla HTML/JS, WebGPU WGSL shaders, `WebCodecs VideoEncoder`, EBML `WebMMuxer`, Service Worker | Live at `https://chronosr.vercel.app/`; verified end-to-end on Chrome Vulkan WebGPU (`640×360 → 960×540 @ 26.4 ms/pair`, `180` frames `1.00 MB` WebM, 0 GPU/JS errors). |

Native binaries for **Linux `x86_64`**, **Windows `x86_64`**, **macOS Apple Silicon (`arm64`)**, and **macOS Intel (`x86_64`)** build via GitHub Actions ([.github/workflows/build.yml](.github/workflows/build.yml)). All 4 OS targets passed on commit `c1868f5` in `8m 43s`.

> **Note on Android / iOS:** There are no native `.apk` or `.ipa` targets in CI yet (since `vidboost` shells out to external `ffmpeg`/`ffprobe`). Mobile support is currently delivered via the installable **Vercel PWA** (`web/manifest.webmanifest` + `web/sw.js` + `icon-180.png` / `icon-192.png` / `icon-512.png`).

---

## 2. Repository Layout

```text
ChronoSR/
├── Cargo.toml                     # Workspace: vidboost, vidboost-gui (release LTO)
├── Cargo.lock                     # Pinned dependencies (v3.0.0)
├── README.md                      # User-facing setup, CLI/GUI, PWA & benchmark docs
├── HANDOVER.md                    # This developer handover document
├── .github/workflows/build.yml    # Cross-OS CI release matrix (Linux, Windows, macOS x2)
├── vidboost/
│   ├── Cargo.toml                 # v3.0.0 (wgpu vulkan/metal/dx12, crossbeam, rayon, pollster, bytemuck)
│   ├── README.md                  # Earlier v2.5 engine notes
│   └── src/
│       ├── lib.rs                 # ~2,900 LOC: CLI parser, DeviceTier profiler, --probe/--auto-tune,
│       │                          #   async NV12 chunked ring pipeline, V4L2/live capture, muxing, tests
│       ├── main.rs                # Thin CLI wrapper calling parse_cli_args / print_probe_report / run_pipeline
│       ├── gpu.rs                 # ~3,700 LOC: wgpu Vulkan/Metal/DX12 WGSL optical flow + SGSR/FSR1/TSR
│       ├── interp.rs              # CPU native optical-flow fallback, scene-cut & static-frame tests
│       └── upscale.rs             # CPU SGSR/FSR1/TSR & YCoCg helpers + roundtrip test
├── vidboost-gui/
│   ├── Cargo.toml                 # v3.0.0 (eframe 0.38, rfd 0.18, crossbeam-channel 0.5)
│   └── src/main.rs                # Responsive desktop UI + Auto-Tune + Open WebGPU Studio launcher
├── web/
│   ├── index.html                 # Hardware probe, live WebGPU Studio UI, WebCodecs export, PWA install flow
│   ├── chronosr-webgpu.js         # Standalone classic script (window.ChronoWebGpu): WGSL shaders + WebMMuxer
│   ├── manifest.webmanifest       # Standalone PWA manifest (Android/iOS/Desktop)
│   ├── sw.js                      # Offline app-shell Service Worker (network-first HTML/JS, cache-first assets)
│   ├── vercel.json                # Cache-Control headers for sw.js, manifest.webmanifest, /assets/*
│   └── assets/                    # Self-contained artwork + 180/192/512 PNG PWA icons
├── assets/brand/                  # Master brand guidelines & UI mockups (tracked in Git)
├── scripts/run_full.sh            # Safe long-run Linux wrapper (systemd-inhibit + chunk retry)
└── handoff/                       # LOCAL (git-ignored media) console-free handover package — see §3
    ├── diagnostics.txt            # Exact --probe, git log/status/diff, ffprobe & processing logs
    ├── samples/                   # Recorded 1080p30 PS5 gameplay + processed outputs + live MKV
    └── issues/                    # Extracted PNG frames showcasing current behavior & artifacts
```

> **Important Git Note:** Root `.gitignore` ignores `*.mp4`, `*.mkv`, `*.mov`, `*.png`, `*.jpg`, `*.jpeg` (whitelisting only `assets/brand/*.{jpg,png}` and `web/assets/*.{jpg,png}`). **Copy/zip `handoff/` externally (Google Drive / USB / transfer)** when handing the repo to another developer so they receive the test videos and PNGs without bloating Git history.

---

## 3. Handover Media Package (`handoff/`) — Console-Free Testing

Captured directly from a live **PS5 `1080p30` gameplay feed** via `MACROSILICON USB3 Video (345f:2131)` on `/dev/video2` (USB 3.0 `5000M`):

### Videos (`handoff/samples/`)

| File | Size | Specs | Purpose |
| --- | --- | --- | --- |
| `ps5_1080p30_sample.mp4` | `134 MB` | `1920×1080`, `30 fps`, `899` frames, `30.00s`, `h264 qp=16`, `48 kHz` stereo AAC (`37.3 Mbps`) | **Primary console-free test source.** Contains indoor/outdoor lighting, doorway transitions, HUD (`$59,860`, compass), NPC motion, and glass reflections. |
| `processed_1080p60_sgsr.mp4` | `54 MB` | `1920×1080`, `60 fps`, `600` frames, `10.00s`, `h264_vaapi qp=20` (`45.1 Mbps`) | Output of `--start 12 --limit 10 --upscale sgsr`. Peak-motion interpolated frame `n=73` (`pair_MAD=36.39`) exhibits tearing/blocky edges. |
| `processed_1440p60_sgsr.mp4` | `52 MB` | `2560×1440`, `60 fps`, `360` frames, `6.00s`, `h264_vaapi qp=20` (`71.9 Mbps`) | Output of `--start 12 --limit 6 --out-res 2560x1440 --upscale sgsr`. Shows crisp upscale quality and bitrate scaling. |
| `live_1080p30_to_60_sgsr.mkv` | `35 MB` | `1920×1080`, `60 fps`, `299` video packets, `660` AAC packets, **`duration=14.064s`** (`20.6 Mbps`) | Real `--live /dev/video2` capture with PulseAudio. **Reproduces Bug #3 (`duration=14.064s` for ~5s video)!** |

### Issue & Reference Screenshots (`handoff/issues/`)

| PNG | Description (Visually Verified) |
| --- | --- |
| `01_raw_1080p30_frame.png` | Clean original source frame near doorway exit (reference for `02_...`). Crisp HUD, ceiling pipes, door edge, mesh top. |
| `02_interp_1080p60_sgsr_highmotion.png` | **Primary visual bug repro (`n=73`, `t=0.5`).** Top-right HUD (`$59,860 / $0`) stays sharp, **but** visible blocky/stair-step tearing appears on the **left shoulder, lower back/mesh edge, ceiling pipes/vents, doorway edge, and glass reflection**. |
| `03_interp_prev_frame.png` / `04_interp_next_frame.png` | Exact even neighbor frames (`n=72` and `n=74`) around `02_...` so the developer can inspect the input pair directly. |
| `05_upscaled_1440p60_sgsr.png` | `2560×1440` SGSR output at `t=2.0s` — sharp `DYNAMIX` glass logo, gym floor tile grid, denim stitching, crisp HUD. |
| `06_live_even_orig.png` | Original even frame (`n=202`) from `live_1080p30_to_60_sgsr.mkv`. |
| `07_live_odd_highmotion.png` | Interpolated odd frame (`n=203`, `pair_MAD=63.37`) from `live_1080p30_to_60_sgsr.mkv` (bright outdoor glare + doorway interaction + `EAT (R1)`/`DROP` HUD). |

See [handoff/diagnostics.txt](handoff/diagnostics.txt) for exact `vidboost --probe`, `git log`, `git status`, `git diff vidboost/src/gpu.rs`, `ffprobe` dumps, and processing logs.

---

## 4. Reference Hardware & Capture Bench

- **Host Laptop:** Intel Core i5-8365U (8 threads, 15W TDP), **Intel UHD Graphics 620 (WHL GT2)**, Ubuntu Linux `x86_64`, FFmpeg `8.0.1`
- **`vidboost --probe` output:**
  - `Compute API`: `Vulkan (IntegratedGpu)`
  - `Device Tier`: `Integrated Shared-TDP GPU`
  - `Compute Limits`: `f16=true, timestamps=true, maxTex2D=16384, maxWgShmem=49152 B`
  - `HW Encoders`: `vaapi=true, nvenc=true, videotoolbox=false`
  - `Recommended`: `--backend vulkan --upscale sgsr --encoder vaapi --workers 1`
- **Capture Card:** `MACROSILICON USB3 Video` (`345f:2131`, MS2131) on **`/dev/video2`** at **USB 3.0 `5000M`**
  - Hardware max FPS (both `YUYV` and `MJPG`): `3840x2160` @ `18 fps`, `2560x1440` @ `30 fps`, `1920x1080` @ `60 fps`
  - PulseAudio / PipeWire input source: `alsa_input.usb-MACROSILICON_USB3_Video_88114415-02.analog-stereo` (`48 kHz`, stereo)
  - ALSA device: `card 1` (`USB3 Video`, `device 0`)
- **OBS Studio (Flatpak):** Config at `~/.var/app/com.obsproject.Studio/config/obs-studio/basic/profiles/Untitled/basic.ini` and `basic/scenes/Untitled.json`. Note the card reports `YCbCr Encoding: ITU-R 601`, `Quantization: Limited`, `Transfer Function: Rec. 709`.

### Capture Card Empirical Matrix (MS2131 on i5-8365U)

| Mode | Actual FPS / Frames | Bitrate | Issues Observed |
| --- | --- | --- | --- |
| **`1920x1080` `MJPG` @ `60`** *(4K30 YT test)* | **`240/240` (`60.0 fps`)** | `97.2 Mbps` | **0 errors** — sharpest, rock-solid 60 fps |
| **`2560x1440` `MJPG` @ `30`** *(4K30 YT test)* | **`120/120` (`30.0 fps`)** | `81.6 Mbps` | **0 errors** — sharpest 30 fps capture |
| `2560x1440` `YUYV` @ `30` *(4K30 YT test)* | `118/120` (`29.5 fps`) | `54.0 Mbps` | 0 corrupt buffers |
| `1920x1080` `YUYV` @ `60` *(VA-API)* | `212/240` (`52 fps`) | `44.1 Mbps` | Dropped frames — cannot hold 60 fps |
| `1920x1080` `YUYV` @ `60` *(x264 ultrafast)* | `231/240` (`57 fps`) | `45.6 Mbps` | **1 corrupt V4L2 buffer (`4116504` vs `4147200` B)** |
| **`1920x1080` `MJPG` @ `30`** *(1080p30 game)* | **`150/150` (`30.0 fps`)** | `35.9 Mbps` | **0 errors — best mode for 1080p30 games** |
| `1920x1080` `YUYV` @ `30` *(1080p30 game, VA-API)* | `142/150` (`28.4 fps`) | `19.3 Mbps` | Dropped 8 frames in 5s |
| `1920x1080` `MJPG` @ `60` *(1080p30 game)* | `180/180` (`60.0 fps`) | `67.2 Mbps` | Strict 2:1 duplicate cadence (`MAD [17.63, 0.15, ...]`) |

**Key takeaway:** `fmt_priority` in [vidboost/src/lib.rs](vidboost/src/lib.rs#L1858-L1865) (`nv12 → mjpeg → yuyv422`) is empirically **correct** for the MS2131 on this laptop. Do **not** switch MS2131 defaults to `yuyv422` without re-benchmarking.

---

## 5. Measured ChronoSR Engine Benchmarks (UHD 620, Vulkan + `h264_vaapi`, CPU decode)

| Era / Mode | Workload | Wall / Pair Time | Speed vs. Realtime (60 fps) |
| --- | --- | --- | --- |
| `v1.0` Baseline | `1080p30 → 1080p60` | `120.3 ms/frame` | `0.28×` |
| `v2.0` Rewrite | `1080p30 → 1080p60` | `21.7 ms/frame` | `1.54×` |
| `v2.5` (`none`) | `720p30 → 1080p60` | `18.1 ms/pair` | `1.84×` |
| `v2.5` (`sgsr`) | `720p30 → 1080p60` | `20.8 ms/pair` | `1.60×` |
| `v2.5` (`fsr1`) | `720p30 → 1080p60` | `21.8 ms/pair` | `1.53×` |
| `v2.5` (`tsr`) | `720p30 → 1080p60` | `32.2 ms/pair` | `1.04×` |
| `v3.0` post-fix (`sgsr`, Spider-Man) | `720p30 → 1080p60` | `25.8 ms/frame` | `1.29×` |
| `v3.0` post-fix (`fsr1`, Spider-Man) | `720p30 → 1080p60` | `27.7 ms/frame` | `1.20×` |
| `v3.0` (`none`, game) | `1080p30 → 1080p60` | `25.3 ms/frame` | `1.32×` |
| `v3.0` (`sgsr`, game `ps5_1080p30_sample.mp4`) | `1080p30 → 1080p60` | `34.0 ms/frame` (`GPU: 23.15 ms`, `max 15.42 ms`) | `0.98×` |
| `v3.0` (`fsr1`, game) | `1080p30 → 1080p60` | `33.9 ms/frame` | `0.98×` |
| `v3.0` (`sgsr`, game `ps5_1080p30_sample.mp4`) | `1080p30 → 1440p60` | `46.7 ms/frame` (`GPU: 33.0 ms`, `max 19.50 ms`) | `0.71×` |
| `v3.0 --live` (`none`, game) | `1080p30 → 1080p60` | `GPU avg 14.98 ms` (`max 14.01 ms`) | `60.0 fps` |
| `v3.0 --live` (`sgsr`, game) | `1080p30 → 1080p60` | `GPU avg 24.7 ms` (`max 15.49 ms`) | `60.0 fps` |
| Browser WebGPU (`sgsr`, Chrome Vulkan) | `640×360 → 960×540` | `26.4 ms/pair` | `60 fps live` |

---

## 6. Open Bugs & Technical Debt (Priority Order for Next Developer)

### Priority 1 — Blocky / Stair-Step Tearing on High-Motion & Fast Camera Pans (`vidboost/src/gpu.rs`)
- **Symptom:** See **`handoff/issues/02_interp_1080p60_sgsr_highmotion.png`** (`n=73` from `processed_1080p60_sgsr.mp4`) vs **`01_raw_1080p30_frame.png`**. Also seen during earlier fast daylight driving drift pans (rectangular stair-step blocks shifted horizontally on poles, trees, lane lines, and top compass icons).
- **Also seen on tiny fast objects & pop-in subtitles:** Small fast-moving objects jumping far across uniform backgrounds (e.g., spinning 10 px cartridge) leave localized tearing specks; newly appearing subtitles (`frame N+1` only) produce a half-blended transition frame.
- **Root cause hints in [vidboost/src/gpu.rs](vidboost/src/gpu.rs):**
  - `eval_pixel_flow` (`lines 1136–1281`): `occ_thresh = 3.5 + 0.15 * v_len` allows large cycle error at high motion vectors; `mid_init_l1` (`line 775+`) coarse block matching breaks up on repetitive textures (vertical poles, blinds, trees) during rapid camera yaw.
  - `tile_fill_y` (`lines 1450–1504`): samples `sh_flow` at nearest-neighbor `2×2` block granularity (`lq_x`, `lq_y`) rather than smooth bilinear/edge-aware vector blending — causing visible stair-stepped block boundaries when neighboring vectors diverge across character silhouettes (left shoulder/back in `02_interp_...png`) and ceiling pipes.
  - Already applied locally (uncommitted, in `handoff/diagnostics.txt`): tightened `perr_th` (`0.20 → 0.12`) and removed the `abs(wt_b - t) < 0.20` bypass in `fetch_mc_y`, `fetch_mc_uv`, and `tile_fill_y`. This improved `133,718` pixels on a Spider-Man frame (`MAD: 1.47`) without hurting speed, **but did not solve large fast-pan / doorway-silhouette block boundaries.**
- **Recommended next fixes:**
  1. Add **neighborhood flow-variance / discontinuity fallback** (if neighboring flow vectors disagree sharply AND photometric error exceeds a tight threshold, blend smoothly to co-located `0.5*(A+B)` rather than stamping shifted chunks).
  2. Test **bilinear / median-smoothed flow evaluation** or higher-res/overlapping `mid_init` filtering to eliminate `2×2` / `4×4` stair-steps along silhouettes (`02_interp_1080p60_sgsr_highmotion.png`).
  3. Expand coarse pyramid search range or estimate **global camera pan / homography** pre-pass for fast driving yaw.
  4. Decide whether to commit or refine the pending `vidboost/src/gpu.rs` diff first.
- **Console-free repro:**
  ```bash
  ./target/release/vidboost -i handoff/samples/ps5_1080p30_sample.mp4 \
    -o /tmp/repro_1080p60.mp4 --start 12 --limit 10 \
    --upscale sgsr --encoder vaapi --qp 20 --no-hwdecode --workers 1
  ffmpeg -y -i /tmp/repro_1080p60.mp4 -vf "select='eq(n,73)'" -vsync 0 /tmp/repro_n73.png
  ```

### Priority 2 — `--live` Audio Hang (ALSA) & Exit-Duration Drift (PulseAudio) (`vidboost/src/lib.rs`)
- **Symptoms:**
  1. `--audio-backend alsa --audio-device plughw:1,0` hung after receiving `q` on stdin and produced a corrupt/truncated `.mkv` (`File ended prematurely`, `6099` runaway audio packets).
  2. `--audio-backend pulse --audio-device alsa_input.usb-MACROSILICON_USB3_Video_88114415-02.analog-stereo` exits cleanly **but** writes `duration=14.064s` for `299` video frames (`~5s` of video) — reproducible right now in **`handoff/samples/live_1080p30_to_60_sgsr.mkv`**.
- **Root cause (`vidboost/src/lib.rs`, `run_live_capture` lines `2007–2160` & `spawn_nv12_encoder`):**
  - `enc` (`ffmpeg`) opens the live audio device directly alongside the `rawvideo` stdin pipe. When `q` stops the video loop and drops `enc.stdin`, `ffmpeg` keeps pulling live audio without `-shortest` or an explicit `q` / `SIGINT` termination path on the encoder child.
- **Recommended fix:**
  - Add `-shortest` (or explicitly bound/terminate audio capture cleanly on rawvideo EOF) and verify `ffprobe` video duration == audio duration == container duration.
  - Default Linux `--live` audio detection cleanly to PulseAudio/PipeWire source when available instead of raw `plughw:` if PipeWire owns the card.

### Priority 3 — `--live` Daylight Bitrate Spike & Color-Range Normalization
- On bright outdoor driving footage with foliage + `sgsr`, default `--qp 20` spiked to **`~70 Mbps`** (`42.8 MB` in `4.88s`); indoors it was only `~4 Mbps`. Consider exposing a sane default/preset (e.g., `--qp 23` or `24` for `--live`).
- Also note `ffprobe` shows `ps5_1080p30_sample.mp4` (`MJPG → vaapi`) tagged `pix_fmt=yuvj420p` (`pc`/full range) while live capture writes `yuv420p` (`tv`/limited range). Explicitly normalizing color range (`scale=in_range=pc:out_range=tv`) in `cap_cmd` for `mjpeg` sources will keep black levels and contrast identical across OBS & `vidboost`.

### Priority 4 — Pending Uncommitted Change (`vidboost/src/gpu.rs`)
- Currently `git status` shows only ` M vidboost/src/gpu.rs` (plus untracked `handoff/`). Full diff is saved in [handoff/diagnostics.txt](handoff/diagnostics.txt#L28-L86). It already passes `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace` (9/9), and `cargo build --release --workspace`.

---

## 7. Quick Start for the Next Developer

### Build & Test (Linux)
```bash
sudo apt-get install -y libxkbcommon-dev libwayland-dev libx11-dev libfontconfig1-dev pkg-config
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace --locked          # 9 unit tests in vidboost
cargo build --release --workspace --locked
./target/release/vidboost --probe
./target/release/vidboost-gui
```

### Run WebGPU + WebCodecs Studio Locally (or Test Production)
- Production PWA: `https://chronosr.vercel.app/`
- Local server:
  ```bash
  python3 -m http.server 8080 --directory web
  # Open http://localhost:8080
  ```
- **Note for headless Chrome WebGPU testing on Linux Intel:** pass `--ozone-platform=headless --enable-unsafe-webgpu --enable-features=Vulkan --use-gl=angle --use-angle=vulkan --ignore-gpu-blocklist`.

### Check Live `vidboost --live` (When a Capture Card Is Available)
```bash
(sleep 6; echo q) | timeout 15 ./target/release/vidboost \
  --live /dev/video2 --capture-size 1920x1080 --out-res 1920x1080 \
  --in-fps 30 --fps 60 --upscale sgsr --encoder vaapi --qp 23 \
  --audio-backend pulse --audio-device alsa_input.usb-MACROSILICON_USB3_Video_88114415-02.analog-stereo \
  -o /tmp/live_test.mkv
```
