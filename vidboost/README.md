# vidboost

Chunked, parallel frame interpolation, driven by ffmpeg.

For a 60 fps OBS capture of a 30 fps game (every frame doubled) it:

1. cuts the video into chunks (default 60 s) and processes them with a pool of workers
2. drops the duplicate frames (60 -> true 30 fps)
3. interpolates 30 -> 60+ fps (`native` CPU or `vulkan` GPU compute V3 4-level bidirectional optical flow + `4x4` `1/4`-px midpoint refinement + edge-aware joint-bilateral AOBMC, or ffmpeg `minterpolate`)
4. re-joins the chunks with `ffmpeg -c copy` and muxes the audio you choose (e.g. the echo-fixed one)

## Build

    sudo apt install ffmpeg cargo        # needs Rust 1.87+ for wgpu; Cargo.lock is pinned
    cargo build --release                # binary: target/release/vidboost

## Use

    # test on 1 minute first (starts at 5:00)
    ./target/release/vidboost -i input.mp4 -o test.mp4 --audio input_fixed.mp4 --start 300 --limit 60

    # Vulkan GPU compute optical flow + x264 (best size/quality on shared-TDP iGPUs)
    ./target/release/vidboost -i input.mp4 -o final.mp4 --backend vulkan --audio input_fixed.mp4

    # Vulkan GPU compute interpolation + VAAPI Quick Sync hardware decode/encode
    ./target/release/vidboost -i input.mp4 -o final.mp4 --backend vulkan --encoder vaapi --hwdecode

    # whole file (CPU native + x264)
    ./target/release/vidboost -i input.mp4 -o final.mp4 --audio input_fixed.mp4

Resume is automatic (there is no `--resume` flag): stop with Ctrl+C any time and run the identical command with the same `--work` directory to skip already-finished `chunk_XXXXX.mp4` chunks. A `<work>/params.txt` guard records the input identity and encoding settings; if you re-run with mismatched settings on the same `--work` directory, `vidboost` refuses and exits non-zero listing the differing fields so chunks are never silently mixed.
Scratch space: chunks are stored in `./vidboost_work` (roughly the size of the final file).

## Safe Long-Run Wrapper (`scripts/run_full.sh`)

For multi-hour full-video runs, use [`../scripts/run_full.sh`](../scripts/run_full.sh) from the workspace root:

    # Default full encode (pre-demos/output.mp4 -> pre-demos/output_60fps.mp4, vulkan + x264 crf 16)
    ./scripts/run_full.sh

    # Test on a short slice with custom paths / chunk size
    OUTPUT=/tmp/test_12s.mp4 WORK=/tmp/work_12s CHUNK=6 ./scripts/run_full.sh --start 310 --limit 12

`run_full.sh` wraps the run with `systemd-inhibit --what=idle:sleep`, logs to a timestamped file under `logs/` via `tee`, retries transient failures up to 10 times (`10s` pause between attempts) leveraging automatic chunk resume, and aborts early if the exact same chunk fails 3 times in a row.

## Known Limitations

- **Interpolation:** `native` and `vulkan` use V3 4-level bidirectional (`L3 -> L2 -> L1`) optical flow + `4x4` `1/4`-pixel midpoint refinement + edge-aware joint-bilateral AOBMC and bidirectional occlusion resolution. Thin stationary HUD text overlapping rapidly moving textured backgrounds can still soften slightly compared to neural RIFE (`rife-ncnn-vulkan`), because RIFE uses deep learned semantic features rather than photometric block matching.
- **Hardware encode/compute:** `--encoder vaapi` and `--hwdecode` require `/dev/dri/renderD128` (`intel-media-va-driver-non-free` on Intel). On 15 W shared-TDP integrated GPUs (like UHD 620), `--encoder vaapi` shares power and memory bandwidth with Vulkan compute shaders and uses `-qp` constant quantization, producing larger files (~35–50% larger) than `libx264 -crf 16` with little speed gain when V3 Vulkan is already saturating the GPU.
