//! vidboost - ffmpeg-driven, chunked, parallel frame interpolation.
//!
//! pipeline per chunk:  ffmpeg decode -> drop duplicate frames (60 -> true 30 fps)
//!                      -> interpolate to target fps (default 60) -> ffmpeg encode
//! chunks are processed by a pool of workers, then joined with `ffmpeg -c copy`
//! together with the audio track (e.g. your echo-fixed audio).

mod gpu;
mod interp;

use std::collections::BTreeMap;
use std::io::{BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, UNIX_EPOCH};

pub const SRC_FPS: usize = 30;
const VAAPI_DEV: &str = "/dev/dri/renderD128";

#[derive(Clone, Copy, PartialEq, Debug)]
enum Backend {
    Native,      // Rust V3 bidirectional optical flow + edge-aware AOBMC CPU
    Vulkan,      // Vulkan GPU compute V3 bidirectional optical flow + edge-aware AOBMC via wgpu
    FfmpegMci,   // ffmpeg minterpolate, quality settings
    FfmpegFast,  // ffmpeg minterpolate, lighter settings
    FfmpegBlend, // ffmpeg frame blending (fast, ghosting)
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Encoder {
    X264,         // CPU software H.264 (libx264)
    Vaapi,        // Intel Quick Sync / VAAPI hardware H.264 (h264_vaapi)
    Nvenc,        // NVIDIA NVENC hardware H.264 (h264_nvenc)
    Videotoolbox, // Apple Silicon / macOS VideoToolbox H.264 (h264_videotoolbox)
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum HwDecode {
    Off,
    Vaapi,
    Cuda,
    Videotoolbox,
}

#[derive(Clone, Debug)]
struct ColorTags {
    space: String,
    primaries: String,
    trc: String,
    range: String,
}

impl Default for ColorTags {
    fn default() -> Self {
        Self {
            space: "bt709".to_string(),
            primaries: "bt709".to_string(),
            trc: "bt709".to_string(),
            range: "tv".to_string(),
        }
    }
}

#[derive(Clone)]
struct Cfg {
    input: PathBuf,
    output: PathBuf,
    audio: PathBuf,
    work: PathBuf,
    drive_chunks: Option<PathBuf>,
    backend: Backend,
    encoder: Encoder,
    hwdecode: bool,
    hwdecode_mode: HwDecode,
    fps: usize,
    chunk: usize,
    workers: usize,
    crf: u32,
    qp: u32,
    cq: u32,
    vt_q: u32,
    preset: String,
    keep: bool,
    start: f64,
    limit: Option<f64>,
    src_w: usize,
    src_h: usize,
    color: ColorTags,
}

fn fmt(sec: f64) -> String {
    let s = sec.max(0.0) as u64;
    format!("{}:{:02}:{:02}", s / 3600, s % 3600 / 60, s % 60)
}

fn usage() -> ! {
    eprintln!(
        "vidboost -i input.mp4 -o output.mp4 [options]

  -i FILE            input video (e.g. 60 fps OBS capture of a 30 fps game)
  -o FILE            output video (default: <input>_boosted.mp4)
  --audio FILE       take audio from this file (default: the input), e.g. input_fixed.mp4
  --backend NAME     native | vulkan | metal | gpu | ffmpeg-mci | ffmpeg-fast | ffmpeg-blend (default: native)
  --encoder NAME     x264 | vaapi | nvenc | videotoolbox                         (default: x264)
  --hwdecode         decode input on GPU (VAAPI, CUDA NVDEC, or VideoToolbox)    (default: off)
  --fps N            target output framerate (>= 30, e.g. 60, 75, 90, 120, 240) (default: 60)
  --chunk SECS       chunk length in whole seconds                              (default: 60)
  --workers N        parallel chunk workers                                     (default: auto)
  --crf N            x264 quality, lower = better                               (default: 16)
  --qp N             h264_vaapi quality, lower = better                         (default: 18)
  --cq N             h264_nvenc quality, lower = better                         (default: 18)
  --vt-q N           h264_videotoolbox quality (1..100), higher = better        (default: 65)
  --preset NAME      encoder preset (x264: veryfast; nvenc: p5)                 (default: auto)
  --work DIR         scratch directory for chunks (needs free space)            (default: ./vidboost_work)
  --drive-chunks DIR optional mirror dir (e.g. Google Drive) to checkpoint chunks
  --keep             keep chunk files after finishing
  --start SECS       only process from this time                                (for testing)
  --limit SECS       only process this many seconds                             (for testing)

Re-running the same command resumes: finished chunks are skipped."
    );
    std::process::exit(2)
}

fn parse_args() -> Cfg {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut input = None;
    let mut output = None;
    let mut audio = None;
    let mut work = PathBuf::from("vidboost_work");
    let mut drive_chunks = None;
    let mut backend = Backend::Native;
    let mut encoder = Encoder::X264;
    let mut hwdecode = false;
    let mut fps = 60usize;
    let mut chunk = 60usize;
    let mut workers = 0usize;
    let mut crf = 16u32;
    let mut qp = 18u32;
    let mut cq = 18u32;
    let mut vt_q = 65u32;
    let mut preset = "veryfast".to_string();
    let mut preset_set = false;
    let mut keep = false;
    let mut start = 0.0f64;
    let mut limit = None;
    let mut i = 0;
    while i < a.len() {
        let val = |i: usize| -> String { a.get(i + 1).cloned().unwrap_or_else(|| usage()) };
        match a[i].as_str() {
            "-i" => {
                input = Some(PathBuf::from(val(i)));
                i += 1
            }
            "-o" => {
                output = Some(PathBuf::from(val(i)));
                i += 1
            }
            "--audio" => {
                audio = Some(PathBuf::from(val(i)));
                i += 1
            }
            "--work" => {
                work = PathBuf::from(val(i));
                i += 1
            }
            "--drive-chunks" => {
                drive_chunks = Some(PathBuf::from(val(i)));
                i += 1
            }
            "--backend" => {
                backend = match val(i).as_str() {
                    "native" => Backend::Native,
                    "vulkan" | "metal" | "gpu" => Backend::Vulkan,
                    "ffmpeg-mci" => Backend::FfmpegMci,
                    "ffmpeg-fast" => Backend::FfmpegFast,
                    "ffmpeg-blend" => Backend::FfmpegBlend,
                    _ => usage(),
                };
                i += 1
            }
            "--encoder" => {
                encoder = match val(i).as_str() {
                    "x264" => Encoder::X264,
                    "vaapi" => Encoder::Vaapi,
                    "nvenc" => Encoder::Nvenc,
                    "videotoolbox" | "vt" => Encoder::Videotoolbox,
                    _ => usage(),
                };
                i += 1
            }
            "--hwdecode" => hwdecode = true,
            "--fps" => {
                fps = val(i).parse().unwrap_or_else(|_| usage());
                i += 1
            }
            "--chunk" => {
                chunk = val(i).parse().unwrap_or_else(|_| usage());
                i += 1
            }
            "--workers" => {
                workers = val(i).parse().unwrap_or_else(|_| usage());
                i += 1
            }
            "--crf" => {
                crf = val(i).parse().unwrap_or_else(|_| usage());
                i += 1
            }
            "--qp" => {
                qp = val(i).parse().unwrap_or_else(|_| usage());
                i += 1
            }
            "--cq" => {
                cq = val(i).parse().unwrap_or_else(|_| usage());
                i += 1
            }
            "--vt-q" => {
                vt_q = val(i).parse().unwrap_or_else(|_| usage());
                i += 1
            }
            "--preset" => {
                preset = val(i);
                preset_set = true;
                i += 1
            }
            "--start" => {
                start = val(i).parse().unwrap_or_else(|_| usage());
                i += 1
            }
            "--limit" => {
                limit = Some(val(i).parse().unwrap_or_else(|_| usage()));
                i += 1
            }
            "--keep" => keep = true,
            _ => usage(),
        }
        i += 1;
    }
    if encoder == Encoder::Nvenc && !preset_set {
        preset = "p5".to_string();
    }
    if fps < SRC_FPS {
        eprintln!("--fps must be >= {SRC_FPS} (got {fps})");
        std::process::exit(2);
    }
    let input = input.unwrap_or_else(|| usage());
    let output = output.unwrap_or_else(|| {
        let stem = input
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "output".to_string());
        input.with_file_name(format!("{stem}_boosted.mp4"))
    });
    let audio = audio.unwrap_or_else(|| input.clone());
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    if workers == 0 {
        workers = match backend {
            Backend::Native => (cpus / 4).clamp(1, 3), // rayon already spreads each frame over all cores
            Backend::Vulkan => 1, // single GPU compute session avoids Vulkan contention
            _ => (cpus / 2).max(1),
        };
    }
    Cfg {
        input,
        output,
        audio,
        work,
        drive_chunks,
        backend,
        encoder,
        hwdecode,
        hwdecode_mode: HwDecode::Off,
        fps,
        chunk: chunk.max(1),
        workers,
        crf,
        qp,
        cq,
        vt_q,
        preset,
        keep,
        start,
        limit,
        src_w: 0,
        src_h: 0,
        color: ColorTags::default(),
    }
}

fn build_params_entries(cfg: &Cfg) -> Result<Vec<(&'static str, String)>, String> {
    let input_path = std::fs::canonicalize(&cfg.input)
        .unwrap_or_else(|_| cfg.input.clone())
        .to_string_lossy()
        .into_owned();
    let meta = std::fs::metadata(&cfg.input)
        .map_err(|e| format!("cannot stat input {}: {e}", cfg.input.display()))?;
    let input_size = meta.len().to_string();
    let input_mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| format!("{}.{:09}", d.as_secs(), d.subsec_nanos()))
        .unwrap_or_else(|| "unknown".to_string());

    let mut entries = vec![
        ("input", input_path),
        ("input_size", input_size),
        ("input_mtime", input_mtime),
        ("backend", format!("{:?}", cfg.backend)),
        ("encoder", format!("{:?}", cfg.encoder)),
        ("hwdecode", cfg.hwdecode.to_string()),
        ("fps", cfg.fps.to_string()),
        ("crf", cfg.crf.to_string()),
        ("qp", cfg.qp.to_string()),
        ("preset", cfg.preset.clone()),
        ("chunk", cfg.chunk.to_string()),
        ("start", format!("{:.6}", cfg.start)),
        (
            "limit",
            cfg.limit
                .map(|v| format!("{v:.6}"))
                .unwrap_or_else(|| "none".to_string()),
        ),
    ];
    if cfg.encoder == Encoder::Nvenc {
        entries.push(("cq", cfg.cq.to_string()));
    } else if cfg.encoder == Encoder::Videotoolbox {
        entries.push(("vt_q", cfg.vt_q.to_string()));
    }
    Ok(entries)
}

fn check_or_write_params(cfg: &Cfg) -> Result<(), String> {
    let entries = build_params_entries(cfg)?;
    let params_path = cfg.work.join("params.txt");
    if params_path.exists() {
        let existing_raw = std::fs::read_to_string(&params_path)
            .map_err(|e| format!("cannot read {}: {e}", params_path.display()))?;
        let mut existing: BTreeMap<String, String> = BTreeMap::new();
        for line in existing_raw.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            if let Some((k, v)) = line.split_once('=') {
                existing.insert(k.to_string(), v.to_string());
            }
        }
        let mut diffs = Vec::new();
        let mut cur_map: BTreeMap<&str, &str> = BTreeMap::new();
        for (k, v) in &entries {
            cur_map.insert(*k, v.as_str());
            match existing.get(*k) {
                Some(old_v) if old_v == v => {}
                Some(old_v) => diffs.push(format!("{k} (existing: {old_v}, current: {v})")),
                None => diffs.push(format!("{k} (missing in existing, current: {v})")),
            }
        }
        for (old_k, old_v) in &existing {
            if !cur_map.contains_key(old_k.as_str()) {
                diffs.push(format!("{old_k} (existing: {old_v}, unexpected field)"));
            }
        }
        if !diffs.is_empty() {
            return Err(format!(
                "work directory '{}' was created with different parameters ({}). Use a new --work directory or delete '{}' before running.",
                cfg.work.display(),
                diffs.join("; "),
                cfg.work.display()
            ));
        }
        return Ok(());
    }

    let mut content = String::new();
    for (k, v) in &entries {
        content.push_str(&format!("{k}={v}\n"));
    }
    let tmp_path = cfg
        .work
        .join(format!("params.txt.tmp.{}", std::process::id()));
    std::fs::write(&tmp_path, content)
        .map_err(|e| format!("cannot write {}: {e}", tmp_path.display()))?;
    std::fs::rename(&tmp_path, &params_path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        format!(
            "cannot rename {} -> {}: {e}",
            tmp_path.display(),
            params_path.display()
        )
    })?;
    Ok(())
}

fn check_hwdecode(input: &Path, hwaccel: &str) -> bool {
    Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-hwaccel", hwaccel, "-t", "0.2", "-i"])
        .arg(input)
        .args(["-f", "null", "-"])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn probe(input: &Path) -> (usize, usize, f64, ColorTags) {
    let o = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,color_space,color_primaries,color_transfer,color_range:format=duration",
            "-of",
            "default=nw=1",
        ])
        .arg(input)
        .output()
        .unwrap_or_else(|e| {
            eprintln!("cannot run ffprobe: {e}");
            std::process::exit(1)
        });
    if !o.status.success() {
        let err = String::from_utf8_lossy(&o.stderr);
        eprintln!("could not probe {}: {}", input.display(), err.trim());
        std::process::exit(1);
    }
    let s = String::from_utf8_lossy(&o.stdout);
    let get_str = |k: &str| -> Option<String> {
        s.lines()
            .find_map(|l| l.strip_prefix(&format!("{k}=")))
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty() && v != "unknown")
    };
    let get = |k: &str| get_str(k).and_then(|v| v.parse::<f64>().ok());
    let color = ColorTags {
        space: get_str("color_space").unwrap_or_else(|| "bt709".to_string()),
        primaries: get_str("color_primaries").unwrap_or_else(|| "bt709".to_string()),
        trc: get_str("color_transfer").unwrap_or_else(|| "bt709".to_string()),
        range: get_str("color_range").unwrap_or_else(|| "tv".to_string()),
    };
    match (get("width"), get("height"), get("duration")) {
        (Some(w), Some(h), Some(d)) => (w as usize, h as usize, d, color),
        _ => {
            eprintln!("could not probe {}", input.display());
            std::process::exit(1)
        }
    }
}

// ---------------------------------------------------------------- ffmpeg backends

fn run_ffmpeg_backend(cfg: &Cfg, start: f64, len: f64, part: &Path) -> Result<(), String> {
    let fps = cfg.fps;
    let interp = match cfg.backend {
        Backend::FfmpegMci => format!("minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"),
        Backend::FfmpegFast => format!("minterpolate=fps={fps}:mi_mode=mci:mc_mode=obmc:me_mode=bilat:me=epzs:vsbmc=0:search_param=16"),
        Backend::FfmpegBlend => format!("minterpolate=fps={fps}:mi_mode=blend"),
        Backend::Native | Backend::Vulkan => unreachable!(),
    };
    let mut vf = format!("fps={SRC_FPS},{interp}");
    match cfg.encoder {
        Encoder::X264 | Encoder::Nvenc | Encoder::Videotoolbox => vf.push_str(",format=yuv420p"),
        Encoder::Vaapi => vf.push_str(",format=nv12,hwupload"),
    }

    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-y", "-v", "error", "-nostdin"]);
    if cfg.encoder == Encoder::Vaapi {
        cmd.args(["-vaapi_device", VAAPI_DEV]);
    }
    match cfg.hwdecode_mode {
        HwDecode::Vaapi => {
            cmd.args(["-hwaccel", "vaapi", "-hwaccel_device", VAAPI_DEV]);
        }
        HwDecode::Cuda => {
            cmd.args(["-hwaccel", "cuda"]);
        }
        HwDecode::Videotoolbox => {
            cmd.args(["-hwaccel", "videotoolbox"]);
        }
        HwDecode::Off => {
            cmd.args(["-threads", "2"]);
        }
    }
    cmd.args([
        "-ss",
        &format!("{start}"),
        "-t",
        &format!("{}", len + 0.5),
        "-i",
    ])
    .arg(&cfg.input)
    .args([
        "-an",
        "-vf",
        &vf,
        "-frames:v",
        &format!("{}", (len * fps as f64).round() as usize),
    ]);
    match cfg.encoder {
        Encoder::X264 => {
            cmd.args([
                "-c:v",
                "libx264",
                "-preset",
                &cfg.preset,
                "-crf",
                &cfg.crf.to_string(),
                "-threads",
                "2",
            ]);
        }
        Encoder::Vaapi => {
            cmd.args(["-c:v", "h264_vaapi", "-qp", &cfg.qp.to_string()]);
        }
        Encoder::Nvenc => {
            cmd.args([
                "-c:v",
                "h264_nvenc",
                "-preset",
                &cfg.preset,
                "-rc",
                "vbr",
                "-cq",
                &cfg.cq.to_string(),
                "-b:v",
                "0",
            ]);
        }
        Encoder::Videotoolbox => {
            cmd.args(["-c:v", "h264_videotoolbox", "-q:v", &cfg.vt_q.to_string()]);
        }
    }
    let st = cmd.arg(part).status().map_err(|e| format!("ffmpeg: {e}"))?;
    if st.success() {
        Ok(())
    } else {
        Err(format!("ffmpeg failed with {st}"))
    }
}

// ---------------------------------------------------------------- native / vulkan backends

enum InterpEngine {
    Cpu(Option<interp::MotionField>),
    Gpu {
        sess: Box<gpu::GpuSession>,
        ready: bool,
    },
}

fn run_frame_backend(
    cfg: &Cfg,
    gpu_ctx: &Option<Arc<gpu::GpuCtx>>,
    start: f64,
    len: f64,
    part: &Path,
) -> Result<(), String> {
    let (w, h) = (cfg.src_w, cfg.src_h);
    let n_total_out = (len * cfg.fps as f64).round() as usize;
    let n_src_frames = (n_total_out.saturating_sub(1) * SRC_FPS) / cfg.fps + 2;

    let mut dec_cmd = Command::new("ffmpeg");
    dec_cmd.args(["-v", "error", "-nostdin"]);
    match cfg.hwdecode_mode {
        HwDecode::Vaapi => {
            dec_cmd.args(["-hwaccel", "vaapi", "-hwaccel_device", VAAPI_DEV]);
        }
        HwDecode::Cuda => {
            dec_cmd.args(["-hwaccel", "cuda"]);
        }
        HwDecode::Videotoolbox => {
            dec_cmd.args(["-hwaccel", "videotoolbox"]);
        }
        HwDecode::Off => {}
    }
    let mut dec = dec_cmd
        .args([
            "-ss",
            &format!("{start}"),
            "-t",
            &format!("{}", len + 0.25),
            "-i",
        ])
        .arg(&cfg.input)
        .args([
            "-an",
            "-vf",
            &format!("fps={SRC_FPS},format=yuv420p"),
            "-frames:v",
            &n_src_frames.to_string(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("ffmpeg decode: {e}"))?;

    let color_args = [
        "-colorspace",
        cfg.color.space.as_str(),
        "-color_primaries",
        cfg.color.primaries.as_str(),
        "-color_trc",
        cfg.color.trc.as_str(),
        "-color_range",
        cfg.color.range.as_str(),
    ];

    let mut enc_cmd = Command::new("ffmpeg");
    enc_cmd.args(["-y", "-v", "error"]);
    if cfg.encoder == Encoder::Vaapi {
        enc_cmd.args(["-vaapi_device", VAAPI_DEV]);
    }
    enc_cmd.args([
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s",
        &format!("{w}x{h}"),
        "-framerate",
        &cfg.fps.to_string(),
    ]);
    enc_cmd.args(color_args);
    enc_cmd.args(["-i", "-"]);
    match cfg.encoder {
        Encoder::X264 => {
            enc_cmd.args([
                "-c:v",
                "libx264",
                "-preset",
                &cfg.preset,
                "-crf",
                &cfg.crf.to_string(),
                "-pix_fmt",
                "yuv420p",
            ]);
            enc_cmd.args(color_args);
        }
        Encoder::Vaapi => {
            enc_cmd.args([
                "-vf",
                "format=nv12,hwupload",
                "-c:v",
                "h264_vaapi",
                "-qp",
                &cfg.qp.to_string(),
            ]);
            enc_cmd.args(color_args);
        }
        Encoder::Nvenc => {
            enc_cmd.args([
                "-c:v",
                "h264_nvenc",
                "-preset",
                &cfg.preset,
                "-rc",
                "vbr",
                "-cq",
                &cfg.cq.to_string(),
                "-b:v",
                "0",
                "-pix_fmt",
                "yuv420p",
            ]);
            enc_cmd.args(color_args);
        }
        Encoder::Videotoolbox => {
            enc_cmd.args([
                "-c:v",
                "h264_videotoolbox",
                "-q:v",
                &cfg.vt_q.to_string(),
                "-pix_fmt",
                "yuv420p",
            ]);
            enc_cmd.args(color_args);
        }
    }
    let mut enc = enc_cmd
        .arg(part)
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| {
            let _ = dec.kill();
            let _ = dec.wait();
            format!("ffmpeg encode: {e}")
        })?;

    let mut rd = BufReader::with_capacity(1 << 22, dec.stdout.take().unwrap());
    let wr = BufWriter::with_capacity(1 << 22, enc.stdin.take().unwrap());

    let mut engine = match cfg.backend {
        Backend::Native => InterpEngine::Cpu(None),
        Backend::Vulkan => {
            let ctx = gpu_ctx
                .as_ref()
                .ok_or_else(|| "internal error: missing Vulkan GPU context".to_string())?;
            InterpEngine::Gpu {
                sess: Box::new(gpu::GpuSession::new(ctx.clone(), w, h)),
                ready: false,
            }
        }
        _ => unreachable!(),
    };

    let (dec_tx, dec_rx) =
        std::sync::mpsc::sync_channel::<Result<Option<Arc<interp::Frame>>, String>>(4);
    let (enc_tx, enc_rx) = std::sync::mpsc::sync_channel::<Arc<interp::Frame>>(6);

    let mut result = std::thread::scope(|scope| {
        let dec_handle = scope.spawn(move || loop {
            let res = interp::Frame::read(&mut rd, w, h)
                .map_err(|e| e.to_string())
                .map(|opt| opt.map(Arc::new));
            let done = !matches!(&res, Ok(Some(_)));
            if dec_tx.send(res).is_err() || done {
                break;
            }
        });

        let enc_handle = scope.spawn(move || -> Result<(), String> {
            let mut wr = wr;
            let mut out_res = Ok(());
            while let Ok(frame) = enc_rx.recv() {
                if let Err(e) = frame.write(&mut wr) {
                    out_res = Err(format!("write to encoder: {e}"));
                    break;
                }
            }
            drop(enc_rx);
            drop(wr);
            out_res
        });

        let pull = || -> Result<Option<Arc<interp::Frame>>, String> {
            match dec_rx.recv() {
                Ok(r) => r,
                Err(_) => Ok(None),
            }
        };

        let main_res = match pull() {
            Ok(Some(mut prev)) => {
                let mut next = match pull() {
                    Ok(nx) => nx,
                    Err(e) => {
                        drop(enc_tx);
                        drop(dec_rx);
                        let _ = enc_handle.join();
                        let _ = dec_handle.join();
                        return Err(e);
                    }
                };
                if let InterpEngine::Gpu { sess, .. } = &mut engine {
                    sess.upload_prev(&prev);
                    if let Some(nx) = &next {
                        sess.upload_next(nx);
                    }
                }
                let mut cur_src_idx = 0usize;
                let mut loop_res = Ok(());
                let mut pair_static: Option<bool> = None;

                for k in 0..n_total_out {
                    let target_src = (k * SRC_FPS) / cfg.fps;
                    while cur_src_idx < target_src {
                        if let Some(nx) = next.take() {
                            prev = nx;
                            next = match pull() {
                                Ok(f) => f,
                                Err(e) => {
                                    loop_res = Err(e);
                                    break;
                                }
                            };
                            if let InterpEngine::Gpu { sess, .. } = &mut engine {
                                sess.advance();
                                if let Some(nxf) = &next {
                                    sess.upload_next(nxf);
                                }
                            }
                        }
                        match &mut engine {
                            InterpEngine::Cpu(cached_mf) => *cached_mf = None,
                            InterpEngine::Gpu { ready, .. } => *ready = false,
                        }
                        pair_static = None;
                        cur_src_idx += 1;
                    }
                    if loop_res.is_err() {
                        break;
                    }

                    let num = (k * SRC_FPS) % cfg.fps;
                    let out_frame = if num == 0 {
                        prev.clone()
                    } else {
                        match &next {
                            Some(nx) => {
                                let is_st = *pair_static
                                    .get_or_insert_with(|| interp::frame_is_static(&prev, nx));
                                if is_st {
                                    prev.clone()
                                } else {
                                    let t = num as f32 / cfg.fps as f32;
                                    let fr = match &mut engine {
                                        InterpEngine::Cpu(cached_mf) => {
                                            let mf = cached_mf
                                                .get_or_insert_with(|| interp::estimate(&prev, nx));
                                            interp::interpolate_at(&prev, nx, mf, t)
                                        }
                                        InterpEngine::Gpu { sess, ready } => {
                                            if !*ready {
                                                sess.estimate();
                                                *ready = true;
                                            }
                                            sess.interpolate_at(t)
                                        }
                                    };
                                    Arc::new(fr)
                                }
                            }
                            None => prev.clone(),
                        }
                    };
                    if enc_tx.send(out_frame).is_err() {
                        loop_res = Err("encoder thread terminated early".to_string());
                        break;
                    }
                }
                loop_res
            }
            Ok(None) => Err("decoder produced no frames".to_string()),
            Err(e) => Err(e),
        };

        drop(enc_tx);
        drop(dec_rx);
        let enc_res = enc_handle
            .join()
            .unwrap_or_else(|_| Err("encoder thread panicked".to_string()));
        let _ = dec_handle.join();
        main_res.and(enc_res)
    });

    let _ = dec.kill();
    let _ = dec.wait();
    let st = enc.wait().map_err(|e| e.to_string())?;
    if result.is_ok() && !st.success() {
        result = Err(format!("encoder failed with {st}"));
    }
    result
}

// ---------------------------------------------------------------- orchestration

fn main() {
    let mut cfg = parse_args();
    let (w, h, dur, color) = probe(&cfg.input);
    cfg.src_w = w;
    cfg.src_h = h;
    cfg.color = color;
    if w == 0 || h == 0 || w % 2 != 0 || h % 2 != 0 {
        eprintln!("odd or zero frame sizes are not supported ({w}x{h})");
        std::process::exit(1);
    }
    if cfg.start < 0.0 || cfg.start >= dur {
        eprintln!("--start ({}) must be in [0, {dur:.3})", cfg.start);
        std::process::exit(1);
    }
    let total = cfg.limit.unwrap_or(dur - cfg.start).min(dur - cfg.start);
    if total <= 0.0 {
        eprintln!("--limit must be positive (got {total})");
        std::process::exit(1);
    }

    cfg.hwdecode_mode = if !cfg.hwdecode {
        HwDecode::Off
    } else if cfg!(target_os = "macos") && check_hwdecode(&cfg.input, "videotoolbox") {
        HwDecode::Videotoolbox
    } else if cfg.encoder != Encoder::Nvenc && Path::new(VAAPI_DEV).exists() {
        HwDecode::Vaapi
    } else if check_hwdecode(&cfg.input, "cuda") {
        HwDecode::Cuda
    } else {
        eprintln!("[{}] warning: --hwdecode requested but hardware decode unavailable; using CPU decode", fmt(0.0));
        HwDecode::Off
    };

    let n_chunks = (total / cfg.chunk as f64).ceil().max(1.0) as usize;
    if let Err(e) = std::fs::create_dir_all(&cfg.work) {
        eprintln!("cannot create work dir {}: {e}", cfg.work.display());
        std::process::exit(1);
    }
    if let Some(dc) = &cfg.drive_chunks {
        if let Err(e) = std::fs::create_dir_all(dc) {
            eprintln!("cannot create drive-chunks dir {}: {e}", dc.display());
            std::process::exit(1);
        }
        let d_params = dc.join("params.txt");
        let w_params = cfg.work.join("params.txt");
        if d_params.exists() && !w_params.exists() {
            if let Err(e) = std::fs::copy(&d_params, &w_params) {
                eprintln!("warning: could not copy {}: {e}", d_params.display());
            }
        }
    }
    if let Err(e) = check_or_write_params(&cfg) {
        eprintln!("ERROR: {e}");
        std::process::exit(1);
    }
    if let Some(dc) = &cfg.drive_chunks {
        let d_params = dc.join("params.txt");
        if !d_params.exists() {
            let _ = std::fs::copy(cfg.work.join("params.txt"), &d_params);
        }
    }

    let gpu_ctx = if cfg.backend == Backend::Vulkan {
        let ctx = gpu::GpuCtx::init().unwrap_or_else(|e| {
            eprintln!("GPU init failed: {e}");
            std::process::exit(1);
        });
        let api_name = if cfg!(target_os = "macos") { "Metal" } else { "Vulkan" };
        eprintln!("[{}] {api_name} GPU: {}", fmt(0.0), ctx.adapter_name);
        Some(ctx)
    } else {
        None
    };

    let t0 = Instant::now();
    eprintln!(
        "[{}] input {}  {}x{}  {}  ->  {} fps {}x{}",
        fmt(0.0),
        cfg.input.display(),
        w,
        h,
        fmt(total),
        cfg.fps,
        w,
        h
    );
    let enc_desc = match cfg.encoder {
        Encoder::X264 => format!("x264(crf={},preset={})", cfg.crf, cfg.preset),
        Encoder::Vaapi => format!("h264_vaapi(qp={})", cfg.qp),
        Encoder::Nvenc => format!("h264_nvenc(cq={},preset={})", cfg.cq, cfg.preset),
        Encoder::Videotoolbox => format!("h264_videotoolbox(q={})", cfg.vt_q),
    };
    let dec_desc = match cfg.hwdecode_mode {
        HwDecode::Off => "cpu",
        HwDecode::Vaapi => "vaapi",
        HwDecode::Cuda => "cuda",
        HwDecode::Videotoolbox => "videotoolbox",
    };
    eprintln!(
        "[{}] backend {:?}, encode {}, decode {}, {} chunks of {} s, {} workers, {} cpu threads",
        fmt(0.0),
        cfg.backend,
        enc_desc,
        dec_desc,
        n_chunks,
        cfg.chunk,
        cfg.workers,
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
    );

    let gpu_ctx = Arc::new(gpu_ctx);
    let next = Arc::new(AtomicUsize::new(0));
    let done = Arc::new(AtomicUsize::new(0));
    let worked = Arc::new(AtomicUsize::new(0)); // chunks actually processed (not skipped) - for ETA
    let failed = Arc::new(AtomicBool::new(false));
    let log = Arc::new(Mutex::new(()));
    let cfg = Arc::new(cfg);

    let mut handles = vec![];
    for wid in 0..cfg.workers {
        let (cfg, gpu_ctx, next, done, worked, failed, log) = (
            cfg.clone(),
            gpu_ctx.clone(),
            next.clone(),
            done.clone(),
            worked.clone(),
            failed.clone(),
            log.clone(),
        );
        handles.push(std::thread::spawn(move || {
            loop {
                if failed.load(Ordering::Relaxed) {
                    return;
                }
                let i = next.fetch_add(1, Ordering::SeqCst);
                if i >= n_chunks {
                    return;
                }
                let c_start = cfg.start + (i * cfg.chunk) as f64;
                let c_len = (cfg.chunk as f64).min(cfg.start + total - c_start);
                let chunk_name = format!("chunk_{i:05}.mp4");
                let fin = cfg.work.join(&chunk_name);
                let part = cfg.work.join(format!("chunk_{i:05}.part.mp4"));
                let drive_fin = cfg.drive_chunks.as_ref().map(|d| d.join(&chunk_name));

                if !fin.exists() {
                    if let Some(df) = &drive_fin {
                        if df.exists() {
                            let _ = std::fs::copy(df, &fin);
                        }
                    }
                }

                let t = Instant::now();
                let skipped = fin.exists();
                if !skipped {
                    let r = match cfg.backend {
                        Backend::Native | Backend::Vulkan => {
                            run_frame_backend(&cfg, &gpu_ctx, c_start, c_len, &part)
                        }
                        _ => run_ffmpeg_backend(&cfg, c_start, c_len, &part),
                    };
                    if let Err(e) =
                        r.and_then(|_| std::fs::rename(&part, &fin).map_err(|e| e.to_string()))
                    {
                        failed.store(true, Ordering::Relaxed);
                        let _g = log.lock().unwrap();
                        eprintln!(
                            "[{}] ERROR chunk {} (worker {}): {}",
                            fmt(t0.elapsed().as_secs_f64()),
                            i + 1,
                            wid,
                            e
                        );
                        return;
                    }
                    if let (Some(dc), Some(df)) = (&cfg.drive_chunks, &drive_fin) {
                        let d_tmp = dc.join(format!("{chunk_name}.tmp.{wid}"));
                        if let Err(e) = std::fs::copy(&fin, &d_tmp)
                            .and_then(|_| std::fs::rename(&d_tmp, df))
                        {
                            let _ = std::fs::remove_file(&d_tmp);
                            let _g = log.lock().unwrap();
                            eprintln!(
                                "[{}] warning: drive checkpoint failed for {}: {e}",
                                fmt(t0.elapsed().as_secs_f64()),
                                chunk_name
                            );
                        }
                    }
                    worked.fetch_add(1, Ordering::SeqCst);
                }
                let d = done.fetch_add(1, Ordering::SeqCst) + 1;
                let el = t0.elapsed().as_secs_f64();
                let wk = worked.load(Ordering::SeqCst).max(1);
                let eta = el / wk as f64 * (n_chunks - d) as f64;
                let _g = log.lock().unwrap();
                if skipped {
                    eprintln!(
                        "[{}] chunk {:>4}/{} already done, skipped",
                        fmt(el),
                        i + 1,
                        n_chunks
                    );
                } else {
                    eprintln!(
                        "[{}] chunk {:>4}/{} done in {:>6.1}s (worker {}, {:.2}x realtime) | {:>5.1}% | ETA {}",
                        fmt(el),
                        i + 1,
                        n_chunks,
                        t.elapsed().as_secs_f64(),
                        wid,
                        c_len / t.elapsed().as_secs_f64(),
                        100.0 * d as f64 / n_chunks as f64,
                        fmt(eta)
                    );
                }
            }
        }));
    }
    for h in handles {
        let _ = h.join();
    }
    if failed.load(Ordering::Relaxed) {
        eprintln!(
            "stopped on error. Re-run the same command to resume (finished chunks are kept)."
        );
        std::process::exit(1);
    }

    // ---- join chunks + audio
    eprintln!(
        "[{}] joining {} chunks + audio -> {}",
        fmt(t0.elapsed().as_secs_f64()),
        n_chunks,
        cfg.output.display()
    );
    let list = cfg.work.join("list.txt");
    let abs = std::fs::canonicalize(&cfg.work).unwrap_or_else(|e| {
        eprintln!("cannot resolve work dir {}: {e}", cfg.work.display());
        std::process::exit(1);
    });
    let mut s = String::new();
    for i in 0..n_chunks {
        let p = abs.join(format!("chunk_{i:05}.mp4"));
        let esc = p.to_string_lossy().replace('\'', "'\\''");
        s.push_str(&format!("file '{esc}'\n"));
    }
    if let Err(e) = std::fs::write(&list, s) {
        eprintln!("cannot write {}: {e}", list.display());
        std::process::exit(1);
    }
    let mut cmd = Command::new("ffmpeg");
    cmd.args([
        "-y", "-v", "error", "-nostdin", "-f", "concat", "-safe", "0", "-i",
    ])
    .arg(&list);
    if cfg.start > 0.0 || cfg.limit.is_some() {
        cmd.args(["-ss", &format!("{}", cfg.start), "-t", &format!("{total}")]);
    }
    cmd.arg("-i")
        .arg(&cfg.audio)
        .args(["-map", "0:v", "-map", "1:a?", "-c", "copy", "-shortest"])
        .arg(&cfg.output);
    let st = cmd.status().unwrap_or_else(|e| {
        eprintln!(
            "ffmpeg join failed to start: {e}; chunks are kept in {}",
            cfg.work.display()
        );
        std::process::exit(1);
    });
    if !st.success() {
        eprintln!(
            "join failed ({st}); chunks are kept in {}",
            cfg.work.display()
        );
        std::process::exit(1);
    }
    if !cfg.keep {
        let _ = std::fs::remove_dir_all(&cfg.work);
    }
    eprintln!(
        "[{}] DONE -> {}",
        fmt(t0.elapsed().as_secs_f64()),
        cfg.output.display()
    );
}
