//! vidboost v2.0 - Real-time GPU optical-flow frame interpolation, upscaling, and live capture engine.
//!
//! Architecture:
//!   3-stage decoupled pipeline connected by bounded(2) crossbeam channels and reusable NV12 buffer pools:
//!     1. Ingest Thread: reads NV12 frames from file or v4l2 live capture, attaches monotonic PTS.
//!        In live mode, full channel drops the oldest queued frame rather than stalling capture.
//!     2. GPU/CPU Worker Thread: 2-slot ping-pong NV12 texture ring, 4-level Luma pyramid, 5x5 Census,
//!        coarse-to-fine flow to 1/2 res, fused warp+upscale+sharpen uber-shader.
//!     3. Encode/Mux Thread: writes output NV12 frames from reusable pool to VA-API/x264 FFmpeg pipe.

mod gpu;
mod interp;

use crossbeam_channel::{bounded, Receiver, Sender, TrySendError};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, UNIX_EPOCH};

pub const DEFAULT_SRC_FPS: usize = 30;
const VAAPI_DEV: &str = "/dev/dri/renderD128";
const RING_CAP: usize = 2;
const POOL_SIZE: usize = 6;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Backend {
    Vulkan,      // v2.0 Vulkan/Metal GPU compute (Luma Census L3->L1 + fused warp/upscale)
    Native,      // v2.0 CPU fallback mirroring GPU algorithm
    FfmpegMci,   // ffmpeg minterpolate, quality settings
    FfmpegFast,  // ffmpeg minterpolate, lighter settings
    FfmpegBlend, // ffmpeg frame blending (fast, ghosting)
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Encoder {
    Vaapi,        // Intel Quick Sync / VAAPI hardware H.264 (h264_vaapi) - default when available
    X264,         // CPU software H.264 (libx264)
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
    input: Option<PathBuf>,
    live_dev: Option<String>,
    audio_dev: Option<String>,
    audio_backend: Option<String>,
    output: PathBuf,
    audio: Option<PathBuf>,
    work: PathBuf,
    drive_chunks: Option<PathBuf>,
    backend: Backend,
    encoder: Encoder,
    hwdecode: bool,
    hwdecode_mode: HwDecode,
    in_fps: usize,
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
    out_w: usize,
    out_h: usize,
    capture_w: usize,
    capture_h: usize,
    color: ColorTags,
}

fn fmt(sec: f64) -> String {
    let s = sec.max(0.0) as u64;
    format!("{}:{:02}:{:02}", s / 3600, s % 3600 / 60, s % 60)
}

fn parse_res(s: &str) -> Option<(usize, usize)> {
    let (w, h) = s.split_once('x').or_else(|| s.split_once('X'))?;
    let w = w.trim().parse::<usize>().ok()?;
    let h = h.trim().parse::<usize>().ok()?;
    if w >= 16 && h >= 16 && w % 2 == 0 && h % 2 == 0 {
        Some((w, h))
    } else {
        None
    }
}

fn usage() -> ! {
    eprintln!(
        "vidboost v2.0 - real-time GPU frame interpolation & upscaling

File mode:
  vidboost -i input.mp4 [-o output.mp4] [options]

Live capture mode:
  vidboost --live /dev/video0 [-o live_capture.mkv] [options]

Options:
  -i FILE              input video (e.g. 30 fps or 60 fps duplicated capture)
  --live DEV           live v4l2 capture device (e.g. /dev/video0); outputs .mkv by default
  -o FILE              output video (default: <input>_boosted.mp4 or live_capture.mkv)
  --resolution WxH     target output resolution (enables GPU EASU+CAS upscaling if > input)
  --capture-size WxH   v4l2 capture resolution in --live mode (default: 1920x1080)
  --in-fps N           source/capture frame rate                            (default: 30)
  --fps N              target output frame rate (>= in-fps, e.g. 60, 120)   (default: 60)
  --audio FILE         take audio from this file in file mode (default: input)
  --audio-device DEV   live audio input device (PulseAudio name or ALSA hw:X,Y)
  --audio-backend NAME pulse | alsa                                         (default: auto)
  --backend NAME       vulkan | metal | gpu | native | ffmpeg-mci | ffmpeg-fast | ffmpeg-blend (default: vulkan)
  --encoder NAME       vaapi | x264 | nvenc | videotoolbox                  (default: vaapi if available, else x264)
  --hwdecode           decode input on GPU (VAAPI, CUDA, or VideoToolbox)   (default: off)
  --no-hwdecode        force CPU decoding
  --chunk SECS         chunk length in seconds for file mode                (default: 60)
  --workers N          parallel chunk workers in file mode                  (default: auto)
  --qp N               h264_vaapi quality, lower = better                   (default: 20)
  --crf N              x264 quality, lower = better                         (default: 16)
  --cq N               h264_nvenc quality, lower = better                   (default: 18)
  --vt-q N             h264_videotoolbox quality (1..100), higher = better  (default: 65)
  --preset NAME        encoder preset (x264: veryfast; nvenc: p5)           (default: auto)
  --work DIR           scratch directory for chunks                         (default: ./vidboost_work)
  --drive-chunks DIR   optional mirror dir to checkpoint chunks
  --keep               keep chunk files after finishing
  --start SECS         only process from this time (file mode)
  --limit SECS         only process this many seconds (file mode)"
    );
    std::process::exit(2)
}

fn vaapi_available() -> bool {
    Path::new(VAAPI_DEV).exists()
}

fn parse_args() -> Cfg {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let mut input: Option<PathBuf> = None;
    let mut live_dev: Option<String> = None;
    let mut audio_dev: Option<String> = None;
    let mut audio_backend: Option<String> = None;
    let mut output: Option<PathBuf> = None;
    let mut audio: Option<PathBuf> = None;
    let mut work = PathBuf::from("vidboost_work");
    let mut drive_chunks = None;
    let mut backend = Backend::Vulkan;
    let mut encoder = if vaapi_available() {
        Encoder::Vaapi
    } else {
        Encoder::X264
    };
    let mut encoder_explicit = false;
    let mut hwdecode = false;
    let mut in_fps = DEFAULT_SRC_FPS;
    let mut fps = 60usize;
    let mut chunk = 60usize;
    let mut workers = 0usize;
    let mut crf = 16u32;
    let mut qp = 20u32;
    let mut cq = 18u32;
    let mut vt_q = 65u32;
    let mut preset = "veryfast".to_string();
    let mut preset_set = false;
    let mut keep = false;
    let mut start = 0.0f64;
    let mut limit = None;
    let mut out_res: Option<(usize, usize)> = None;
    let mut cap_res: Option<(usize, usize)> = None;

    let mut i = 0;
    while i < a.len() {
        let val = |idx: usize| -> String { a.get(idx + 1).cloned().unwrap_or_else(|| usage()) };
        match a[i].as_str() {
            "-i" => {
                input = Some(PathBuf::from(val(i)));
                i += 1;
            }
            "--live" => {
                live_dev = Some(val(i));
                i += 1;
            }
            "-o" => {
                output = Some(PathBuf::from(val(i)));
                i += 1;
            }
            "--audio" => {
                audio = Some(PathBuf::from(val(i)));
                i += 1;
            }
            "--audio-device" => {
                audio_dev = Some(val(i));
                i += 1;
            }
            "--audio-backend" => {
                let v = val(i);
                if v != "pulse" && v != "alsa" {
                    usage();
                }
                audio_backend = Some(v);
                i += 1;
            }
            "--resolution" => {
                out_res = Some(parse_res(&val(i)).unwrap_or_else(|| {
                    eprintln!("invalid --resolution (expected even WxH, e.g. 1920x1080)");
                    std::process::exit(2);
                }));
                i += 1;
            }
            "--capture-size" => {
                cap_res = Some(parse_res(&val(i)).unwrap_or_else(|| {
                    eprintln!("invalid --capture-size (expected even WxH, e.g. 1920x1080)");
                    std::process::exit(2);
                }));
                i += 1;
            }
            "--work" => {
                work = PathBuf::from(val(i));
                i += 1;
            }
            "--drive-chunks" => {
                drive_chunks = Some(PathBuf::from(val(i)));
                i += 1;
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
                i += 1;
            }
            "--encoder" => {
                encoder_explicit = true;
                encoder = match val(i).as_str() {
                    "x264" => Encoder::X264,
                    "vaapi" => Encoder::Vaapi,
                    "nvenc" => Encoder::Nvenc,
                    "videotoolbox" | "vt" => Encoder::Videotoolbox,
                    _ => usage(),
                };
                i += 1;
            }
            "--hwdecode" => hwdecode = true,
            "--no-hwdecode" => hwdecode = false,
            "--in-fps" => {
                in_fps = val(i).parse().unwrap_or_else(|_| usage());
                i += 1;
            }
            "--fps" => {
                fps = val(i).parse().unwrap_or_else(|_| usage());
                i += 1;
            }
            "--chunk" => {
                chunk = val(i).parse().unwrap_or_else(|_| usage());
                i += 1;
            }
            "--workers" => {
                workers = val(i).parse().unwrap_or_else(|_| usage());
                i += 1;
            }
            "--crf" => {
                crf = val(i).parse().unwrap_or_else(|_| usage());
                i += 1;
            }
            "--qp" => {
                qp = val(i).parse().unwrap_or_else(|_| usage());
                i += 1;
            }
            "--cq" => {
                cq = val(i).parse().unwrap_or_else(|_| usage());
                i += 1;
            }
            "--vt-q" => {
                vt_q = val(i).parse().unwrap_or_else(|_| usage());
                i += 1;
            }
            "--preset" => {
                preset = val(i);
                preset_set = true;
                i += 1;
            }
            "--start" => {
                start = val(i).parse().unwrap_or_else(|_| usage());
                i += 1;
            }
            "--limit" => {
                limit = Some(val(i).parse().unwrap_or_else(|_| usage()));
                i += 1;
            }
            "--keep" => keep = true,
            "-h" | "--help" => usage(),
            _ => usage(),
        }
        i += 1;
    }

    if encoder == Encoder::Vaapi && !vaapi_available() {
        if encoder_explicit {
            eprintln!(
                "warning: --encoder vaapi requested but {} is unavailable; falling back to libx264",
                VAAPI_DEV
            );
        }
        encoder = Encoder::X264;
    }
    if encoder == Encoder::Nvenc && !preset_set {
        preset = "p5".to_string();
    }
    if in_fps == 0 || fps < in_fps {
        eprintln!("--fps ({fps}) must be >= --in-fps ({in_fps}) and > 0");
        std::process::exit(2);
    }
    if input.is_none() && live_dev.is_none() {
        usage();
    }
    if input.is_some() && live_dev.is_some() {
        eprintln!("cannot specify both -i and --live");
        std::process::exit(2);
    }

    let output = output.unwrap_or_else(|| {
        if live_dev.is_some() {
            PathBuf::from("live_capture.mkv")
        } else {
            let inp = input.as_ref().unwrap();
            let stem = inp
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "output".to_string());
            inp.with_file_name(format!("{stem}_boosted.mp4"))
        }
    });
    let audio = audio.or_else(|| input.clone());
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    if workers == 0 {
        workers = match backend {
            Backend::Native => (cpus / 4).clamp(1, 3),
            Backend::Vulkan => 1,
            _ => (cpus / 2).max(1),
        };
    }

    let (capture_w, capture_h) = cap_res.unwrap_or(match out_res {
        Some((ow, oh)) if ow <= 1920 && oh <= 1080 => (ow, oh),
        _ => (1920, 1080),
    });
    let (out_w, out_h) = out_res.unwrap_or((0, 0));

    Cfg {
        input,
        live_dev,
        audio_dev,
        audio_backend,
        output,
        audio,
        work,
        drive_chunks,
        backend,
        encoder,
        hwdecode,
        hwdecode_mode: HwDecode::Off,
        in_fps,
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
        out_w,
        out_h,
        capture_w,
        capture_h,
        color: ColorTags::default(),
    }
}

fn build_params_entries(cfg: &Cfg) -> Result<Vec<(&'static str, String)>, String> {
    let inp = cfg.input.as_ref().ok_or("missing input")?;
    let input_path = std::fs::canonicalize(inp)
        .unwrap_or_else(|_| inp.clone())
        .to_string_lossy()
        .into_owned();
    let meta = std::fs::metadata(inp)
        .map_err(|e| format!("cannot stat input {}: {e}", inp.display()))?;
    let input_size = meta.len().to_string();
    let input_mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| format!("{}.{:09}", d.as_secs(), d.subsec_nanos()))
        .unwrap_or_else(|| "unknown".to_string());

    let mut entries = vec![
        ("version", "2.0".to_string()),
        ("input", input_path),
        ("input_size", input_size),
        ("input_mtime", input_mtime),
        ("backend", format!("{:?}", cfg.backend)),
        ("encoder", format!("{:?}", cfg.encoder)),
        ("hwdecode", cfg.hwdecode.to_string()),
        ("in_fps", cfg.in_fps.to_string()),
        ("fps", cfg.fps.to_string()),
        ("out_res", format!("{}x{}", cfg.out_w, cfg.out_h)),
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
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-v", "error", "-nostdin", "-hwaccel", hwaccel]);
    if hwaccel == "vaapi" {
        cmd.args(["-hwaccel_device", VAAPI_DEV]);
    }
    cmd.args(["-t", "0.2", "-i"])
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

// ---------------------------------------------------------------- ffmpeg minterpolate backends

fn run_ffmpeg_backend(cfg: &Cfg, start: f64, len: f64, part: &Path) -> Result<(), String> {
    let inp = cfg.input.as_ref().ok_or("missing input")?;
    let fps = cfg.fps;
    let interp = match cfg.backend {
        Backend::FfmpegMci => format!("minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"),
        Backend::FfmpegFast => format!("minterpolate=fps={fps}:mi_mode=mci:mc_mode=obmc:me_mode=bilat:me=epzs:vsbmc=0:search_param=16"),
        Backend::FfmpegBlend => format!("minterpolate=fps={fps}:mi_mode=blend"),
        Backend::Native | Backend::Vulkan => unreachable!(),
    };
    let mut vf = format!("fps={},{}", cfg.in_fps, interp);
    if cfg.out_w != cfg.src_w || cfg.out_h != cfg.src_h {
        vf.push_str(&format!(",scale={}:{}:flags=lanczos", cfg.out_w, cfg.out_h));
    }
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
    .arg(inp)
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
            cmd.args(["-c:v", "h264_vaapi", "-qp", &cfg.qp.to_string(), "-bf", "0"]);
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

// ---------------------------------------------------------------- v2.0 3-Stage Async Pipeline (NV12 + VAAPI)

enum InterpEngine {
    Cpu(Option<interp::MotionField>),
    Gpu {
        sess: Box<gpu::GpuSession>,
        ready: bool,
    },
}

fn spawn_nv12_encoder(
    cfg: &Cfg,
    out_path: &Path,
    live_mode: bool,
    audio_live: Option<(&str, &str)>,
) -> Result<std::process::Child, String> {
    let (ow, oh) = (cfg.out_w, cfg.out_h);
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
    if live_mode {
        enc_cmd.args(["-use_wallclock_as_timestamps", "1"]);
    }
    enc_cmd.args([
        "-f",
        "rawvideo",
        "-pix_fmt",
        "nv12",
        "-s",
        &format!("{ow}x{oh}"),
        "-r",
        &cfg.fps.to_string(),
    ]);
    enc_cmd.args(color_args);
    enc_cmd.args(["-i", "pipe:0"]);

    if let Some((a_fmt, a_dev)) = audio_live {
        enc_cmd.args([
            "-use_wallclock_as_timestamps",
            "1",
            "-thread_queue_size",
            "512",
            "-f",
            a_fmt,
            "-i",
            a_dev,
        ]);
    }

    match cfg.encoder {
        Encoder::Vaapi => {
            enc_cmd.args([
                "-vf",
                "format=nv12,hwupload",
                "-c:v",
                "h264_vaapi",
                "-qp",
                &cfg.qp.to_string(),
                "-bf",
                "0",
            ]);
            enc_cmd.args(color_args);
        }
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
            if live_mode {
                enc_cmd.args(["-tune", "zerolatency"]);
            }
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
            if live_mode {
                enc_cmd.args(["-bf", "0"]);
            }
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

    if audio_live.is_some() {
        enc_cmd.args(["-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k"]);
    }
    if live_mode {
        enc_cmd.args(["-f", "matroska"]);
    }

    enc_cmd
        .arg(out_path)
        .stdin(Stdio::piped())
        .spawn()
        .map_err(|e| format!("ffmpeg encode: {e}"))
}

type FramePool = (Sender<Box<interp::Frame>>, Receiver<Box<interp::Frame>>);

fn init_pools(sw: usize, sh: usize, ow: usize, oh: usize) -> (FramePool, FramePool) {
    let (in_pool_tx, in_pool_rx) = bounded::<Box<interp::Frame>>(POOL_SIZE);
    let (out_pool_tx, out_pool_rx) = bounded::<Box<interp::Frame>>(POOL_SIZE);
    for _ in 0..POOL_SIZE {
        let _ = in_pool_tx.send(Box::new(interp::Frame::new_zeroed(sw, sh)));
        let _ = out_pool_tx.send(Box::new(interp::Frame::new_zeroed(ow, oh)));
    }
    ((in_pool_tx, in_pool_rx), (out_pool_tx, out_pool_rx))
}

fn emit_original_frame(
    prev: &interp::Frame,
    engine: &InterpEngine,
    out_pool_rx: &Receiver<Box<interp::Frame>>,
    sw: usize,
    sh: usize,
    ow: usize,
    oh: usize,
) -> Box<interp::Frame> {
    let mut out = out_pool_rx
        .recv()
        .unwrap_or_else(|_| Box::new(interp::Frame::new_zeroed(ow, oh)));
    out.pts_us = prev.pts_us;
    if ow == sw && oh == sh {
        out.data.copy_from_slice(&prev.data);
    } else {
        match engine {
            InterpEngine::Gpu { sess, .. } => sess.upscale_prev_into(&mut out),
            InterpEngine::Cpu(_) => interp::upscale_into(prev, &mut out),
        }
    }
    out
}

fn emit_interp_frame(
    prev: &interp::Frame,
    next: &interp::Frame,
    t: f32,
    engine: &mut InterpEngine,
    out_pool_rx: &Receiver<Box<interp::Frame>>,
    ow: usize,
    oh: usize,
) -> Box<interp::Frame> {
    let mut out = out_pool_rx
        .recv()
        .unwrap_or_else(|_| Box::new(interp::Frame::new_zeroed(ow, oh)));
    let dt = (next.pts_us.saturating_sub(prev.pts_us)) as f64;
    out.pts_us = prev.pts_us + (dt * t as f64).round() as u64;
    match engine {
        InterpEngine::Cpu(cached_mf) => {
            let mf = cached_mf.get_or_insert_with(|| interp::estimate(prev, next));
            interp::interpolate_at_into(prev, next, mf, t, &mut out);
        }
        InterpEngine::Gpu { sess, ready } => {
            if !*ready {
                sess.estimate();
                *ready = true;
            }
            sess.interpolate_at_into(t, &mut out);
        }
    }
    out
}

fn run_frame_backend(
    cfg: &Cfg,
    gpu_ctx: &Option<Arc<gpu::GpuCtx>>,
    start: f64,
    len: f64,
    part: &Path,
) -> Result<(), String> {
    let inp = cfg.input.as_ref().ok_or("missing input")?;
    let (sw, sh) = (cfg.src_w, cfg.src_h);
    let (ow, oh) = (cfg.out_w, cfg.out_h);
    let n_total_out = (len * cfg.fps as f64).round() as usize;
    let n_src_frames = (n_total_out.saturating_sub(1) * cfg.in_fps) / cfg.fps + 2;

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
        .arg(inp)
        .args([
            "-an",
            "-vf",
            &format!("fps={},format=nv12", cfg.in_fps),
            "-frames:v",
            &n_src_frames.to_string(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "nv12",
            "-",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("ffmpeg decode: {e}"))?;

    let mut enc = spawn_nv12_encoder(cfg, part, false, None).inspect_err(|_| {
        let _ = dec.kill();
        let _ = dec.wait();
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
                sess: Box::new(gpu::GpuSession::new(ctx.clone(), sw, sh, ow, oh)),
                ready: false,
            }
        }
        _ => unreachable!(),
    };

    let ((in_pool_tx, in_pool_rx), (out_pool_tx, out_pool_rx)) = init_pools(sw, sh, ow, oh);
    let (dec_tx, dec_rx) = bounded::<Result<Option<Box<interp::Frame>>, String>>(RING_CAP);
    let (enc_tx, enc_rx) = bounded::<Box<interp::Frame>>(RING_CAP);

    let mut result = std::thread::scope(|scope| {
        // Stage 1: Ingest Thread (NV12 read into pooled buffer + monotonic PTS)
        let t_epoch = Instant::now();
        let dec_handle = scope.spawn(move || while let Ok(mut buf) = in_pool_rx.recv() {
            match buf.read_into(&mut rd) {
                Ok(true) => {
                    buf.pts_us = t_epoch.elapsed().as_micros() as u64;
                    if dec_tx.send(Ok(Some(buf))).is_err() {
                        break;
                    }
                }
                Ok(false) => {
                    let _ = dec_tx.send(Ok(None));
                    break;
                }
                Err(e) => {
                    let _ = dec_tx.send(Err(e.to_string()));
                    break;
                }
            }
        });

        // Stage 3: Encode/Mux Thread (writes pooled NV12 frame -> recycles buffer)
        let out_pool_tx_enc = out_pool_tx.clone();
        let enc_handle = scope.spawn(move || -> Result<(), String> {
            let mut wr = wr;
            let mut out_res = Ok(());
            while let Ok(frame) = enc_rx.recv() {
                let wr_res = frame.write(&mut wr);
                let _ = out_pool_tx_enc.try_send(frame);
                if let Err(e) = wr_res {
                    out_res = Err(format!("write to encoder: {e}"));
                    break;
                }
            }
            drop(enc_rx);
            drop(wr);
            out_res
        });

        // Stage 2: GPU/CPU Worker Thread
        let pull = || -> Result<Option<Box<interp::Frame>>, String> {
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
                        drop(in_pool_tx);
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
                    let target_src = (k * cfg.in_fps) / cfg.fps;
                    while cur_src_idx < target_src {
                        if let Some(nx) = next.take() {
                            let old_prev = std::mem::replace(&mut prev, nx);
                            let _ = in_pool_tx.try_send(old_prev);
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

                    let num = (k * cfg.in_fps) % cfg.fps;
                    let out_frame = if num == 0 {
                        emit_original_frame(&prev, &engine, &out_pool_rx, sw, sh, ow, oh)
                    } else {
                        match &next {
                            Some(nx) => {
                                let is_st = *pair_static
                                    .get_or_insert_with(|| interp::frame_is_static(&prev, nx));
                                if is_st {
                                    emit_original_frame(&prev, &engine, &out_pool_rx, sw, sh, ow, oh)
                                } else {
                                    let t = num as f32 / cfg.fps as f32;
                                    emit_interp_frame(
                                        &prev,
                                        nx,
                                        t,
                                        &mut engine,
                                        &out_pool_rx,
                                        ow,
                                        oh,
                                    )
                                }
                            }
                            None => emit_original_frame(&prev, &engine, &out_pool_rx, sw, sh, ow, oh),
                        }
                    };
                    if enc_tx.send(out_frame).is_err() {
                        loop_res = Err("encoder thread terminated early".to_string());
                        break;
                    }
                }
                let _ = in_pool_tx.try_send(prev);
                if let Some(nx) = next {
                    let _ = in_pool_tx.try_send(nx);
                }
                loop_res
            }
            Ok(None) => Err("decoder produced no frames".to_string()),
            Err(e) => Err(e),
        };

        drop(enc_tx);
        drop(dec_rx);
        drop(in_pool_tx);
        drop(out_pool_tx);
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

// ---------------------------------------------------------------- Live Capture Card Mode (Phase 4)

fn probe_v4l2_supports_nv12(dev: &str, w: usize, h: usize, fps: usize) -> bool {
    Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-nostdin",
            "-f",
            "v4l2",
            "-input_format",
            "nv12",
            "-video_size",
            &format!("{w}x{h}"),
            "-framerate",
            &fps.to_string(),
            "-i",
            dev,
            "-frames:v",
            "1",
            "-f",
            "null",
            "-",
        ])
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn detect_audio_backend(cfg: &Cfg) -> Option<(&'static str, String)> {
    let dev = cfg.audio_dev.as_ref()?;
    let backend = match cfg.audio_backend.as_deref() {
        Some("pulse") => "pulse",
        Some("alsa") => "alsa",
        _ => {
            if dev.starts_with("hw:") || dev.starts_with("plughw:") || dev.starts_with("default:CARD=") {
                "alsa"
            } else {
                "pulse"
            }
        }
    };
    Some((backend, dev.clone()))
}

fn run_live_capture(cfg: &Cfg, gpu_ctx: &Option<Arc<gpu::GpuCtx>>) -> Result<(), String> {
    let dev = cfg.live_dev.as_ref().ok_or("missing --live device")?;
    let (sw, sh) = (cfg.capture_w, cfg.capture_h);
    let (ow, oh) = (cfg.out_w, cfg.out_h);
    if sw % 2 != 0 || sh % 2 != 0 || ow % 2 != 0 || oh % 2 != 0 {
        return Err(format!("odd frame sizes unsupported (in {sw}x{sh}, out {ow}x{oh})"));
    }

    let use_nv12 = probe_v4l2_supports_nv12(dev, sw, sh, cfg.in_fps);
    let mut cap_cmd = Command::new("ffmpeg");
    cap_cmd.args(["-v", "error", "-nostdin"]);
    if use_nv12 {
        cap_cmd.args([
            "-f",
            "v4l2",
            "-input_format",
            "nv12",
            "-video_size",
            &format!("{sw}x{sh}"),
            "-framerate",
            &cfg.in_fps.to_string(),
            "-i",
            dev,
        ]);
    } else {
        if vaapi_available() {
            cap_cmd.args(["-hwaccel", "vaapi", "-hwaccel_device", VAAPI_DEV]);
        }
        cap_cmd.args([
            "-f",
            "v4l2",
            "-input_format",
            "mjpeg",
            "-video_size",
            &format!("{sw}x{sh}"),
            "-framerate",
            &cfg.in_fps.to_string(),
            "-i",
            dev,
            "-vf",
            "format=nv12",
        ]);
    }
    cap_cmd.args(["-an", "-f", "rawvideo", "-pix_fmt", "nv12", "-"]);

    let mut cap = cap_cmd
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("v4l2 capture spawn failed: {e}"))?;

    let audio_live = detect_audio_backend(cfg);
    let audio_pair = audio_live.as_ref().map(|(b, d)| (*b, d.as_str()));
    let mut enc = spawn_nv12_encoder(cfg, &cfg.output, true, audio_pair).inspect_err(|_| {
        let _ = cap.kill();
        let _ = cap.wait();
    })?;

    eprintln!(
        "[live] {} ({} {}x{}@{} -> {}x{}@{}) -> {} (press 'q'+Enter to stop cleanly)",
        dev,
        if use_nv12 { "nv12" } else { "mjpeg->nv12" },
        sw,
        sh,
        cfg.in_fps,
        ow,
        oh,
        cfg.fps,
        cfg.output.display()
    );

    let mut rd = BufReader::with_capacity(1 << 22, cap.stdout.take().unwrap());
    let wr = BufWriter::with_capacity(1 << 22, enc.stdin.take().unwrap());

    let mut engine = match cfg.backend {
        Backend::Native => InterpEngine::Cpu(None),
        Backend::Vulkan => {
            let ctx = gpu_ctx
                .as_ref()
                .ok_or_else(|| "internal error: missing Vulkan GPU context".to_string())?;
            InterpEngine::Gpu {
                sess: Box::new(gpu::GpuSession::new(ctx.clone(), sw, sh, ow, oh)),
                ready: false,
            }
        }
        _ => return Err("live mode requires --backend vulkan or native".to_string()),
    };

    let stop_flag = Arc::new(AtomicBool::new(false));
    let stop_stdin = stop_flag.clone();
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        let mut line = String::new();
        while stdin.lock().read_line(&mut line).is_ok() {
            if line.trim().eq_ignore_ascii_case("q") {
                stop_stdin.store(true, Ordering::Relaxed);
                break;
            }
            line.clear();
        }
    });

    let ((in_pool_tx, in_pool_rx), (out_pool_tx, out_pool_rx)) = init_pools(sw, sh, ow, oh);
    let (dec_tx, dec_rx) = bounded::<Box<interp::Frame>>(RING_CAP);
    let (enc_tx, enc_rx) = bounded::<Box<interp::Frame>>(RING_CAP);
    let dropped_frames = Arc::new(AtomicUsize::new(0));
    let ratio = (cfg.fps / cfg.in_fps).max(1);

    let mut result = std::thread::scope(|scope| {
        // Stage 1: Live Ingest Thread — drops oldest queued frame if bounded(2) channel is full
        let dec_rx_drop = dec_rx.clone();
        let in_pool_tx_drop = in_pool_tx.clone();
        let dropped_cnt = dropped_frames.clone();
        let stop_cap = stop_flag.clone();
        let t_epoch = Instant::now();
        let dec_handle = scope.spawn(move || {
            while !stop_cap.load(Ordering::Relaxed) {
                let mut buf = match in_pool_rx.try_recv() {
                    Ok(b) => b,
                    Err(_) => match dec_rx_drop.try_recv() {
                        Ok(stale) => {
                            dropped_cnt.fetch_add(1, Ordering::Relaxed);
                            stale
                        }
                        Err(_) => match in_pool_rx.recv() {
                            Ok(b) => b,
                            Err(_) => break,
                        },
                    },
                };
                match buf.read_into(&mut rd) {
                    Ok(true) => {
                        buf.pts_us = t_epoch.elapsed().as_micros() as u64;
                        match dec_tx.try_send(buf) {
                            Ok(()) => {}
                            Err(TrySendError::Full(fresh)) => {
                                // Drop oldest queued frame so capture never stalls
                                if let Ok(oldest) = dec_rx_drop.try_recv() {
                                    dropped_cnt.fetch_add(1, Ordering::Relaxed);
                                    let _ = in_pool_tx_drop.try_send(oldest);
                                }
                                if dec_tx.try_send(fresh).is_err() {
                                    break;
                                }
                            }
                            Err(TrySendError::Disconnected(_)) => break,
                        }
                    }
                    Ok(false) | Err(_) => break,
                }
            }
        });

        // Stage 3: Live Encode/Mux Thread
        let out_pool_tx_enc = out_pool_tx.clone();
        let enc_handle = scope.spawn(move || -> Result<(), String> {
            let mut wr = wr;
            let mut out_res = Ok(());
            while let Ok(frame) = enc_rx.recv() {
                let wr_res = frame.write(&mut wr);
                let _ = out_pool_tx_enc.try_send(frame);
                if let Err(e) = wr_res {
                    out_res = Err(format!("write to live encoder: {e}"));
                    break;
                }
            }
            drop(enc_rx);
            drop(wr);
            out_res
        });

        // Stage 2: GPU Worker Thread
        let mut main_res = Ok(());
        if let Ok(mut prev) = dec_rx.recv() {
            if let InterpEngine::Gpu { sess, .. } = &mut engine {
                sess.upload_prev(&prev);
            }
            let mut pairs_done = 0usize;
            let t_stat = Instant::now();
            while !stop_flag.load(Ordering::Relaxed) {
                let curr = match dec_rx.recv() {
                    Ok(c) => c,
                    Err(_) => break,
                };
                if let InterpEngine::Gpu { sess, ready } = &mut engine {
                    sess.upload_next(&curr);
                    *ready = false;
                } else if let InterpEngine::Cpu(mf) = &mut engine {
                    *mf = None;
                }

                // Emit original upscaled frame (prev)
                let f_orig = emit_original_frame(&prev, &engine, &out_pool_rx, sw, sh, ow, oh);
                if enc_tx.send(f_orig).is_err() {
                    main_res = Err("live encoder stopped".to_string());
                    let _ = in_pool_tx.try_send(curr);
                    break;
                }

                // Emit interpolated frames (e.g. t = 0.5 for 30->60fps)
                let is_st = interp::frame_is_static(&prev, &curr);
                for sub in 1..ratio {
                    let out_frame = if is_st {
                        emit_original_frame(&prev, &engine, &out_pool_rx, sw, sh, ow, oh)
                    } else {
                        let t = sub as f32 / ratio as f32;
                        emit_interp_frame(&prev, &curr, t, &mut engine, &out_pool_rx, ow, oh)
                    };
                    if enc_tx.send(out_frame).is_err() {
                        main_res = Err("live encoder stopped".to_string());
                        break;
                    }
                }
                if main_res.is_err() {
                    let _ = in_pool_tx.try_send(curr);
                    break;
                }

                if let InterpEngine::Gpu { sess, .. } = &mut engine {
                    sess.advance();
                }
                let old_prev = std::mem::replace(&mut prev, curr);
                let _ = in_pool_tx.try_send(old_prev);

                pairs_done += 1;
                if pairs_done.is_multiple_of(150) {
                    let secs = t_stat.elapsed().as_secs_f64();
                    let ms_per_pair = (secs * 1000.0) / pairs_done as f64;
                    let drops = dropped_frames.load(Ordering::Relaxed);
                    eprintln!(
                        "[live {:.1}s] {} pairs | {:.1} ms/pair ({:.1} out fps) | dropped {}",
                        secs,
                        pairs_done,
                        ms_per_pair,
                        (pairs_done * ratio) as f64 / secs.max(0.001),
                        drops
                    );
                }
            }
            let _ = in_pool_tx.try_send(prev);
        }

        drop(enc_tx);
        drop(dec_rx);
        drop(in_pool_tx);
        drop(out_pool_tx);
        let enc_res = enc_handle
            .join()
            .unwrap_or_else(|_| Err("live encoder thread panicked".to_string()));
        let _ = dec_handle.join();
        main_res.and(enc_res)
    });

    let _ = cap.kill();
    let _ = cap.wait();
    let st = enc.wait().map_err(|e| e.to_string())?;
    if result.is_ok() && !st.success() {
        result = Err(format!("live encoder failed with {st}"));
    }
    result
}

// ---------------------------------------------------------------- orchestration

fn main() {
    let mut cfg = parse_args();

    let gpu_ctx = if cfg.backend == Backend::Vulkan {
        let ctx = gpu::GpuCtx::init().unwrap_or_else(|e| {
            eprintln!("GPU init failed: {e}");
            std::process::exit(1);
        });
        let api_name = if cfg!(target_os = "macos") { "Metal" } else { "Vulkan" };
        eprintln!(
            "[{}] {api_name} GPU: {} (f16={})",
            fmt(0.0),
            ctx.adapter_name,
            ctx.uses_f16
        );
        Some(ctx)
    } else {
        None
    };

    if cfg.live_dev.is_some() {
        if cfg.out_w == 0 || cfg.out_h == 0 {
            cfg.out_w = cfg.capture_w;
            cfg.out_h = cfg.capture_h;
        }
        if let Err(e) = run_live_capture(&cfg, &gpu_ctx) {
            eprintln!("ERROR: {e}");
            std::process::exit(1);
        }
        return;
    }

    let inp = cfg.input.as_ref().unwrap().clone();
    let (w, h, dur, color) = probe(&inp);
    cfg.src_w = w;
    cfg.src_h = h;
    if cfg.out_w == 0 || cfg.out_h == 0 {
        cfg.out_w = w;
        cfg.out_h = h;
    }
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
    } else if cfg!(target_os = "macos") && check_hwdecode(&inp, "videotoolbox") {
        HwDecode::Videotoolbox
    } else if cfg.encoder != Encoder::Nvenc && vaapi_available() && check_hwdecode(&inp, "vaapi") {
        HwDecode::Vaapi
    } else if check_hwdecode(&inp, "cuda") {
        HwDecode::Cuda
    } else {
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

    let t0 = Instant::now();
    eprintln!(
        "[{}] input {}  {}x{} @ {}fps ({})  ->  {}x{} @ {}fps",
        fmt(0.0),
        inp.display(),
        w,
        h,
        cfg.in_fps,
        fmt(total),
        cfg.out_w,
        cfg.out_h,
        cfg.fps,
    );
    let enc_desc = match cfg.encoder {
        Encoder::Vaapi => format!("h264_vaapi(qp={},bf=0,nv12)", cfg.qp),
        Encoder::X264 => format!("x264(crf={},preset={})", cfg.crf, cfg.preset),
        Encoder::Nvenc => format!("h264_nvenc(cq={},preset={})", cfg.cq, cfg.preset),
        Encoder::Videotoolbox => format!("h264_videotoolbox(q={})", cfg.vt_q),
    };
    let dec_desc = match cfg.hwdecode_mode {
        HwDecode::Off => "cpu(nv12)",
        HwDecode::Vaapi => "vaapi(nv12)",
        HwDecode::Cuda => "cuda(nv12)",
        HwDecode::Videotoolbox => "videotoolbox(nv12)",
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
    let worked = Arc::new(AtomicUsize::new(0));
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
        handles.push(std::thread::spawn(move || loop {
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
                let c_secs = t.elapsed().as_secs_f64();
                let ms_per_in_frame = (c_secs * 1000.0) / (c_len * cfg.in_fps as f64).max(1.0);
                eprintln!(
                    "[{}] chunk {:>4}/{} done in {:>5.2}s ({:.1} ms/frame, worker {}, {:.2}x realtime) | {:>5.1}% | ETA {}",
                    fmt(el),
                    i + 1,
                    n_chunks,
                    c_secs,
                    ms_per_in_frame,
                    wid,
                    c_len / c_secs,
                    100.0 * d as f64 / n_chunks as f64,
                    fmt(eta)
                );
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
    if let Some(audio_path) = &cfg.audio {
        cmd.arg("-i")
            .arg(audio_path)
            .args(["-map", "0:v", "-map", "1:a?", "-c", "copy", "-shortest"]);
    } else {
        cmd.args(["-c", "copy"]);
    }
    cmd.arg(&cfg.output);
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
