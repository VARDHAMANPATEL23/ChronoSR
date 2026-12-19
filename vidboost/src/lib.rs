//! vidboost v2.5 library - Real-time GPU optical-flow frame interpolation,
//! super-resolution (`none`/`sgsr`/`fsr1`/`tsr`), and live capture engine.

pub mod gpu;
pub mod interp;
pub mod upscale;

use crossbeam_channel::{bounded, Receiver, Sender, TrySendError};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, BufWriter};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Instant, UNIX_EPOCH};
use upscale::UpscaleMode;

pub const DEFAULT_SRC_FPS: usize = 30;
const VAAPI_DEV: &str = "/dev/dri/renderD128";
const RING_CAP: usize = 2;
const POOL_SIZE: usize = 6;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Backend {
    Vulkan,
    Native,
    FfmpegMci,
    FfmpegFast,
    FfmpegBlend,
}

impl Backend {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Vulkan => "GPU (Vulkan / Metal / DX12)",
            Self::Native => "Native CPU",
            Self::FfmpegMci => "FFmpeg MCI",
            Self::FfmpegFast => "FFmpeg Fast",
            Self::FfmpegBlend => "FFmpeg Blend",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Encoder {
    Vaapi,
    X264,
    Nvenc,
    Videotoolbox,
}

impl Encoder {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Vaapi => "VA-API (h264_vaapi)",
            Self::X264 => "x264 (CPU libx264)",
            Self::Nvenc => "NVENC (h264_nvenc)",
            Self::Videotoolbox => "VideoToolbox (h264_videotoolbox)",
        }
    }

    pub fn cli_flag(&self) -> &'static str {
        match self {
            Self::Vaapi => "vaapi",
            Self::X264 => "x264",
            Self::Nvenc => "nvenc",
            Self::Videotoolbox => "videotoolbox",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum HwDecode {
    Off,
    Vaapi,
    Cuda,
    Videotoolbox,
}

#[derive(Clone, Debug)]
pub struct ColorTags {
    pub space: String,
    pub primaries: String,
    pub trc: String,
    pub range: String,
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

#[derive(Clone, Debug)]
pub struct Cfg {
    pub input: Option<PathBuf>,
    pub live_dev: Option<String>,
    pub audio_dev: Option<String>,
    pub audio_backend: Option<String>,
    pub output: PathBuf,
    pub audio: Option<PathBuf>,
    pub work: PathBuf,
    pub drive_chunks: Option<PathBuf>,
    pub backend: Backend,
    pub encoder: Encoder,
    pub hwdecode: bool,
    pub hwdecode_mode: HwDecode,
    pub auto_tune: bool,
    pub in_fps: usize,
    pub fps: usize,
    pub chunk: usize,
    pub workers: usize,
    pub crf: u32,
    pub qp: u32,
    pub cq: u32,
    pub vt_q: u32,
    pub preset: String,
    pub keep: bool,
    pub start: f64,
    pub limit: Option<f64>,
    pub upscale: Option<UpscaleMode>,
    pub upscale_mode: UpscaleMode,
    pub scale: Option<f64>,
    pub sharpness: f32,
    pub src_w: usize,
    pub src_h: usize,
    pub out_w: usize,
    pub out_h: usize,
    pub capture_w: usize,
    pub capture_h: usize,
    pub color: ColorTags,
    pub read_stdin_quit: bool,
}

impl Default for Cfg {
    fn default() -> Self {
        Self {
            input: None,
            live_dev: None,
            audio_dev: None,
            audio_backend: None,
            output: PathBuf::from("output_boosted.mp4"),
            audio: None,
            work: PathBuf::from("vidboost_work"),
            drive_chunks: None,
            backend: Backend::Vulkan,
            encoder: default_encoder(),
            hwdecode: false,
            hwdecode_mode: HwDecode::Off,
            auto_tune: false,
            in_fps: DEFAULT_SRC_FPS,
            fps: 60,
            chunk: 60,
            workers: 0,
            crf: 16,
            qp: 20,
            cq: 18,
            vt_q: 65,
            preset: "veryfast".to_string(),
            keep: false,
            start: 0.0,
            limit: None,
            upscale: None,
            upscale_mode: UpscaleMode::None,
            scale: None,
            sharpness: 0.2,
            src_w: 0,
            src_h: 0,
            out_w: 0,
            out_h: 0,
            capture_w: 1920,
            capture_h: 1080,
            color: ColorTags::default(),
            read_stdin_quit: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct MediaInfo {
    pub width: usize,
    pub height: usize,
    pub duration_secs: f64,
    pub fps_est: Option<f64>,
    pub has_audio: bool,
    pub color: ColorTags,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceTier {
    DiscreteWorkstation,
    IntegratedLaptop,
    MobileTile,
    CpuFallback,
}

impl DeviceTier {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::DiscreteWorkstation => "Discrete GPU",
            Self::IntegratedLaptop => "Integrated Shared-TDP GPU",
            Self::MobileTile => "Mobile Tile GPU",
            Self::CpuFallback => "CPU Fallback",
        }
    }
}

#[derive(Clone, Debug)]
pub struct HardwarePresetRecommendation {
    pub tier: DeviceTier,
    pub backend: Backend,
    pub upscale: UpscaleMode,
    pub encoder: Encoder,
    pub hwdecode: bool,
    pub workers: usize,
    pub reason: String,
}

#[derive(Clone, Debug)]
pub struct GpuSummary {
    pub adapter_name: String,
    pub api_name: String,
    pub device_type: String,
    pub device_tier: DeviceTier,
    pub max_texture_dim_2d: u32,
    pub max_wg_storage_bytes: u32,
    pub uses_f16: bool,
    pub has_timestamps: bool,
}

pub fn classify_device_tier(device_type: &str, adapter_name: &str) -> DeviceTier {
    let lower = adapter_name.to_ascii_lowercase();
    if lower.contains("adreno")
        || lower.contains("mali")
        || lower.contains("immortalis")
        || lower.contains("powervr")
        || lower.contains("apple") && (lower.contains("a1") || lower.contains("mobile"))
    {
        return DeviceTier::MobileTile;
    }
    match device_type {
        "DiscreteGpu" => DeviceTier::DiscreteWorkstation,
        "IntegratedGpu" => DeviceTier::IntegratedLaptop,
        "Cpu" => DeviceTier::CpuFallback,
        _ => {
            if lower.contains("uhd") || lower.contains("iris") || lower.contains("radeon graphics") {
                DeviceTier::IntegratedLaptop
            } else {
                DeviceTier::DiscreteWorkstation
            }
        }
    }
}

pub fn recommend_hardware_preset(
    gpu: Option<&GpuSummary>,
    preferred_enc: Encoder,
) -> HardwarePresetRecommendation {
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let Some(g) = gpu else {
        return HardwarePresetRecommendation {
            tier: DeviceTier::CpuFallback,
            backend: Backend::Native,
            upscale: UpscaleMode::None,
            encoder: preferred_enc,
            hwdecode: false,
            workers: (cpus / 4).clamp(1, 3),
            reason: "No hardware GPU adapter detected; falling back to SIMD CPU workers.".into(),
        };
    };
    match g.device_tier {
        DeviceTier::DiscreteWorkstation => HardwarePresetRecommendation {
            tier: g.device_tier,
            backend: Backend::Vulkan,
            upscale: UpscaleMode::Fsr1,
            encoder: preferred_enc,
            hwdecode: true,
            workers: 2,
            reason: "Discrete GPU detected: separate media engine supports HW decode + FSR1/TSR headroom."
                .into(),
        },
        DeviceTier::IntegratedLaptop => HardwarePresetRecommendation {
            tier: g.device_tier,
            backend: Backend::Vulkan,
            upscale: UpscaleMode::Sgsr,
            encoder: preferred_enc,
            hwdecode: cfg!(target_os = "macos"),
            workers: 1,
            reason: "Shared-TDP iGPU: SGSR v1 single-pass spatial + CPU decode preserves 60fps EU budget."
                .into(),
        },
        DeviceTier::MobileTile => HardwarePresetRecommendation {
            tier: g.device_tier,
            backend: Backend::Vulkan,
            upscale: UpscaleMode::Sgsr,
            encoder: preferred_enc,
            hwdecode: true,
            workers: 1,
            reason: "Mobile tile GPU: single-pass SGSR v1 minimizes tile-memory & bandwidth pressure."
                .into(),
        },
        DeviceTier::CpuFallback => HardwarePresetRecommendation {
            tier: DeviceTier::CpuFallback,
            backend: Backend::Native,
            upscale: UpscaleMode::None,
            encoder: preferred_enc,
            hwdecode: false,
            workers: (cpus / 4).clamp(1, 3),
            reason: "Software adapter: using multi-core Native AVX/Rayon backend.".into(),
        },
    }
}

#[derive(Clone, Debug)]
pub enum ProgressEvent {
    Log(String),
    GpuReady(GpuSummary),
    Started {
        total_chunks: usize,
        duration_secs: f64,
        in_w: usize,
        in_h: usize,
        out_w: usize,
        out_h: usize,
        upscale: UpscaleMode,
        fps: usize,
    },
    ChunkDone {
        chunk_idx: usize,
        total_chunks: usize,
        skipped: bool,
        elapsed_secs: f64,
        chunk_secs: f64,
        ms_per_frame: f64,
        realtime_x: f64,
        eta_secs: f64,
        pct: f64,
        gpu: Option<gpu::GpuPassTimings>,
    },
    LiveStats {
        pairs: usize,
        dropped: usize,
        ms_per_pair: f64,
        out_fps: f64,
        elapsed_secs: f64,
        gpu: Option<gpu::GpuPassTimings>,
    },
    Finished(PathBuf),
}

fn cmd_new(prog: &str) -> Command {
    let mut cmd = Command::new(prog);
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000);
    }
    let _ = &mut cmd;
    cmd
}

fn emit_log(events: &Option<Sender<ProgressEvent>>, msg: impl Into<String>) {
    let s = msg.into();
    if let Some(tx) = events {
        let _ = tx.send(ProgressEvent::Log(s));
    } else {
        eprintln!("{s}");
    }
}

pub fn format_duration(sec: f64) -> String {
    let s = sec.max(0.0) as u64;
    format!("{}:{:02}:{:02}", s / 3600, s % 3600 / 60, s % 60)
}

pub fn parse_res(s: &str) -> Option<(usize, usize)> {
    let (w, h) = s.split_once('x').or_else(|| s.split_once('X'))?;
    let w = w.trim().parse::<usize>().ok()?;
    let h = h.trim().parse::<usize>().ok()?;
    if w >= 16 && h >= 16 && w.is_multiple_of(2) && h.is_multiple_of(2) {
        Some((w, h))
    } else {
        None
    }
}

pub fn vaapi_available() -> bool {
    cfg!(target_os = "linux") && Path::new(VAAPI_DEV).exists()
}

pub fn ffmpeg_has_encoder(name: &str) -> bool {
    cmd_new("ffmpeg")
        .args(["-v", "error", "-encoders"])
        .output()
        .map(|o| o.status.success() && String::from_utf8_lossy(&o.stdout).contains(name))
        .unwrap_or(false)
}

pub fn check_ffmpeg() -> Result<String, String> {
    let out = cmd_new("ffmpeg")
        .arg("-version")
        .output()
        .map_err(|e| format!("ffmpeg not found on PATH: {e}"))?;
    if !out.status.success() {
        return Err("ffmpeg -version exited with non-zero status".to_string());
    }
    let first = String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()
        .unwrap_or("ffmpeg")
        .trim()
        .to_string();
    Ok(first)
}

fn ffmpeg_supports_input_thread_queue_size_from_version(ver_line: &str) -> bool {
    let Some(token) = ver_line
        .split_once("version ")
        .and_then(|(_, rest)| rest.split_whitespace().next())
    else {
        return true;
    };
    if token.starts_with("N-") {
        return false;
    }
    let version = token.strip_prefix(['n', 'v']).unwrap_or(token);
    let digits = version.bytes().take_while(u8::is_ascii_digit).count();
    match version[..digits].parse::<u32>() {
        Ok(major) => major < 9,
        Err(_) => true,
    }
}

fn ffmpeg_supports_input_thread_queue_size() -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        check_ffmpeg()
            .map(|line| ffmpeg_supports_input_thread_queue_size_from_version(&line))
            .unwrap_or(true)
    })
}

pub fn default_encoder() -> Encoder {
    if vaapi_available() {
        Encoder::Vaapi
    } else if cfg!(target_os = "macos") && ffmpeg_has_encoder("h264_videotoolbox") {
        Encoder::Videotoolbox
    } else {
        Encoder::X264
    }
}

pub fn probe_gpu() -> Result<GpuSummary, String> {
    let ctx = gpu::GpuCtx::init()?;
    let api_name = ctx.backend_api.clone();
    let device_tier = classify_device_tier(&ctx.device_type, &ctx.adapter_name);
    Ok(GpuSummary {
        adapter_name: ctx.adapter_name.clone(),
        api_name,
        device_type: ctx.device_type.clone(),
        device_tier,
        max_texture_dim_2d: ctx.max_texture_dim_2d,
        max_wg_storage_bytes: ctx.max_wg_storage_bytes,
        uses_f16: ctx.uses_f16,
        has_timestamps: ctx.has_timestamps,
    })
}

pub fn print_probe_report() {
    let ff = check_ffmpeg();
    let gpu = probe_gpu();
    let enc = default_encoder();
    let rec = recommend_hardware_preset(gpu.as_ref().ok(), enc);
    println!("ChronoSR / vidboost v3.0 Hardware Probe");
    println!("  OS / Arch       : {} / {}", std::env::consts::OS, std::env::consts::ARCH);
    match &gpu {
        Ok(g) => {
            println!("  GPU Adapter     : {}", g.adapter_name);
            println!("  Compute API     : {} ({})", g.api_name, g.device_type);
            println!("  Device Tier     : {}", g.device_tier.as_str());
            println!(
                "  Compute Limits  : f16={}, timestamps={}, maxTex2D={}, maxWgShmem={} B",
                g.uses_f16, g.has_timestamps, g.max_texture_dim_2d, g.max_wg_storage_bytes
            );
        }
        Err(e) => println!("  GPU Adapter     : unavailable ({e})"),
    }
    match ff {
        Ok(v) => println!("  FFmpeg          : {v}"),
        Err(e) => println!("  FFmpeg          : {e}"),
    }
    println!(
        "  HW Encoders     : vaapi={}, nvenc={}, videotoolbox={}",
        vaapi_available(),
        ffmpeg_has_encoder("h264_nvenc"),
        cfg!(target_os = "macos") && ffmpeg_has_encoder("h264_videotoolbox")
    );
    println!(
        "  Recommended     : --backend {} --upscale {} --encoder {} {}--workers {}",
        match rec.backend {
            Backend::Vulkan => "vulkan",
            Backend::Native => "native",
            _ => "vulkan",
        },
        rec.upscale.as_str(),
        rec.encoder.cli_flag(),
        if rec.hwdecode { "--hwdecode " } else { "" },
        rec.workers
    );
    println!("  Rationale       : {}", rec.reason);
}

pub fn default_output_for_input(inp: &Path) -> PathBuf {
    let stem = inp
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "output".to_string());
    inp.with_file_name(format!("{stem}_boosted.mp4"))
}

pub fn resolve_output_dims_and_mode(cfg: &mut Cfg, sw: usize, sh: usize) {
    if let Some(sc) = cfg.scale {
        let ow = (((sw as f64 * sc).round() as usize) & !1).max(16);
        let oh = (((sh as f64 * sc).round() as usize) & !1).max(16);
        cfg.out_w = ow;
        cfg.out_h = oh;
    } else if cfg.out_w == 0 || cfg.out_h == 0 {
        cfg.out_w = sw;
        cfg.out_h = sh;
    }
    let scaling = cfg.out_w != sw || cfg.out_h != sh;
    cfg.upscale_mode = match cfg.upscale {
        Some(m) => m,
        None => {
            if scaling {
                UpscaleMode::Sgsr
            } else {
                UpscaleMode::None
            }
        }
    };
}

pub fn probe_media(input: &Path) -> Result<MediaInfo, String> {
    let o = cmd_new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,width,height,r_frame_rate,color_space,color_primaries,color_transfer,color_range:format=duration",
            "-of",
            "default=nw=1",
        ])
        .arg(input)
        .output()
        .map_err(|e| format!("cannot run ffprobe: {e}"))?;
    if !o.status.success() {
        let err = String::from_utf8_lossy(&o.stderr);
        return Err(format!(
            "could not probe {}: {}",
            input.display(),
            err.trim()
        ));
    }
    let s = String::from_utf8_lossy(&o.stdout);
    let get_str = |k: &str| -> Option<String> {
        s.lines()
            .find_map(|l| l.strip_prefix(&format!("{k}=")))
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty() && v != "unknown")
    };
    let get = |k: &str| get_str(k).and_then(|v| v.parse::<f64>().ok());
    let has_audio = s.lines().any(|l| l.trim() == "codec_type=audio");
    let fps_est = get_str("r_frame_rate").and_then(|r| {
        if let Some((num, den)) = r.split_once('/') {
            let n = num.parse::<f64>().ok()?;
            let d = den.parse::<f64>().ok()?;
            if d > 0.0 && n > 0.0 {
                Some(n / d)
            } else {
                None
            }
        } else {
            r.parse::<f64>().ok()
        }
    });
    let norm_space = |v: Option<String>| -> String {
        match v.as_deref() {
            Some(
                s @ ("rgb" | "bt709" | "fcc" | "bt470bg" | "smpte170m" | "smpte240m" | "ycgco"
                | "bt2020nc" | "bt2020c" | "smpte2085"),
            ) => s.to_string(),
            _ => "bt709".to_string(),
        }
    };
    let norm_prim = |v: Option<String>| -> String {
        match v.as_deref() {
            Some(
                s @ ("bt709" | "bt470m" | "bt470bg" | "smpte170m" | "smpte240m" | "film" | "bt2020"
                | "smpte428" | "smpte431" | "smpte432"),
            ) => s.to_string(),
            _ => "bt709".to_string(),
        }
    };
    let norm_trc = |v: Option<String>| -> String {
        match v.as_deref() {
            Some("bt470m") => "gamma22".to_string(),
            Some("bt470bg") => "gamma28".to_string(),
            Some(
                s @ ("bt709" | "gamma22" | "gamma28" | "smpte170m" | "smpte240m" | "linear"
                | "log100" | "log316" | "iec61966-2-4" | "bt1361e" | "iec61966-2-1"
                | "bt2020-10" | "bt2020-12" | "smpte2084" | "arib-std-b67"),
            ) => s.to_string(),
            _ => "bt709".to_string(),
        }
    };
    let norm_range = |v: Option<String>| -> String {
        match v.as_deref() {
            Some(s @ ("tv" | "pc" | "mpeg" | "jpeg")) => s.to_string(),
            _ => "tv".to_string(),
        }
    };
    let color = ColorTags {
        space: norm_space(get_str("color_space")),
        primaries: norm_prim(get_str("color_primaries")),
        trc: norm_trc(get_str("color_transfer")),
        range: norm_range(get_str("color_range")),
    };
    match (get("width"), get("height"), get("duration")) {
        (Some(w), Some(h), Some(d)) => Ok(MediaInfo {
            width: w as usize,
            height: h as usize,
            duration_secs: d,
            fps_est,
            has_audio,
            color,
        }),
        _ => Err(format!(
            "could not read video dimensions/duration from {}",
            input.display()
        )),
    }
}

pub fn print_usage() {
    eprintln!(
        "vidboost v3.0 - cross-platform GPU optical-flow framegen, super-resolution & live capture

File mode:
  vidboost -i input.mp4 [-o output.mp4] [options]

Live capture mode:
  vidboost --live /dev/video0 [-o live_capture.mkv] [options]

Hardware diagnostic:
  vidboost --probe

Options:
  -i FILE              input video (e.g. 30 fps or 60 fps duplicated capture)
  --live DEV           live capture device (/dev/video0 on Linux, AVFoundation/DirectShow index/name); outputs .mkv by default
  -o FILE              output video (default: <input>_boosted.mp4 or live_capture.mkv)
  --probe              inspect device GPU compute API, FP16/limits, HW encoders & recommended preset
  --auto-tune          auto-select optimal upscaler, workers & decode mode for detected GPU tier
  --upscale MODE       none | sgsr | fsr1 | tsr (default: none at 1:1, sgsr when scaling)
  --scale F            output scale factor (e.g. 1.5, 2.0); enforces even NV12 dimensions
  --out-res WxH        target output resolution (alias: --resolution WxH)
  --sharpness F        adaptive sharpening strength in 0.0..=1.0          (default: 0.2)
  --capture-size WxH   capture resolution in --live mode                   (default: 1920x1080)
  --in-fps N           source/capture frame rate                           (default: 30)
  --fps N              target output frame rate (>= in-fps, e.g. 60, 120)  (default: 60)
  --audio FILE         take audio from this file in file mode (default: input)
  --audio-device DEV   live audio input device (PulseAudio/ALSA/AVFoundation/DirectShow)
  --audio-backend NAME pulse | alsa | avfoundation | dshow                 (default: auto)
  --backend NAME       vulkan | metal | dx12 | gpu | native | ffmpeg-mci | ffmpeg-fast | ffmpeg-blend (default: vulkan)
  --encoder NAME       vaapi | x264 | nvenc | videotoolbox                 (default: auto)
  --hwdecode           decode input on GPU (VAAPI, CUDA, or VideoToolbox)  (default: off)
  --no-hwdecode        force CPU decoding
  --chunk SECS         chunk length in seconds for file mode               (default: 60)
  --workers N          parallel chunk workers in file mode                 (default: auto)
  --qp N               h264_vaapi quality, lower = better                  (default: 20, 23 in --live)
  --crf N              x264 quality, lower = better                        (default: 16)
  --cq N               h264_nvenc quality, lower = better                  (default: 18)
  --vt-q N             h264_videotoolbox quality (1..100), higher = better (default: 65)
  --preset NAME        encoder preset (x264: veryfast; nvenc: p5)          (default: auto)
  --work DIR           scratch directory for chunks                        (default: ./vidboost_work)
  --drive-chunks DIR   optional mirror dir to checkpoint chunks
  --keep               keep chunk files after finishing
  --start SECS         only process from this time (file mode)
  --limit SECS         only process this many seconds (file mode)"
    );
}

pub enum CliParseOutcome {
    Help,
    Probe,
    Config(Box<Cfg>),
}

pub fn parse_cli_args(args: &[String]) -> Result<CliParseOutcome, String> {
    let mut cfg = Cfg {
        read_stdin_quit: true,
        ..Cfg::default()
    };
    let mut output: Option<PathBuf> = None;
    let mut audio: Option<PathBuf> = None;
    let mut encoder_explicit = false;
    let mut preset_set = false;
    let mut qp_explicit = false;
    let mut workers = 0usize;
    let mut out_res: Option<(usize, usize)> = None;
    let mut cap_res: Option<(usize, usize)> = None;

    let mut i = 0;
    while i < args.len() {
        let val = |idx: usize| -> Result<String, String> {
            args.get(idx + 1)
                .cloned()
                .ok_or_else(|| format!("missing value for {}", args[idx]))
        };
        match args[i].as_str() {
            "-i" => {
                cfg.input = Some(PathBuf::from(val(i)?));
                i += 1;
            }
            "--live" => {
                cfg.live_dev = Some(val(i)?);
                i += 1;
            }
            "-o" => {
                output = Some(PathBuf::from(val(i)?));
                i += 1;
            }
            "--audio" => {
                audio = Some(PathBuf::from(val(i)?));
                i += 1;
            }
            "--audio-device" => {
                cfg.audio_dev = Some(val(i)?);
                i += 1;
            }
            "--audio-backend" => {
                let v = val(i)?;
                if !matches!(v.as_str(), "pulse" | "alsa" | "avfoundation" | "dshow") {
                    return Err(format!("invalid --audio-backend '{v}'"));
                }
                cfg.audio_backend = Some(v);
                i += 1;
            }
            "--upscale" => {
                let v = val(i)?;
                cfg.upscale = Some(UpscaleMode::parse(&v).ok_or_else(|| {
                    "invalid --upscale mode (expected: none | sgsr | fsr1 | tsr)".to_string()
                })?);
                i += 1;
            }
            "--scale" => {
                let sc: f64 = val(i)?
                    .parse()
                    .map_err(|_| "invalid --scale float".to_string())?;
                if !sc.is_finite() || sc <= 0.0 {
                    return Err(format!("--scale must be positive (got {sc})"));
                }
                cfg.scale = Some(sc);
                i += 1;
            }
            "--out-res" | "--resolution" => {
                out_res = Some(parse_res(&val(i)?).ok_or_else(|| {
                    "invalid --out-res (expected even WxH, e.g. 1920x1080)".to_string()
                })?);
                i += 1;
            }
            "--sharpness" => {
                let sh: f32 = val(i)?
                    .parse()
                    .map_err(|_| "invalid --sharpness float".to_string())?;
                if !sh.is_finite() {
                    return Err("invalid --sharpness".to_string());
                }
                cfg.sharpness = sh.clamp(0.0, 1.0);
                i += 1;
            }
            "--capture-size" => {
                cap_res = Some(parse_res(&val(i)?).ok_or_else(|| {
                    "invalid --capture-size (expected even WxH, e.g. 1920x1080)".to_string()
                })?);
                i += 1;
            }
            "--work" => {
                cfg.work = PathBuf::from(val(i)?);
                i += 1;
            }
            "--drive-chunks" => {
                cfg.drive_chunks = Some(PathBuf::from(val(i)?));
                i += 1;
            }
            "--backend" => {
                let v = val(i)?;
                cfg.backend = match v.as_str() {
                    "native" => Backend::Native,
                    "vulkan" | "metal" | "dx12" | "gpu" => Backend::Vulkan,
                    "ffmpeg-mci" => Backend::FfmpegMci,
                    "ffmpeg-fast" => Backend::FfmpegFast,
                    "ffmpeg-blend" => Backend::FfmpegBlend,
                    _ => return Err(format!("invalid --backend '{v}'")),
                };
                i += 1;
            }
            "--encoder" => {
                encoder_explicit = true;
                let v = val(i)?;
                cfg.encoder = match v.as_str() {
                    "x264" => Encoder::X264,
                    "vaapi" => Encoder::Vaapi,
                    "nvenc" => Encoder::Nvenc,
                    "videotoolbox" | "vt" => Encoder::Videotoolbox,
                    _ => return Err(format!("invalid --encoder '{v}'")),
                };
                i += 1;
            }
            "--hwdecode" => cfg.hwdecode = true,
            "--no-hwdecode" => cfg.hwdecode = false,
            "--in-fps" => {
                cfg.in_fps = val(i)?
                    .parse()
                    .map_err(|_| "invalid --in-fps".to_string())?;
                i += 1;
            }
            "--fps" => {
                cfg.fps = val(i)?.parse().map_err(|_| "invalid --fps".to_string())?;
                i += 1;
            }
            "--chunk" => {
                cfg.chunk = val(i)?
                    .parse::<usize>()
                    .map_err(|_| "invalid --chunk".to_string())?
                    .max(1);
                i += 1;
            }
            "--workers" => {
                workers = val(i)?
                    .parse()
                    .map_err(|_| "invalid --workers".to_string())?;
                i += 1;
            }
            "--crf" => {
                cfg.crf = val(i)?.parse().map_err(|_| "invalid --crf".to_string())?;
                i += 1;
            }
            "--qp" => {
                qp_explicit = true;
                cfg.qp = val(i)?.parse().map_err(|_| "invalid --qp".to_string())?;
                i += 1;
            }
            "--cq" => {
                cfg.cq = val(i)?.parse().map_err(|_| "invalid --cq".to_string())?;
                i += 1;
            }
            "--vt-q" => {
                cfg.vt_q = val(i)?.parse().map_err(|_| "invalid --vt-q".to_string())?;
                i += 1;
            }
            "--preset" => {
                cfg.preset = val(i)?;
                preset_set = true;
                i += 1;
            }
            "--start" => {
                cfg.start = val(i)?.parse().map_err(|_| "invalid --start".to_string())?;
                i += 1;
            }
            "--limit" => {
                cfg.limit = Some(val(i)?.parse().map_err(|_| "invalid --limit".to_string())?);
                i += 1;
            }
            "--keep" => cfg.keep = true,
            "--probe" => return Ok(CliParseOutcome::Probe),
            "--auto-tune" => cfg.auto_tune = true,
            "-h" | "--help" => return Ok(CliParseOutcome::Help),
            other => return Err(format!("unknown argument '{other}'")),
        }
        i += 1;
    }

    if cfg.encoder == Encoder::Vaapi && !vaapi_available() {
        if encoder_explicit {
            eprintln!(
                "warning: --encoder vaapi requested but {} is unavailable; falling back to libx264",
                VAAPI_DEV
            );
        }
        cfg.encoder = Encoder::X264;
    }
    if cfg.encoder == Encoder::Nvenc && !preset_set {
        cfg.preset = "p5".to_string();
    }
    if cfg.in_fps == 0 || cfg.fps < cfg.in_fps {
        return Err(format!(
            "--fps ({}) must be >= --in-fps ({}) and > 0",
            cfg.fps, cfg.in_fps
        ));
    }
    if cfg.input.is_none() && cfg.live_dev.is_none() {
        return Ok(CliParseOutcome::Help);
    }
    if cfg.input.is_some() && cfg.live_dev.is_some() {
        return Err("cannot specify both -i and --live".to_string());
    }
    if out_res.is_some() && cfg.scale.is_some() {
        return Err("cannot specify both --out-res and --scale".to_string());
    }
    if cfg.live_dev.is_some() && !qp_explicit {
        cfg.qp = 23;
    }

    cfg.output = output.unwrap_or_else(|| {
        if cfg.live_dev.is_some() {
            PathBuf::from("live_capture.mkv")
        } else {
            default_output_for_input(cfg.input.as_ref().unwrap())
        }
    });
    cfg.audio = audio.or_else(|| cfg.input.clone());
    cfg.workers = resolve_worker_count(cfg.backend, workers);

    let (capture_w, capture_h) = cap_res.unwrap_or(match out_res {
        Some((ow, oh)) if ow <= 1920 && oh <= 1080 && cfg.scale.is_none() => (ow, oh),
        _ => (1920, 1080),
    });
    cfg.capture_w = capture_w;
    cfg.capture_h = capture_h;
    let (out_w, out_h) = out_res.unwrap_or((0, 0));
    cfg.out_w = out_w;
    cfg.out_h = out_h;

    Ok(CliParseOutcome::Config(Box::new(cfg)))
}

pub fn resolve_worker_count(backend: Backend, requested: usize) -> usize {
    if requested > 0 {
        return requested;
    }
    let cpus = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    match backend {
        Backend::Native => (cpus / 4).clamp(1, 3),
        Backend::Vulkan => 1,
        _ => (cpus / 2).max(1),
    }
}

fn build_params_entries(cfg: &Cfg) -> Result<Vec<(&'static str, String)>, String> {
    let inp = cfg.input.as_ref().ok_or("missing input")?;
    let input_path = std::fs::canonicalize(inp)
        .unwrap_or_else(|_| inp.clone())
        .to_string_lossy()
        .into_owned();
    let meta =
        std::fs::metadata(inp).map_err(|e| format!("cannot stat input {}: {e}", inp.display()))?;
    let input_size = meta.len().to_string();
    let input_mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| format!("{}.{:09}", d.as_secs(), d.subsec_nanos()))
        .unwrap_or_else(|| "unknown".to_string());

    let mut entries = vec![
        ("version", "2.5".to_string()),
        ("input", input_path),
        ("input_size", input_size),
        ("input_mtime", input_mtime),
        ("backend", format!("{:?}", cfg.backend)),
        ("encoder", format!("{:?}", cfg.encoder)),
        ("hwdecode", cfg.hwdecode.to_string()),
        ("in_fps", cfg.in_fps.to_string()),
        ("fps", cfg.fps.to_string()),
        ("out_res", format!("{}x{}", cfg.out_w, cfg.out_h)),
        ("upscale", cfg.upscale_mode.as_str().to_string()),
        ("sharpness", format!("{:.3}", cfg.sharpness)),
        ("crf", cfg.crf.to_string()),
        ("qp", cfg.qp.to_string()),
        ("preset", cfg.preset.clone()),
        ("chunk", cfg.chunk.to_string()),
        ("start", format!("{:.6}", cfg.start)),
        (
            "limit",
            cfg.limit
                .map(|l| format!("{l:.6}"))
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
    let params_path = cfg.work.join("params.txt");
    let entries = build_params_entries(cfg)?;

    if params_path.exists() {
        let existing_str = std::fs::read_to_string(&params_path)
            .map_err(|e| format!("cannot read {}: {e}", params_path.display()))?;
        let mut existing: BTreeMap<String, String> = BTreeMap::new();
        for (line_no, line) in existing_str.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let (k, v) = line.split_once('=').ok_or_else(|| {
                format!(
                    "malformed line {} in {}; delete work dir '{}' before running",
                    line_no + 1,
                    params_path.display(),
                    cfg.work.display()
                )
            })?;
            existing.insert(k.to_string(), v.to_string());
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
    let mut cmd = cmd_new("ffmpeg");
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

fn run_ffmpeg_backend(cfg: &Cfg, start: f64, len: f64, part: &Path) -> Result<(), String> {
    let inp = cfg.input.as_ref().ok_or("missing input")?;
    let fps = cfg.fps;
    let interp = match cfg.backend {
        Backend::FfmpegMci => {
            format!("minterpolate=fps={fps}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1")
        }
        Backend::FfmpegFast => {
            format!("minterpolate=fps={fps}:mi_mode=mci:mc_mode=obmc:me_mode=bilat:me=epzs:vsbmc=0:search_param=16")
        }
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

    let mut cmd = cmd_new("ffmpeg");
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

enum InterpEngine {
    Cpu {
        mf: Option<interp::MotionField>,
        tsr_hist: upscale::CpuTsrHistory,
        mode: UpscaleMode,
        sharpness: f32,
    },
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

    let mut enc_cmd = cmd_new("ffmpeg");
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
        enc_cmd.args(["-use_wallclock_as_timestamps", "1"]);
        if ffmpeg_supports_input_thread_queue_size() {
            enc_cmd.args(["-thread_queue_size", "512"]);
        }
        enc_cmd.args(["-f", a_fmt, "-i", a_dev]);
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
        enc_cmd.args([
            "-map",
            "0:v",
            "-map",
            "1:a",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
        ]);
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

#[allow(clippy::too_many_arguments)]
fn emit_original_frame(
    prev: &interp::Frame,
    next: Option<&interp::Frame>,
    use_next_slot: bool,
    dt_hist: f32,
    engine: &mut InterpEngine,
    out_pool_rx: &Receiver<Box<interp::Frame>>,
    cfg: &Cfg,
) -> Box<interp::Frame> {
    let (sw, sh, ow, oh) = (cfg.src_w, cfg.src_h, cfg.out_w, cfg.out_h);
    let mut out = out_pool_rx
        .recv()
        .unwrap_or_else(|_| Box::new(interp::Frame::new_zeroed(ow, oh)));
    let src_frame = if use_next_slot {
        next.unwrap_or(prev)
    } else {
        prev
    };
    out.pts_us = src_frame.pts_us;

    if cfg.upscale_mode == UpscaleMode::None && ow == sw && oh == sh {
        out.data.copy_from_slice(&src_frame.data);
        return out;
    }

    match engine {
        InterpEngine::Gpu { sess, .. } => {
            sess.synthesize_original_into(use_next_slot, dt_hist, &mut out);
        }
        InterpEngine::Cpu {
            mf,
            tsr_hist,
            mode,
            sharpness,
        } => {
            let nx_ref = next.unwrap_or(prev);
            let t_pass = if use_next_slot { 1.0 } else { 0.0 };
            interp::synthesize_frame_into(
                prev,
                nx_ref,
                mf.as_ref(),
                t_pass,
                dt_hist,
                true,
                *mode,
                *sharpness,
                Some(tsr_hist),
                &mut out,
            );
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn emit_interp_frame(
    prev: &interp::Frame,
    next: &interp::Frame,
    t: f32,
    dt_hist: f32,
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
        InterpEngine::Cpu {
            mf,
            tsr_hist,
            mode,
            sharpness,
        } => {
            let mf_ref = mf.get_or_insert_with(|| interp::estimate(prev, next));
            interp::synthesize_frame_into(
                prev,
                next,
                Some(mf_ref),
                t,
                dt_hist,
                false,
                *mode,
                *sharpness,
                Some(tsr_hist),
                &mut out,
            );
        }
        InterpEngine::Gpu { sess, ready } => {
            if !*ready {
                sess.estimate();
                *ready = true;
            }
            sess.interpolate_at_into(t, dt_hist, &mut out);
        }
    }
    out
}

pub fn format_gpu_timings(prefix: &str, st: &gpu::GpuPassTimings) -> Option<String> {
    if st.samples == 0 {
        return None;
    }
    let na = st.warp_a_samples.max(1) as f64;
    let nb = st.warp_b_samples.max(1) as f64;
    let n = st.samples as f64;
    let np = st.prep_samples.max(1) as f64;
    Some(format!(
        "{prefix} GPU pass avg (ms): prep={:.2}, flow_fwd={:.2}, flow_bwd+mid={:.2}, warp_a={:.2}, warp_b={:.2}, rcas={:.2} | max_pass={:.2} ms",
        st.prep_ms / np,
        st.flow_fwd_ms / na,
        st.flow_bwd_ms / na,
        st.warp_a_ms / na,
        st.warp_b_ms / nb,
        st.rcas_ms / n,
        st.max_single_pass_ms
    ))
}

fn run_frame_backend(
    cfg: &Cfg,
    gpu_ctx: &Option<Arc<gpu::GpuCtx>>,
    start: f64,
    len: f64,
    part: &Path,
    cancel: &Arc<AtomicBool>,
) -> Result<Option<gpu::GpuPassTimings>, String> {
    let inp = cfg.input.as_ref().ok_or("missing input")?;
    let (sw, sh) = (cfg.src_w, cfg.src_h);
    let (ow, oh) = (cfg.out_w, cfg.out_h);
    let n_total_out = (len * cfg.fps as f64).round() as usize;
    let n_src_frames = (n_total_out.saturating_sub(1) * cfg.in_fps) / cfg.fps + 2;

    let mut dec_cmd = cmd_new("ffmpeg");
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
        Backend::Native => InterpEngine::Cpu {
            mf: None,
            tsr_hist: upscale::CpuTsrHistory::new(ow, oh),
            mode: cfg.upscale_mode,
            sharpness: cfg.sharpness,
        },
        Backend::Vulkan => {
            let ctx = gpu_ctx
                .as_ref()
                .ok_or_else(|| "internal error: missing Vulkan GPU context".to_string())?;
            InterpEngine::Gpu {
                sess: Box::new(gpu::GpuSession::new(
                    ctx.clone(),
                    sw,
                    sh,
                    ow,
                    oh,
                    cfg.upscale_mode,
                    cfg.sharpness,
                )),
                ready: false,
            }
        }
        _ => unreachable!(),
    };

    let ((in_pool_tx, in_pool_rx), (out_pool_tx, out_pool_rx)) = init_pools(sw, sh, ow, oh);
    let (dec_tx, dec_rx) = bounded::<Result<Option<Box<interp::Frame>>, String>>(RING_CAP);
    let (enc_tx, enc_rx) = bounded::<Box<interp::Frame>>(RING_CAP);

    let mut result = std::thread::scope(|scope| {
        let t_epoch = Instant::now();
        let cancel_dec = cancel.clone();
        let dec_handle = scope.spawn(move || {
            while !cancel_dec.load(Ordering::Relaxed) {
                let Ok(mut buf) = in_pool_rx.recv() else {
                    break;
                };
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
            }
        });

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
                let mut last_t = 0.0f32;

                for k in 0..n_total_out {
                    if cancel.load(Ordering::Relaxed) {
                        loop_res = Err("cancelled by user".to_string());
                        break;
                    }
                    let target_src = (k * cfg.in_fps) / cfg.fps;
                    let num = (k * cfg.in_fps) % cfg.fps;
                    let mut emitted_orig_before_advance = false;

                    if cur_src_idx + 1 == target_src && num == 0 {
                        if let Some(nx) = next.as_ref() {
                            let is_st = pair_static.unwrap_or_else(|| {
                                let s = interp::frame_is_static(&prev, nx);
                                pair_static = Some(s);
                                s
                            });
                            if !is_st {
                                if let InterpEngine::Gpu { sess, ready } = &mut engine {
                                    if !*ready && cfg.upscale_mode == UpscaleMode::Tsr {
                                        sess.estimate();
                                        *ready = true;
                                    }
                                } else if let InterpEngine::Cpu { mf, .. } = &mut engine {
                                    if mf.is_none() && cfg.upscale_mode == UpscaleMode::Tsr {
                                        *mf = Some(interp::estimate(&prev, nx));
                                    }
                                }
                            }
                            let dt_hist = if is_st { 0.0 } else { (1.0 - last_t).max(0.0) };
                            let out_frame = emit_original_frame(
                                &prev,
                                Some(nx),
                                true,
                                dt_hist,
                                &mut engine,
                                &out_pool_rx,
                                cfg,
                            );
                            if enc_tx.send(out_frame).is_err() {
                                loop_res = Err("encoder thread terminated early".to_string());
                                break;
                            }
                            emitted_orig_before_advance = true;
                        }
                    }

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
                            InterpEngine::Cpu { mf, .. } => *mf = None,
                            InterpEngine::Gpu { ready, .. } => *ready = false,
                        }
                        pair_static = None;
                        last_t = 0.0;
                        cur_src_idx += 1;
                    }
                    if loop_res.is_err() {
                        break;
                    }
                    if emitted_orig_before_advance {
                        continue;
                    }

                    let out_frame = if num == 0 {
                        last_t = 0.0;
                        emit_original_frame(
                            &prev,
                            next.as_deref(),
                            false,
                            0.0,
                            &mut engine,
                            &out_pool_rx,
                            cfg,
                        )
                    } else {
                        match &next {
                            Some(nx) => {
                                let is_st = *pair_static
                                    .get_or_insert_with(|| interp::frame_is_static(&prev, nx));
                                if is_st {
                                    if let InterpEngine::Gpu { sess, .. } = &mut engine {
                                        sess.notify_static_cut_reset();
                                    }
                                    let t = num as f32 / cfg.fps as f32;
                                    last_t = t;
                                    emit_original_frame(
                                        &prev,
                                        Some(nx),
                                        false,
                                        0.0,
                                        &mut engine,
                                        &out_pool_rx,
                                        cfg,
                                    )
                                } else {
                                    let t = num as f32 / cfg.fps as f32;
                                    let dt_hist = (t - last_t).max(0.0);
                                    last_t = t;
                                    emit_interp_frame(
                                        &prev,
                                        nx,
                                        t,
                                        dt_hist,
                                        &mut engine,
                                        &out_pool_rx,
                                        ow,
                                        oh,
                                    )
                                }
                            }
                            None => emit_original_frame(
                                &prev,
                                None,
                                false,
                                0.0,
                                &mut engine,
                                &out_pool_rx,
                                cfg,
                            ),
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
    let pass_stats = match &engine {
        InterpEngine::Gpu { sess, .. } if sess.stats.samples > 0 => Some(sess.stats),
        _ => None,
    };
    result.map(|()| pass_stats)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LiveFormat {
    pub input_format: String,
    pub width: usize,
    pub height: usize,
}

pub fn list_live_formats(dev: &str) -> Result<Vec<LiveFormat>, String> {
    if dev.trim().is_empty() {
        return Err("empty capture device".to_string());
    }
    if cfg!(target_os = "linux") {
        let out = cmd_new("ffmpeg")
            .args([
                "-hide_banner",
                "-f",
                "v4l2",
                "-list_formats",
                "all",
                "-i",
                dev,
            ])
            .output()
            .map_err(|e| format!("ffmpeg list_formats failed: {e}"))?;
        let text = format!(
            "{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let mut formats = Vec::new();
        for line in text.lines() {
            if !line.contains("[video4linux2")
                || !(line.contains("Compressed:") || line.contains("Raw"))
            {
                continue;
            }
            let parts: Vec<&str> = line.split(':').collect();
            if parts.len() < 4 {
                continue;
            }
            let fmt_name = parts[1].trim().to_ascii_lowercase();
            let res_str = parts[3..].join(":");
            for tok in res_str.split_whitespace() {
                if let Some((w, h)) = parse_res(tok) {
                    let item = LiveFormat {
                        input_format: fmt_name.clone(),
                        width: w,
                        height: h,
                    };
                    if !formats.contains(&item) {
                        formats.push(item);
                    }
                }
            }
        }
        formats.sort_by(|a, b| {
            (b.width * b.height)
                .cmp(&(a.width * a.height))
                .then_with(|| fmt_priority(&a.input_format).cmp(&fmt_priority(&b.input_format)))
        });
        if formats.is_empty() {
            return Err(format!("no supported video formats found for {dev}"));
        }
        return Ok(formats);
    }

    // macOS / Windows fallback probe at common sizes
    Ok(vec![
        LiveFormat {
            input_format: "auto".into(),
            width: 1920,
            height: 1080,
        },
        LiveFormat {
            input_format: "auto".into(),
            width: 1280,
            height: 720,
        },
    ])
}

fn fmt_priority(fmt: &str) -> u8 {
    match fmt {
        "nv12" => 0,
        "mjpeg" => 1,
        "yuyv422" | "yuy2" => 2,
        _ => 3,
    }
}

fn probe_v4l2_actual(
    dev: &str,
    input_fmt: Option<&str>,
    w: usize,
    h: usize,
    fps: usize,
) -> Option<(usize, usize, String, usize)> {
    let mut cmd = cmd_new("ffprobe");
    cmd.args(["-v", "error", "-f", "v4l2"]);
    if let Some(f) = input_fmt {
        cmd.args(["-input_format", f]);
    }
    let out = cmd
        .args([
            "-video_size",
            &format!("{w}x{h}"),
            "-framerate",
            &fps.to_string(),
            "-i",
            dev,
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,pix_fmt,r_frame_rate",
            "-of",
            "default=nw=1",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    let get_str = |k: &str| -> Option<String> {
        s.lines()
            .find_map(|l| l.strip_prefix(&format!("{k}=")))
            .map(|v| v.trim().to_string())
            .filter(|v| !v.is_empty() && v != "unknown")
    };
    let aw = get_str("width")?.parse::<usize>().ok()?;
    let ah = get_str("height")?.parse::<usize>().ok()?;
    let pix = get_str("pix_fmt").unwrap_or_default();
    let afps = get_str("r_frame_rate")
        .and_then(|r| {
            if let Some((n, d)) = r.split_once('/') {
                let nf = n.parse::<f64>().ok()?;
                let df = d.parse::<f64>().ok()?;
                if df > 0.0 {
                    Some((nf / df).round() as usize)
                } else {
                    None
                }
            } else {
                r.parse::<f64>().ok().map(|v| v.round() as usize)
            }
        })
        .unwrap_or(fps);
    if aw >= 16 && ah >= 16 {
        Some((aw, ah, pix, afps.max(1)))
    } else {
        None
    }
}

fn negotiate_v4l2_capture(
    dev: &str,
    req_w: usize,
    req_h: usize,
    req_fps: usize,
) -> (Option<String>, usize, usize, usize, bool) {
    let formats = list_live_formats(dev).unwrap_or_default();
    let (cand_fmt, cand_w, cand_h) = if !formats.is_empty() {
        // Exact resolution match first, else largest <= requested, else largest available
        let exact = formats
            .iter()
            .filter(|f| f.width == req_w && f.height == req_h)
            .min_by_key(|f| fmt_priority(&f.input_format));
        let best_fit = exact.or_else(|| {
            formats
                .iter()
                .filter(|f| f.width <= req_w && f.height <= req_h)
                .min_by(|a, b| {
                    (b.width * b.height)
                        .cmp(&(a.width * a.height))
                        .then_with(|| {
                            fmt_priority(&a.input_format).cmp(&fmt_priority(&b.input_format))
                        })
                })
        });
        let chosen = best_fit.unwrap_or(&formats[0]);
        (
            Some(chosen.input_format.clone()),
            chosen.width,
            chosen.height,
        )
    } else {
        (Some("mjpeg".to_string()), req_w, req_h)
    };

    if let Some((aw, ah, pix, afps)) =
        probe_v4l2_actual(dev, cand_fmt.as_deref(), cand_w, cand_h, req_fps)
    {
        let is_nv12 = cand_fmt.as_deref() == Some("nv12") && pix == "nv12";
        return (cand_fmt, aw, ah, afps, is_nv12);
    }

    // Fallback to mjpeg probe cleanly if selected format probe failed
    if cand_fmt.as_deref() != Some("mjpeg") {
        if let Some((aw, ah, _pix, afps)) =
            probe_v4l2_actual(dev, Some("mjpeg"), cand_w, cand_h, req_fps)
        {
            return (Some("mjpeg".to_string()), aw, ah, afps, false);
        }
    }

    (cand_fmt, cand_w, cand_h, req_fps, false)
}

fn build_v4l2_vf_filter(
    in_fmt: Option<&str>,
    actual_w: usize,
    actual_h: usize,
    sw: usize,
    sh: usize,
    is_native_nv12: bool,
) -> Option<String> {
    let resize = actual_w != sw || actual_h != sh;
    if is_native_nv12 && !resize {
        None
    } else if in_fmt == Some("mjpeg") {
        if resize {
            Some(format!(
                "scale={sw}:{sh}:in_range=pc:out_range=tv,format=nv12"
            ))
        } else {
            Some("scale=in_range=pc:out_range=tv,format=nv12".to_string())
        }
    } else if resize {
        Some(format!("scale={sw}:{sh},format=nv12"))
    } else {
        Some("format=nv12".to_string())
    }
}

fn build_macos_avfoundation_vf_filter(in_fps: usize, sw: usize, sh: usize) -> String {
    format!("fps={in_fps},scale={sw}:{sh},format=nv12")
}

fn parse_alsa_card_dev(dev: &str) -> Option<(String, Option<String>)> {
    let rest = dev
        .strip_prefix("plughw:")
        .or_else(|| dev.strip_prefix("hw:"))?;
    let mut parts = rest.split(',');
    let card = parts.next()?;
    let device = parts.next();
    let is_index = |v: &str| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit());
    (is_index(card) && device.is_none_or(is_index))
        .then(|| (card.to_string(), device.map(str::to_string)))
}

fn find_pulse_source_for_alsa(
    pactl_output: &str,
    card: &str,
    device: Option<&str>,
) -> Option<String> {
    let mut name: Option<&str> = None;
    let mut alsa_card: Option<&str> = None;
    let mut alsa_device: Option<&str> = None;
    // The trailing sentinel flushes the last block.
    for line in pactl_output.lines().chain(std::iter::once("Source #")) {
        let line = line.trim();
        if line.starts_with("Source #") {
            if alsa_card == Some(card) && device.is_none_or(|d| alsa_device == Some(d)) {
                if let Some(n) = name.filter(|n| !n.ends_with(".monitor")) {
                    return Some(n.to_string());
                }
            }
            name = None;
            alsa_card = None;
            alsa_device = None;
        } else if let Some(v) = line.strip_prefix("Name:") {
            name = Some(v.trim());
        } else if let Some(v) = line.strip_prefix("alsa.card =") {
            alsa_card = Some(v.trim().trim_matches('"').trim());
        } else if let Some(v) = line.strip_prefix("alsa.device =") {
            alsa_device = Some(v.trim().trim_matches('"').trim());
        }
    }
    None
}

fn detect_audio_backend(cfg: &Cfg) -> Option<(&'static str, String)> {
    let dev = cfg.audio_dev.as_ref()?;
    if cfg.audio_backend.is_none() && cfg!(target_os = "linux") {
        if let Some((card, device)) = parse_alsa_card_dev(dev) {
            if let Ok(out) = cmd_new("pactl")
                .env("LC_ALL", "C")
                .args(["list", "sources"])
                .output()
            {
                if out.status.success() {
                    let listing = String::from_utf8_lossy(&out.stdout);
                    if let Some(src) =
                        find_pulse_source_for_alsa(&listing, &card, device.as_deref())
                    {
                        return Some(("pulse", src));
                    }
                }
            }
        }
    }
    let backend = match cfg.audio_backend.as_deref() {
        Some("pulse") => "pulse",
        Some("alsa") => "alsa",
        Some("avfoundation") => "avfoundation",
        Some("dshow") => "dshow",
        _ => {
            if cfg!(target_os = "macos") {
                "avfoundation"
            } else if cfg!(target_os = "windows") {
                "dshow"
            } else if dev.starts_with("hw:") || dev.starts_with("plughw:") {
                "alsa"
            } else {
                "pulse"
            }
        }
    };
    Some((backend, dev.clone()))
}

fn wait_live_encoder(
    enc: &mut std::process::Child,
    has_audio: bool,
) -> Result<(std::process::ExitStatus, bool), String> {
    if !has_audio {
        return enc.wait().map(|st| (st, false)).map_err(|e| e.to_string());
    }
    let poll = |enc: &mut std::process::Child, tries: u32| {
        for _ in 0..tries {
            if let Some(st) = enc.try_wait().map_err(|e| e.to_string())? {
                return Ok::<_, String>(Some(st));
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        Ok(None)
    };
    if let Some(st) = poll(enc, 50)? {
        return Ok((st, false));
    }
    #[cfg(unix)]
    {
        let _ = cmd_new("kill")
            .args(["-INT", &enc.id().to_string()])
            .status();
        if let Some(st) = poll(enc, 30)? {
            return Ok((st, true));
        }
    }
    let _ = enc.kill();
    enc.wait().map(|st| (st, false)).map_err(|e| e.to_string())
}

fn run_live_capture(
    cfg: &mut Cfg,
    gpu_ctx: &Option<Arc<gpu::GpuCtx>>,
    cancel: &Arc<AtomicBool>,
    events: &Option<Sender<ProgressEvent>>,
) -> Result<PathBuf, String> {
    let dev = cfg.live_dev.clone().ok_or("missing --live device")?;
    let req_w = cfg.capture_w;
    let req_h = cfg.capture_h;

    let mut cap_cmd = cmd_new("ffmpeg");
    cap_cmd.args(["-v", "error", "-nostdin"]);
    if ffmpeg_supports_input_thread_queue_size() {
        cap_cmd.args(["-thread_queue_size", "64"]);
    }
    let fmt_desc: String;
    let (sw, sh): (usize, usize);

    if cfg!(target_os = "macos") {
        sw = req_w;
        sh = req_h;
        fmt_desc = "avfoundation->nv12".to_string();
        cap_cmd.args([
            "-f",
            "avfoundation",
            "-pixel_format",
            "nv12",
            "-framerate",
            &cfg.in_fps.to_string(),
            "-video_size",
            &format!("{sw}x{sh}"),
            "-i",
            &dev,
            "-vf",
            &build_macos_avfoundation_vf_filter(cfg.in_fps, sw, sh),
        ]);
    } else if cfg!(target_os = "windows") {
        sw = req_w;
        sh = req_h;
        fmt_desc = "dshow->nv12".to_string();
        let dshow_in = if dev.starts_with("video=") {
            dev.clone()
        } else {
            format!("video={dev}")
        };
        cap_cmd.args([
            "-f",
            "dshow",
            "-video_size",
            &format!("{sw}x{sh}"),
            "-framerate",
            &cfg.in_fps.to_string(),
            "-i",
            &dshow_in,
            "-vf",
            &format!("scale={sw}:{sh},format=nv12"),
        ]);
    } else {
        let (in_fmt, actual_w, actual_h, actual_fps, is_native_nv12) =
            negotiate_v4l2_capture(&dev, req_w, req_h, cfg.in_fps);
        sw = actual_w & !1;
        sh = actual_h & !1;
        if actual_fps > 0 && actual_fps != cfg.in_fps {
            emit_log(
                events,
                format!(
                    "[live] camera framerate negotiated to {actual_fps} fps (configured {} fps)",
                    cfg.in_fps
                ),
            );
            cfg.in_fps = actual_fps;
            if cfg.fps < cfg.in_fps {
                cfg.fps = cfg.in_fps;
            }
        }
        if sw != req_w || sh != req_h {
            emit_log(
                events,
                format!("[live] camera negotiated {sw}x{sh} (requested {req_w}x{req_h})"),
            );
        }
        cap_cmd.args(["-f", "v4l2"]);
        if let Some(ref f) = in_fmt {
            cap_cmd.args(["-input_format", f]);
        }
        cap_cmd.args([
            "-video_size",
            &format!("{actual_w}x{actual_h}"),
            "-framerate",
            &cfg.in_fps.to_string(),
            "-i",
            &dev,
        ]);
        if let Some(vf) = build_v4l2_vf_filter(
            in_fmt.as_deref(),
            actual_w,
            actual_h,
            sw,
            sh,
            is_native_nv12,
        ) {
            let src_tag = in_fmt.as_deref().unwrap_or("v4l2");
            fmt_desc = format!("{src_tag}->nv12");
            cap_cmd.args(["-vf", &vf]);
        } else {
            fmt_desc = "nv12".to_string();
        }
    }
    cap_cmd.args(["-an", "-f", "rawvideo", "-pix_fmt", "nv12", "-"]);

    cfg.capture_w = sw;
    cfg.capture_h = sh;
    cfg.src_w = sw;
    cfg.src_h = sh;
    resolve_output_dims_and_mode(cfg, sw, sh);
    let (ow, oh) = (cfg.out_w, cfg.out_h);
    if !sw.is_multiple_of(2)
        || !sh.is_multiple_of(2)
        || !ow.is_multiple_of(2)
        || !oh.is_multiple_of(2)
    {
        return Err(format!(
            "odd frame sizes unsupported (in {sw}x{sh}, out {ow}x{oh})"
        ));
    }

    let mut engine = match cfg.backend {
        Backend::Native => InterpEngine::Cpu {
            mf: None,
            tsr_hist: upscale::CpuTsrHistory::new(ow, oh),
            mode: cfg.upscale_mode,
            sharpness: cfg.sharpness,
        },
        Backend::Vulkan => {
            let ctx = gpu_ctx
                .as_ref()
                .ok_or_else(|| "internal error: missing GPU context".to_string())?;
            InterpEngine::Gpu {
                sess: Box::new(gpu::GpuSession::new(
                    ctx.clone(),
                    sw,
                    sh,
                    ow,
                    oh,
                    cfg.upscale_mode,
                    cfg.sharpness,
                )),
                ready: false,
            }
        }
        _ => return Err("live mode requires GPU or native backend".to_string()),
    };

    let mut cap = cap_cmd
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| format!("capture spawn failed: {e}"))?;

    let audio_live = detect_audio_backend(cfg);
    let audio_pair = audio_live.as_ref().map(|(b, d)| (*b, d.as_str()));
    let mut enc = spawn_nv12_encoder(cfg, &cfg.output, true, audio_pair).inspect_err(|_| {
        let _ = cap.kill();
        let _ = cap.wait();
    })?;

    emit_log(
        events,
        format!(
            "[live] {} ({} {}x{}@{} -> {}x{}@{}, upscale={}, sharp={:.2}) -> {}",
            dev,
            fmt_desc,
            sw,
            sh,
            cfg.in_fps,
            ow,
            oh,
            cfg.fps,
            cfg.upscale_mode.as_str(),
            cfg.sharpness,
            cfg.output.display()
        ),
    );

    let mut rd = BufReader::with_capacity(1 << 22, cap.stdout.take().unwrap());
    let wr = BufWriter::with_capacity(1 << 22, enc.stdin.take().unwrap());

    if cfg.read_stdin_quit {
        let stop_stdin = cancel.clone();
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
    }

    let ((in_pool_tx, in_pool_rx), (out_pool_tx, out_pool_rx)) = init_pools(sw, sh, ow, oh);
    let (dec_tx, dec_rx) = bounded::<Box<interp::Frame>>(RING_CAP);
    let (enc_tx, enc_rx) = bounded::<Box<interp::Frame>>(RING_CAP);
    let dropped_frames = Arc::new(AtomicUsize::new(0));
    let ratio = (cfg.fps / cfg.in_fps).max(1);

    let mut result = std::thread::scope(|scope| {
        let dec_rx_drop = dec_rx.clone();
        let in_pool_tx_drop = in_pool_tx.clone();
        let dropped_cnt = dropped_frames.clone();
        let stop_cap = cancel.clone();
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

        let mut main_res = Ok(());
        if let Ok(mut prev) = dec_rx.recv() {
            if let InterpEngine::Gpu { sess, .. } = &mut engine {
                sess.upload_prev(&prev);
            }
            let f0 = emit_original_frame(&prev, None, false, 0.0, &mut engine, &out_pool_rx, cfg);
            if enc_tx.send(f0).is_err() {
                main_res = Err("live encoder stopped".to_string());
            }

            let mut pairs_done = 0usize;
            let t_stat = Instant::now();
            while main_res.is_ok() && !cancel.load(Ordering::Relaxed) {
                let curr = match dec_rx.recv() {
                    Ok(c) => c,
                    Err(_) => break,
                };
                if let InterpEngine::Gpu { sess, ready } = &mut engine {
                    sess.upload_next(&curr);
                    *ready = false;
                } else if let InterpEngine::Cpu { mf, .. } = &mut engine {
                    *mf = None;
                }

                let is_st = interp::frame_is_static(&prev, &curr);
                let dt_step = 1.0 / ratio as f32;
                for sub in 1..ratio {
                    let out_frame = if is_st {
                        if let InterpEngine::Gpu { sess, .. } = &mut engine {
                            sess.notify_static_cut_reset();
                        }
                        emit_original_frame(
                            &prev,
                            Some(&curr),
                            false,
                            0.0,
                            &mut engine,
                            &out_pool_rx,
                            cfg,
                        )
                    } else {
                        let t = sub as f32 * dt_step;
                        emit_interp_frame(
                            &prev,
                            &curr,
                            t,
                            dt_step,
                            &mut engine,
                            &out_pool_rx,
                            ow,
                            oh,
                        )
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

                let f_curr = emit_original_frame(
                    &prev,
                    Some(&curr),
                    true,
                    if is_st { 0.0 } else { dt_step },
                    &mut engine,
                    &out_pool_rx,
                    cfg,
                );
                if enc_tx.send(f_curr).is_err() {
                    main_res = Err("live encoder stopped".to_string());
                    let _ = in_pool_tx.try_send(curr);
                    break;
                }

                if let InterpEngine::Gpu { sess, .. } = &mut engine {
                    sess.advance();
                }
                let old_prev = std::mem::replace(&mut prev, curr);
                let _ = in_pool_tx.try_send(old_prev);

                pairs_done += 1;
                if pairs_done.is_multiple_of(60) {
                    let secs = t_stat.elapsed().as_secs_f64();
                    let ms_per_pair = (secs * 1000.0) / pairs_done as f64;
                    let out_fps = (pairs_done * ratio) as f64 / secs.max(0.001);
                    let drops = dropped_frames.load(Ordering::Relaxed);
                    let gpu_st = match &engine {
                        InterpEngine::Gpu { sess, .. } => Some(sess.stats),
                        _ => None,
                    };
                    if let Some(tx) = events {
                        let _ = tx.send(ProgressEvent::LiveStats {
                            pairs: pairs_done,
                            dropped: drops,
                            ms_per_pair,
                            out_fps,
                            elapsed_secs: secs,
                            gpu: gpu_st,
                        });
                    } else if pairs_done.is_multiple_of(150) {
                        eprintln!(
                            "[live {:.1}s] {} pairs | {:.1} ms/pair ({:.1} out fps) | dropped {}",
                            secs, pairs_done, ms_per_pair, out_fps, drops
                        );
                        if let Some(st) = &gpu_st {
                            if let Some(line) = format_gpu_timings("[live]", st) {
                                eprintln!("{line}");
                            }
                        }
                    }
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

    if let InterpEngine::Gpu { sess, .. } = &engine {
        if let Some(line) = format_gpu_timings("[live final]", &sess.stats) {
            emit_log(events, line);
        }
    }

    let _ = cap.kill();
    let _ = cap.wait();
    let (st, sent_sigint) = wait_live_encoder(&mut enc, audio_live.is_some())?;
    if result.is_ok() && !st.success() {
        if sent_sigint && cfg.output.metadata().is_ok_and(|m| m.len() > 0) {
            emit_log(
                events,
                format!("[live] encoder finalized via SIGINT ({st})"),
            );
        } else {
            result = Err(format!("live encoder failed with {st}"));
        }
    }
    if let Some(tx) = events {
        if result.is_ok() {
            let _ = tx.send(ProgressEvent::Finished(cfg.output.clone()));
        }
    }
    result.map(|()| cfg.output.clone())
}

pub fn run_pipeline(
    mut cfg: Cfg,
    cancel: Arc<AtomicBool>,
    events: Option<Sender<ProgressEvent>>,
) -> Result<PathBuf, String> {
    if cfg.in_fps == 0 || cfg.fps < cfg.in_fps {
        return Err(format!(
            "target fps ({}) must be >= input fps ({}) and > 0",
            cfg.fps, cfg.in_fps
        ));
    }
    if cfg.workers == 0 {
        cfg.workers = resolve_worker_count(cfg.backend, 0);
    }

    let gpu_ctx = if cfg.backend == Backend::Vulkan {
        let ctx = gpu::GpuCtx::init().map_err(|e| format!("GPU init failed: {e}"))?;
        let api_name = ctx.backend_api.clone();
        let summary = GpuSummary {
            adapter_name: ctx.adapter_name.clone(),
            api_name: ctx.backend_api.clone(),
            device_type: ctx.device_type.clone(),
            device_tier: classify_device_tier(&ctx.device_type, &ctx.adapter_name),
            max_texture_dim_2d: ctx.max_texture_dim_2d,
            max_wg_storage_bytes: ctx.max_wg_storage_bytes,
            uses_f16: ctx.uses_f16,
            has_timestamps: ctx.has_timestamps,
        };
        if cfg.auto_tune {
            let rec = recommend_hardware_preset(Some(&summary), cfg.encoder);
            if cfg.upscale.is_none() {
                cfg.upscale = Some(rec.upscale);
            }
            cfg.hwdecode = rec.hwdecode;
            cfg.workers = rec.workers;
            emit_log(
                &events,
                format!(
                    "[auto-tune] {}: upscale={}, hwdecode={}, workers={} ({})",
                    rec.tier.as_str(),
                    rec.upscale.as_str(),
                    rec.hwdecode,
                    rec.workers,
                    rec.reason
                ),
            );
        }
        if let Some(tx) = &events {
            let _ = tx.send(ProgressEvent::GpuReady(summary.clone()));
        }
        emit_log(
            &events,
            format!(
                "[{}] {} GPU: {} (f16={}, timestamps={})",
                format_duration(0.0),
                api_name,
                ctx.adapter_name,
                ctx.uses_f16,
                ctx.has_timestamps
            ),
        );
        Some(ctx)
    } else {
        None
    };

    if cfg.live_dev.is_some() {
        return run_live_capture(&mut cfg, &gpu_ctx, &cancel, &events);
    }

    let inp = cfg
        .input
        .clone()
        .ok_or_else(|| "missing input video path".to_string())?;
    let info = probe_media(&inp)?;
    let (w, h, dur) = (info.width, info.height, info.duration_secs);
    cfg.src_w = w;
    cfg.src_h = h;
    resolve_output_dims_and_mode(&mut cfg, w, h);
    cfg.color = info.color;

    if w == 0 || h == 0 || !w.is_multiple_of(2) || !h.is_multiple_of(2) {
        return Err(format!(
            "odd or zero frame sizes are not supported ({w}x{h})"
        ));
    }
    if cfg.start < 0.0 || cfg.start >= dur {
        return Err(format!("--start ({}) must be in [0, {dur:.3})", cfg.start));
    }
    let total = cfg.limit.unwrap_or(dur - cfg.start).min(dur - cfg.start);
    if total <= 0.0 {
        return Err(format!("--limit must be positive (got {total})"));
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
    std::fs::create_dir_all(&cfg.work)
        .map_err(|e| format!("cannot create work dir {}: {e}", cfg.work.display()))?;
    if let Some(dc) = &cfg.drive_chunks {
        std::fs::create_dir_all(dc)
            .map_err(|e| format!("cannot create drive-chunks dir {}: {e}", dc.display()))?;
        let d_params = dc.join("params.txt");
        let w_params = cfg.work.join("params.txt");
        if d_params.exists() && !w_params.exists() {
            if let Err(e) = std::fs::copy(&d_params, &w_params) {
                emit_log(
                    &events,
                    format!("warning: could not copy {}: {e}", d_params.display()),
                );
            }
        }
    }
    check_or_write_params(&cfg)?;
    if let Some(dc) = &cfg.drive_chunks {
        let d_params = dc.join("params.txt");
        if !d_params.exists() {
            let _ = std::fs::copy(cfg.work.join("params.txt"), &d_params);
        }
    }

    let t0 = Instant::now();
    if let Some(tx) = &events {
        let _ = tx.send(ProgressEvent::Started {
            total_chunks: n_chunks,
            duration_secs: total,
            in_w: w,
            in_h: h,
            out_w: cfg.out_w,
            out_h: cfg.out_h,
            upscale: cfg.upscale_mode,
            fps: cfg.fps,
        });
    }
    emit_log(
        &events,
        format!(
            "[{}] input {}  {}x{} @ {}fps ({})  ->  {}x{} @ {}fps (upscale={}, sharpness={:.2})",
            format_duration(0.0),
            inp.display(),
            w,
            h,
            cfg.in_fps,
            format_duration(total),
            cfg.out_w,
            cfg.out_h,
            cfg.fps,
            cfg.upscale_mode.as_str(),
            cfg.sharpness
        ),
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
    emit_log(
        &events,
        format!(
            "[{}] backend {:?}, encode {}, decode {}, {} chunks of {} s, {} workers, {} cpu threads",
            format_duration(0.0),
            cfg.backend,
            enc_desc,
            dec_desc,
            n_chunks,
            cfg.chunk,
            cfg.workers,
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        ),
    );

    let gpu_ctx = Arc::new(gpu_ctx);
    let next = Arc::new(AtomicUsize::new(0));
    let done = Arc::new(AtomicUsize::new(0));
    let worked = Arc::new(AtomicUsize::new(0));
    let failed = Arc::new(AtomicBool::new(false));
    let first_err = Arc::new(Mutex::new(None::<String>));
    let log = Arc::new(Mutex::new(()));
    let cfg = Arc::new(cfg);

    let mut handles = vec![];
    for wid in 0..cfg.workers {
        let (cfg, gpu_ctx, next, done, worked, failed, cancel, first_err, log, events) = (
            cfg.clone(),
            gpu_ctx.clone(),
            next.clone(),
            done.clone(),
            worked.clone(),
            failed.clone(),
            cancel.clone(),
            first_err.clone(),
            log.clone(),
            events.clone(),
        );
        handles.push(std::thread::spawn(move || loop {
            if failed.load(Ordering::Relaxed) || cancel.load(Ordering::Relaxed) {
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
            let mut chunk_gpu_stats: Option<gpu::GpuPassTimings> = None;
            if !skipped {
                let r = match cfg.backend {
                    Backend::Native | Backend::Vulkan => {
                        match run_frame_backend(&cfg, &gpu_ctx, c_start, c_len, &part, &cancel) {
                            Ok(st) => {
                                chunk_gpu_stats = st;
                                Ok(())
                            }
                            Err(e) => Err(e),
                        }
                    }
                    _ => run_ffmpeg_backend(&cfg, c_start, c_len, &part),
                };
                if let Err(e) =
                    r.and_then(|_| std::fs::rename(&part, &fin).map_err(|e| e.to_string()))
                {
                    failed.store(true, Ordering::Relaxed);
                    {
                        let mut err_slot = first_err.lock().unwrap();
                        if err_slot.is_none() {
                            *err_slot = Some(format!("chunk {} (worker {}): {e}", i + 1, wid));
                        }
                    }
                    let _g = log.lock().unwrap();
                    emit_log(
                        &events,
                        format!(
                            "[{}] ERROR chunk {} (worker {}): {}",
                            format_duration(t0.elapsed().as_secs_f64()),
                            i + 1,
                            wid,
                            e
                        ),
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
                        emit_log(
                            &events,
                            format!(
                                "[{}] warning: drive checkpoint failed for {}: {e}",
                                format_duration(t0.elapsed().as_secs_f64()),
                                chunk_name
                            ),
                        );
                    }
                }
                worked.fetch_add(1, Ordering::SeqCst);
            }
            let d = done.fetch_add(1, Ordering::SeqCst) + 1;
            let el = t0.elapsed().as_secs_f64();
            let wk = worked.load(Ordering::SeqCst).max(1);
            let eta = el / wk as f64 * (n_chunks - d) as f64;
            let c_secs = t.elapsed().as_secs_f64();
            let ms_per_in_frame = (c_secs * 1000.0) / (c_len * cfg.in_fps as f64).max(1.0);
            let rt_x = if c_secs > 0.0 { c_len / c_secs } else { 0.0 };
            let pct = 100.0 * d as f64 / n_chunks as f64;

            if let Some(tx) = &events {
                let _ = tx.send(ProgressEvent::ChunkDone {
                    chunk_idx: i + 1,
                    total_chunks: n_chunks,
                    skipped,
                    elapsed_secs: el,
                    chunk_secs: c_secs,
                    ms_per_frame: ms_per_in_frame,
                    realtime_x: rt_x,
                    eta_secs: eta,
                    pct,
                    gpu: chunk_gpu_stats,
                });
            }

            let _g = log.lock().unwrap();
            if skipped {
                emit_log(
                    &events,
                    format!(
                        "[{}] chunk {:>4}/{} already done, skipped",
                        format_duration(el),
                        i + 1,
                        n_chunks
                    ),
                );
            } else {
                emit_log(
                    &events,
                    format!(
                        "[{}] chunk {:>4}/{} done in {:>5.2}s ({:.1} ms/frame, worker {}, {:.2}x realtime) | {:>5.1}% | ETA {}",
                        format_duration(el),
                        i + 1,
                        n_chunks,
                        c_secs,
                        ms_per_in_frame,
                        wid,
                        rt_x,
                        pct,
                        format_duration(eta)
                    ),
                );
                if let Some(st) = &chunk_gpu_stats {
                    if let Some(line) = format_gpu_timings(&format!("[chunk {:>4}]", i + 1), st) {
                        emit_log(&events, line);
                    }
                }
            }
        }));
    }
    for h in handles {
        let _ = h.join();
    }
    if cancel.load(Ordering::Relaxed) {
        return Err("cancelled by user (completed chunks kept in work directory)".to_string());
    }
    if failed.load(Ordering::Relaxed) {
        let msg = first_err
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_else(|| "chunk failed".to_string());
        return Err(format!(
            "stopped on error ({msg}). Re-run to resume (finished chunks are kept)."
        ));
    }

    emit_log(
        &events,
        format!(
            "[{}] joining {} chunks + audio -> {}",
            format_duration(t0.elapsed().as_secs_f64()),
            n_chunks,
            cfg.output.display()
        ),
    );
    let list = cfg.work.join("list.txt");
    let abs = std::fs::canonicalize(&cfg.work)
        .map_err(|e| format!("cannot resolve work dir {}: {e}", cfg.work.display()))?;
    let mut s = String::new();
    for i in 0..n_chunks {
        let p = abs.join(format!("chunk_{i:05}.mp4"));
        let esc = p.to_string_lossy().replace('\'', "'\\''");
        s.push_str(&format!("file '{esc}'\n"));
    }
    std::fs::write(&list, s).map_err(|e| format!("cannot write {}: {e}", list.display()))?;

    let mut cmd = cmd_new("ffmpeg");
    cmd.args([
        "-y", "-v", "error", "-nostdin", "-f", "concat", "-safe", "0", "-i",
    ])
    .arg(&list);
    if cfg.start > 0.0 || cfg.limit.is_some() {
        cmd.args(["-ss", &format!("{}", cfg.start), "-t", &format!("{total}")]);
    }
    if let Some(audio_path) = &cfg.audio {
        cmd.arg("-i").arg(audio_path).args([
            "-map",
            "0:v",
            "-map",
            "1:a?",
            "-c",
            "copy",
            "-shortest",
        ]);
    } else {
        cmd.args(["-c", "copy"]);
    }
    cmd.arg(&cfg.output);
    let st = cmd.status().map_err(|e| {
        format!(
            "ffmpeg join failed to start: {e}; chunks are kept in {}",
            cfg.work.display()
        )
    })?;
    if !st.success() {
        return Err(format!(
            "join failed ({st}); chunks are kept in {}",
            cfg.work.display()
        ));
    }
    if !cfg.keep {
        let _ = std::fs::remove_dir_all(&cfg.work);
    }
    emit_log(
        &events,
        format!(
            "[{}] DONE -> {}",
            format_duration(t0.elapsed().as_secs_f64()),
            cfg.output.display()
        ),
    );
    if let Some(tx) = &events {
        let _ = tx.send(ProgressEvent::Finished(cfg.output.clone()));
    }
    Ok(cfg.output.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ffmpeg_input_thread_queue_size_version_gate() {
        for (line, expected) in [
            ("ffmpeg version 8.0.1-3ubuntu2+esm5 ...", true),
            ("ffmpeg version 7.1 ...", true),
            ("ffmpeg version n6.1.1 ...", true),
            ("ffmpeg version 9.0 ...", false),
            ("ffmpeg version 9.1 Copyright ...", false),
            ("ffmpeg version 10.0 ...", false),
            ("ffmpeg version N-119000-gabcdef ...", false),
            ("ffmpeg", true),
        ] {
            assert_eq!(
                ffmpeg_supports_input_thread_queue_size_from_version(line),
                expected,
                "{line}"
            );
        }
    }

    #[test]
    fn classify_tiers_and_auto_tune_presets() {
        assert_eq!(classify_device_tier("IntegratedGpu", "Intel(R) UHD Graphics 620"), DeviceTier::IntegratedLaptop);
        assert_eq!(classify_device_tier("DiscreteGpu", "NVIDIA GeForce RTX 4070"), DeviceTier::DiscreteWorkstation);
        assert_eq!(classify_device_tier("IntegratedGpu", "Qualcomm Adreno 750"), DeviceTier::MobileTile);

        let igpu = GpuSummary {
            adapter_name: "Intel(R) UHD Graphics 620".into(),
            api_name: "Vulkan".into(),
            device_type: "IntegratedGpu".into(),
            device_tier: DeviceTier::IntegratedLaptop,
            max_texture_dim_2d: 16384,
            max_wg_storage_bytes: 65536,
            uses_f16: true,
            has_timestamps: true,
        };
        let rec = recommend_hardware_preset(Some(&igpu), Encoder::Vaapi);
        assert_eq!(rec.upscale, UpscaleMode::Sgsr);
        assert_eq!(rec.workers, 1);

        let cpu_rec = recommend_hardware_preset(None, Encoder::X264);
        assert_eq!(cpu_rec.tier, DeviceTier::CpuFallback);
        assert_eq!(cpu_rec.backend, Backend::Native);
    }

    #[test]
    fn cli_parses_probe_and_auto_tune() {
        assert!(matches!(parse_cli_args(&["--probe".into()]), Ok(CliParseOutcome::Probe)));
        let out = parse_cli_args(&["-i".into(), "clip.mp4".into(), "--auto-tune".into()]).unwrap();
        match out {
            CliParseOutcome::Config(cfg) => assert!(cfg.auto_tune),
            _ => panic!("expected config"),
        }
    }

    #[test]
    fn cli_live_qp_default_and_override() {
        let qp = |args: &[&str]| {
            let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
            match parse_cli_args(&args).unwrap() {
                CliParseOutcome::Config(cfg) => cfg.qp,
                _ => panic!("expected config"),
            }
        };
        assert_eq!(qp(&["--live", "/dev/video0"]), 23);
        assert_eq!(qp(&["--live", "/dev/video0", "--qp", "19"]), 19);
        assert_eq!(qp(&["-i", "clip.mp4"]), 20);
    }

    #[test]
    fn v4l2_vf_filter_normalizes_mjpeg_range() {
        let vf = |fmt, w, h, native| build_v4l2_vf_filter(Some(fmt), w, h, 640, 480, native);
        assert_eq!(
            vf("mjpeg", 640, 480, false).as_deref(),
            Some("scale=in_range=pc:out_range=tv,format=nv12")
        );
        assert_eq!(
            vf("mjpeg", 641, 481, false).as_deref(),
            Some("scale=640:480:in_range=pc:out_range=tv,format=nv12")
        );
        assert_eq!(
            vf("yuyv422", 640, 480, false).as_deref(),
            Some("format=nv12")
        );
        assert_eq!(
            vf("yuyv422", 641, 481, false).as_deref(),
            Some("scale=640:480,format=nv12")
        );
        assert_eq!(vf("nv12", 640, 480, true), None);
    }

    #[test]
    fn macos_avfoundation_vf_filter_paces_fps() {
        assert_eq!(
            build_macos_avfoundation_vf_filter(30, 1920, 1080),
            "fps=30,scale=1920:1080,format=nv12"
        );
    }

    #[test]
    fn gpu_timings_prep_uses_prep_samples_when_static() {
        let st = gpu::GpuPassTimings {
            prep_ms: 30.0,
            prep_samples: 100,
            warp_a_samples: 0,
            warp_b_ms: 100.0,
            warp_b_samples: 100,
            samples: 100,
            max_single_pass_ms: 1.5,
            ..Default::default()
        };
        let line = format_gpu_timings("[live]", &st).unwrap();
        assert!(line.contains("prep=0.30"), "{line}");
    }

    #[test]
    fn alsa_card_maps_to_non_monitor_pulse_source() {
        let parse = |dev| parse_alsa_card_dev(dev);
        let pair = |c: &str, d: Option<&str>| Some((c.to_string(), d.map(str::to_string)));
        assert_eq!(parse("plughw:1,0"), pair("1", Some("0")));
        assert_eq!(parse("hw:2"), pair("2", None));
        assert_eq!(parse("hw:1,x"), None);
        assert_eq!(parse("default"), None);

        let listing = "Source #0\n\tName: out.monitor\n\t\talsa.card = \"1\"\n\
                       \t\talsa.device = \"1\"\n\
                       Source #1\n\tName: mic0\n\t\talsa.card = \"1\"\n\
                       \t\talsa.device = \"0\"\n\
                       Source #2\n\tName: mic1\n\t\talsa.card = \"1\"\n\
                       \t\talsa.device = \"1\"\n\
                       Source #3\n\tName: cam\n\t\talsa.card = \"2\"\n";
        let find = |c, d| find_pulse_source_for_alsa(listing, c, d);
        assert_eq!(find("1", Some("1")).as_deref(), Some("mic1"));
        assert_eq!(find("1", Some("0")).as_deref(), Some("mic0"));
        assert_eq!(find("2", None).as_deref(), Some("cam"));
        assert_eq!(find("3", None), None);
    }
}
