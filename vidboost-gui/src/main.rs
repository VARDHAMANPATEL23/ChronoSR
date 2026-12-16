#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use crossbeam_channel::{unbounded, Receiver};
use eframe::egui::{self, Align, Color32, CornerRadius, FontId, Margin, Pos2, Rect, RichText, Shape, Stroke, Vec2};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use vidboost::gpu::GpuPassTimings;
use vidboost::upscale::UpscaleMode;
use vidboost::{
    check_ffmpeg, default_encoder, default_output_for_input, format_duration, list_live_formats,
    probe_gpu, probe_media, recommend_hardware_preset, resolve_output_dims_and_mode, run_pipeline,
    Backend, Cfg, Encoder, GpuSummary, LiveFormat, MediaInfo, ProgressEvent,
};

// Brand kit tonal palette (aligned with assets/brand/chronosr_brandkit.jpg)
const BG_ABYSS: Color32 = Color32::from_rgb(11, 14, 20);       // #0B0E14
const SURFACE_PANEL: Color32 = Color32::from_rgb(17, 22, 33);  // #111621
const SURFACE_CARD: Color32 = Color32::from_rgb(23, 30, 44);   // #171E2C
const SURFACE_CTRL: Color32 = Color32::from_rgb(30, 39, 56);   // #1E2738
const SURFACE_HOVER: Color32 = Color32::from_rgb(39, 51, 74);  // #27334A
const BORDER_SUBTLE: Color32 = Color32::from_rgb(38, 49, 68);  // subtle structural divider
const TEXT_PRIMARY: Color32 = Color32::from_rgb(243, 246, 252);// #F3F6FC
const TEXT_MUTED: Color32 = Color32::from_rgb(148, 163, 184);  // #94A3B8
const ACCENT_CYAN: Color32 = Color32::from_rgb(46, 230, 214);  // #2EE6D6
const ACCENT_CYAN_DIM: Color32 = Color32::from_rgb(22, 68, 74);
const ACCENT_AMBER: Color32 = Color32::from_rgb(245, 166, 35); // #F5A623
const STATUS_GREEN: Color32 = Color32::from_rgb(52, 211, 153); // #34D399
const STATUS_RED: Color32 = Color32::from_rgb(248, 113, 113);  // #F87171

fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("ChronoSR · vidboost v3.0")
            .with_inner_size([1180.0, 780.0])
            .with_min_inner_size([360.0, 560.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native(
        "ChronoSR",
        options,
        Box::new(|cc| {
            apply_theme(&cc.egui_ctx);
            Ok(Box::new(ChronoGui::new()))
        }),
    )
}

fn apply_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.panel_fill = BG_ABYSS;
    visuals.window_fill = SURFACE_PANEL;
    visuals.extreme_bg_color = BG_ABYSS;
    visuals.faint_bg_color = SURFACE_CARD;

    visuals.widgets.noninteractive.bg_fill = SURFACE_CARD;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0, BORDER_SUBTLE);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);

    visuals.widgets.inactive.bg_fill = SURFACE_CTRL;
    visuals.widgets.inactive.bg_stroke = Stroke::NONE;
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(6);

    visuals.widgets.hovered.bg_fill = SURFACE_HOVER;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0, ACCENT_CYAN);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(6);

    visuals.widgets.active.bg_fill = ACCENT_CYAN_DIM;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0, ACCENT_CYAN);
    visuals.widgets.active.fg_stroke = Stroke::new(1.0, TEXT_PRIMARY);
    visuals.widgets.active.corner_radius = CornerRadius::same(6);

    visuals.selection.bg_fill = ACCENT_CYAN_DIM;
    visuals.selection.stroke = Stroke::new(1.0, ACCENT_CYAN);
    ctx.set_visuals(visuals);

    let mut style = (*ctx.style_of(egui::Theme::Dark)).clone();
    style.spacing.item_spacing = Vec2::new(8.0, 8.0);
    style.spacing.button_padding = Vec2::new(12.0, 7.0);
    style.spacing.interact_size.y = 30.0;
    ctx.set_style_of(egui::Theme::Dark, style);
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SourceMode {
    File,
    Live,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ResMode {
    Native,
    ScaleFactor,
    Preset,
    Custom,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RunStatus {
    Idle,
    Running,
    Done,
    Cancelled,
    Failed,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LayoutTier {
    Compact,  // < 640px (Smartphone / Handheld)
    Medium,   // 640..1019px (Tablet / Narrow Split)
    Expanded, // >= 1020px (Studio Desktop)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PreviewProfile {
    Auto,
    Desktop,
    Tablet,
    Mobile,
}

impl PreviewProfile {
    fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Desktop => "Desktop",
            Self::Tablet => "Tablet",
            Self::Mobile => "Phone",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum MobileTab {
    Studio,
    Compute,
    Telemetry,
}

enum StartupMsg {
    Gpu(Result<GpuSummary, String>),
    Ffmpeg(Result<String, String>),
    Probe(PathBuf, Result<MediaInfo, String>),
    LiveFormats(String, Result<Vec<LiveFormat>, String>),
}

enum WorkerDone {
    Ok(PathBuf),
    Err(String),
}

struct ChronoGui {
    preview_profile: PreviewProfile,
    mobile_tab: MobileTab,
    source_mode: SourceMode,
    // File mode fields
    input_path: String,
    output_path: String,
    audio_path: String,
    work_dir: String,
    drive_chunks: String,
    keep_chunks: bool,
    start_str: String,
    limit_str: String,
    probed_info: Option<MediaInfo>,
    probing_file: bool,
    probe_error: Option<String>,
    // Live mode fields
    live_dev: String,
    live_output_path: String,
    capture_w: usize,
    capture_h: usize,
    audio_dev: String,
    audio_backend_idx: usize,
    live_formats: Option<Vec<LiveFormat>>,
    probing_live: bool,
    live_probe_err: Option<String>,
    // Framegen & SR settings
    in_fps: usize,
    fps: usize,
    upscale: UpscaleMode,
    res_mode: ResMode,
    scale_factor: f64,
    preset_res_idx: usize,
    custom_w: usize,
    custom_h: usize,
    sharpness: f32,
    // Compute & encoder settings
    backend: Backend,
    encoder: Encoder,
    hwdecode: bool,
    qp: u32,
    crf: u32,
    cq: u32,
    vt_q: u32,
    preset: String,
    chunk_secs: usize,
    workers_auto: bool,
    workers: usize,
    // Async telemetry
    gpu_status: Option<Result<GpuSummary, String>>,
    ffmpeg_status: Option<Result<String, String>>,
    startup_rx: Receiver<StartupMsg>,
    startup_tx: crossbeam_channel::Sender<StartupMsg>,
    run_status: RunStatus,
    cancel_flag: Option<Arc<AtomicBool>>,
    progress_rx: Option<Receiver<ProgressEvent>>,
    done_rx: Option<Receiver<WorkerDone>>,
    progress_pct: f32,
    chunk_done: usize,
    total_chunks: usize,
    last_ms_per_frame: f64,
    last_realtime_x: f64,
    last_eta_secs: f64,
    live_pairs: usize,
    live_dropped: usize,
    live_out_fps: f64,
    live_ms_per_pair: f64,
    last_gpu_timings: Option<GpuPassTimings>,
    last_output_produced: Option<PathBuf>,
    last_error: Option<String>,
    logs: Vec<String>,
}

const RES_PRESETS: [(&str, usize, usize); 5] = [
    ("720p HD (1280×720)", 1280, 720),
    ("1080p FHD (1920×1080)", 1920, 1080),
    ("1440p QHD (2560×1440)", 2560, 1440),
    ("1800p (3200×1800)", 3200, 1800),
    ("4K UHD (3840×2160)", 3840, 2160),
];

impl ChronoGui {
    fn new() -> Self {
        let (startup_tx, startup_rx) = unbounded();
        let tx_gpu = startup_tx.clone();
        std::thread::spawn(move || {
            let _ = tx_gpu.send(StartupMsg::Gpu(probe_gpu()));
        });
        let tx_ff = startup_tx.clone();
        std::thread::spawn(move || {
            let _ = tx_ff.send(StartupMsg::Ffmpeg(check_ffmpeg()));
        });

        let default_live_dev = if cfg!(target_os = "macos") {
            "0".to_string()
        } else if cfg!(target_os = "windows") {
            "OBS Virtual Camera".to_string()
        } else {
            "/dev/video0".to_string()
        };

        Self {
            preview_profile: PreviewProfile::Auto,
            mobile_tab: MobileTab::Studio,
            source_mode: SourceMode::File,
            input_path: String::new(),
            output_path: String::new(),
            audio_path: String::new(),
            work_dir: "vidboost_work".to_string(),
            drive_chunks: String::new(),
            keep_chunks: false,
            start_str: "0".to_string(),
            limit_str: String::new(),
            probed_info: None,
            probing_file: false,
            probe_error: None,
            live_dev: default_live_dev,
            live_output_path: "live_capture.mkv".to_string(),
            capture_w: 1920,
            capture_h: 1080,
            audio_dev: String::new(),
            audio_backend_idx: 0,
            live_formats: None,
            probing_live: false,
            live_probe_err: None,
            in_fps: 30,
            fps: 60,
            upscale: UpscaleMode::Sgsr,
            res_mode: ResMode::Native,
            scale_factor: 1.5,
            preset_res_idx: 1,
            custom_w: 1920,
            custom_h: 1080,
            sharpness: 0.2,
            backend: Backend::Vulkan,
            encoder: default_encoder(),
            hwdecode: false,
            qp: 20,
            crf: 16,
            cq: 18,
            vt_q: 65,
            preset: "veryfast".to_string(),
            chunk_secs: 60,
            workers_auto: true,
            workers: 1,
            gpu_status: None,
            ffmpeg_status: None,
            startup_rx,
            startup_tx,
            run_status: RunStatus::Idle,
            cancel_flag: None,
            progress_rx: None,
            done_rx: None,
            progress_pct: 0.0,
            chunk_done: 0,
            total_chunks: 0,
            last_ms_per_frame: 0.0,
            last_realtime_x: 0.0,
            last_eta_secs: 0.0,
            live_pairs: 0,
            live_dropped: 0,
            live_out_fps: 0.0,
            live_ms_per_pair: 0.0,
            last_gpu_timings: None,
            last_output_produced: None,
            last_error: None,
            logs: vec!["ChronoSR v3.0 studio ready. Drop or browse a video clip to begin.".into()],
        }
    }

    fn resolve_tier(&self, raw_w: f32) -> (LayoutTier, Option<f32>) {
        match self.preview_profile {
            PreviewProfile::Mobile => (LayoutTier::Compact, Some(raw_w.min(410.0))),
            PreviewProfile::Tablet => (LayoutTier::Medium, Some(raw_w.min(820.0))),
            PreviewProfile::Desktop => (LayoutTier::Expanded, None),
            PreviewProfile::Auto => {
                if raw_w < 640.0 {
                    (LayoutTier::Compact, None)
                } else if raw_w < 1020.0 {
                    (LayoutTier::Medium, None)
                } else {
                    (LayoutTier::Expanded, None)
                }
            }
        }
    }

    fn set_input_file(&mut self, path: PathBuf) {
        self.input_path = path.to_string_lossy().into_owned();
        if self.output_path.trim().is_empty() || self.output_path.ends_with("_boosted.mp4") {
            self.output_path = default_output_for_input(&path).to_string_lossy().into_owned();
        }
        self.probed_info = None;
        self.probe_error = None;
        self.probing_file = true;
        let tx = self.startup_tx.clone();
        std::thread::spawn(move || {
            let res = probe_media(&path);
            let _ = tx.send(StartupMsg::Probe(path, res));
        });
    }

    fn trigger_live_probe(&mut self) {
        let dev = self.live_dev.trim().to_string();
        if dev.is_empty() {
            return;
        }
        self.probing_live = true;
        self.live_probe_err = None;
        let tx = self.startup_tx.clone();
        std::thread::spawn(move || {
            let res = list_live_formats(&dev);
            let _ = tx.send(StartupMsg::LiveFormats(dev, res));
        });
    }

    fn effective_in_dims(&self) -> (usize, usize) {
        if self.source_mode == SourceMode::Live {
            (self.capture_w.max(16) & !1, self.capture_h.max(16) & !1)
        } else if let Some(info) = &self.probed_info {
            (info.width, info.height)
        } else {
            (1280, 720)
        }
    }

    fn resolved_out_dims(&self) -> (usize, usize) {
        let (sw, sh) = self.effective_in_dims();
        match self.res_mode {
            ResMode::Native => (sw, sh),
            ResMode::ScaleFactor => {
                let sc = self.scale_factor.max(0.25);
                (
                    (((sw as f64 * sc).round() as usize) & !1).max(16),
                    (((sh as f64 * sc).round() as usize) & !1).max(16),
                )
            }
            ResMode::Preset => {
                let (_, pw, ph) = RES_PRESETS[self.preset_res_idx];
                (pw, ph)
            }
            ResMode::Custom => ((self.custom_w.max(16) & !1), (self.custom_h.max(16) & !1)),
        }
    }

    fn build_cfg(&self) -> Result<Cfg, String> {
        let mut cfg = Cfg::default();
        cfg.backend = self.backend;
        cfg.encoder = self.encoder;
        cfg.hwdecode = self.hwdecode;
        cfg.in_fps = self.in_fps.max(1);
        cfg.fps = self.fps.max(cfg.in_fps);
        cfg.qp = self.qp;
        cfg.crf = self.crf;
        cfg.cq = self.cq;
        cfg.vt_q = self.vt_q;
        cfg.preset = if self.preset.trim().is_empty() {
            "veryfast".to_string()
        } else {
            self.preset.trim().to_string()
        };
        cfg.chunk = self.chunk_secs.max(1);
        cfg.workers = if self.workers_auto { 0 } else { self.workers.max(1) };
        cfg.sharpness = self.sharpness.clamp(0.0, 1.0);
        cfg.upscale = Some(self.upscale);

        match self.res_mode {
            ResMode::Native => {
                cfg.scale = None;
                cfg.out_w = 0;
                cfg.out_h = 0;
            }
            ResMode::ScaleFactor => {
                if !self.scale_factor.is_finite() || self.scale_factor <= 0.0 {
                    return Err("Scale factor must be > 0".to_string());
                }
                cfg.scale = Some(self.scale_factor);
            }
            ResMode::Preset => {
                let (_, pw, ph) = RES_PRESETS[self.preset_res_idx];
                cfg.out_w = pw;
                cfg.out_h = ph;
            }
            ResMode::Custom => {
                let cw = self.custom_w & !1;
                let ch = self.custom_h & !1;
                if cw < 16 || ch < 16 {
                    return Err("Custom resolution must be at least 16×16".to_string());
                }
                cfg.out_w = cw;
                cfg.out_h = ch;
            }
        }

        if self.source_mode == SourceMode::File {
            let inp = self.input_path.trim();
            if inp.is_empty() {
                return Err("Please select an input video file.".to_string());
            }
            let inp_path = PathBuf::from(inp);
            if !inp_path.exists() {
                return Err(format!("Input file does not exist: {}", inp_path.display()));
            }
            cfg.input = Some(inp_path.clone());
            let out = self.output_path.trim();
            cfg.output = if out.is_empty() {
                default_output_for_input(&inp_path)
            } else {
                PathBuf::from(out)
            };
            let aud = self.audio_path.trim();
            cfg.audio = if aud.is_empty() {
                Some(inp_path)
            } else {
                Some(PathBuf::from(aud))
            };
            cfg.work = PathBuf::from(if self.work_dir.trim().is_empty() {
                "vidboost_work"
            } else {
                self.work_dir.trim()
            });
            let dc = self.drive_chunks.trim();
            cfg.drive_chunks = if dc.is_empty() {
                None
            } else {
                Some(PathBuf::from(dc))
            };
            cfg.keep = self.keep_chunks;
            cfg.start = if self.start_str.trim().is_empty() {
                0.0
            } else {
                self.start_str
                    .trim()
                    .parse::<f64>()
                    .map_err(|_| "Invalid Start seconds".to_string())?
            };
            cfg.limit = if self.limit_str.trim().is_empty() {
                None
            } else {
                Some(
                    self.limit_str
                        .trim()
                        .parse::<f64>()
                        .map_err(|_| "Invalid Limit seconds".to_string())?,
                )
            };
        } else {
            let dev = self.live_dev.trim();
            if dev.is_empty() {
                return Err("Please enter a capture device (e.g. /dev/video0).".to_string());
            }
            cfg.live_dev = Some(dev.to_string());
            let cw = self.capture_w & !1;
            let ch = self.capture_h & !1;
            if cw < 16 || ch < 16 {
                return Err("Capture dimensions must be >= 16×16".to_string());
            }
            cfg.capture_w = cw;
            cfg.capture_h = ch;
            cfg.output = PathBuf::from(if self.live_output_path.trim().is_empty() {
                "live_capture.mkv"
            } else {
                self.live_output_path.trim()
            });
            let adev = self.audio_dev.trim();
            cfg.audio_dev = if adev.is_empty() {
                None
            } else {
                Some(adev.to_string())
            };
            cfg.audio_backend = match self.audio_backend_idx {
                1 => Some("pulse".to_string()),
                2 => Some("alsa".to_string()),
                3 => Some("avfoundation".to_string()),
                4 => Some("dshow".to_string()),
                _ => None,
            };
        }

        let (sw, sh) = self.effective_in_dims();
        resolve_output_dims_and_mode(&mut cfg, sw, sh);
        Ok(cfg)
    }

    fn cli_preview(&self) -> String {
        let mut parts = vec!["vidboost".to_string()];
        if self.source_mode == SourceMode::File {
            let inp = if self.input_path.trim().is_empty() {
                "<input.mp4>"
            } else {
                self.input_path.trim()
            };
            parts.push(format!("-i \"{inp}\""));
            if !self.output_path.trim().is_empty() {
                parts.push(format!("-o \"{}\"", self.output_path.trim()));
            }
        } else {
            parts.push(format!("--live \"{}\"", self.live_dev.trim()));
            parts.push(format!("--capture-size {}x{}", self.capture_w & !1, self.capture_h & !1));
            parts.push(format!("-o \"{}\"", self.live_output_path.trim()));
        }
        parts.push(format!("--in-fps {} --fps {}", self.in_fps, self.fps));
        match self.res_mode {
            ResMode::Native => {}
            ResMode::ScaleFactor => parts.push(format!("--scale {:.2}", self.scale_factor)),
            ResMode::Preset => {
                let (_, pw, ph) = RES_PRESETS[self.preset_res_idx];
                parts.push(format!("--out-res {pw}x{ph}"));
            }
            ResMode::Custom => {
                parts.push(format!("--out-res {}x{}", self.custom_w & !1, self.custom_h & !1));
            }
        }
        parts.push(format!("--upscale {}", self.upscale.as_str()));
        if self.upscale != UpscaleMode::None {
            parts.push(format!("--sharpness {:.2}", self.sharpness));
        }
        let bflag = match self.backend {
            Backend::Vulkan => "vulkan",
            Backend::Native => "native",
            Backend::FfmpegMci => "ffmpeg-mci",
            Backend::FfmpegFast => "ffmpeg-fast",
            Backend::FfmpegBlend => "ffmpeg-blend",
        };
        let eflag = match self.encoder {
            Encoder::Vaapi => format!("vaapi --qp {}", self.qp),
            Encoder::X264 => format!("x264 --crf {} --preset {}", self.crf, self.preset),
            Encoder::Nvenc => format!("nvenc --cq {} --preset {}", self.cq, self.preset),
            Encoder::Videotoolbox => format!("videotoolbox --vt-q {}", self.vt_q),
        };
        parts.push(format!("--backend {bflag} --encoder {eflag}"));
        if self.hwdecode {
            parts.push("--hwdecode".to_string());
        }
        parts.join(" ")
    }

    fn start_job(&mut self) {
        let cfg = match self.build_cfg() {
            Ok(c) => c,
            Err(e) => {
                self.run_status = RunStatus::Failed;
                self.last_error = Some(e.clone());
                self.push_log(format!("ERROR: {e}"));
                return;
            }
        };

        let cancel = Arc::new(AtomicBool::new(false));
        let (ev_tx, ev_rx) = unbounded::<ProgressEvent>();
        let (done_tx, done_rx) = unbounded::<WorkerDone>();

        self.cancel_flag = Some(cancel.clone());
        self.progress_rx = Some(ev_rx);
        self.done_rx = Some(done_rx);
        self.run_status = RunStatus::Running;
        self.progress_pct = 0.0;
        self.chunk_done = 0;
        self.total_chunks = 0;
        self.last_ms_per_frame = 0.0;
        self.last_realtime_x = 0.0;
        self.last_eta_secs = 0.0;
        self.live_pairs = 0;
        self.live_dropped = 0;
        self.live_out_fps = 0.0;
        self.live_ms_per_pair = 0.0;
        self.last_gpu_timings = None;
        self.last_output_produced = None;
        self.last_error = None;
        self.push_log(format!("> {}", self.cli_preview()));

        std::thread::spawn(move || {
            let res = run_pipeline(cfg, cancel, Some(ev_tx));
            let msg = match res {
                Ok(out) => WorkerDone::Ok(out),
                Err(e) => WorkerDone::Err(e),
            };
            let _ = done_tx.send(msg);
        });
    }

    fn stop_job(&mut self) {
        if let Some(flag) = &self.cancel_flag {
            flag.store(true, Ordering::Relaxed);
            self.push_log("Cancellation requested — finishing active step cleanly...".into());
        }
    }

    fn push_log(&mut self, line: String) {
        self.logs.push(line);
        if self.logs.len() > 500 {
            let drain = self.logs.len() - 500;
            self.logs.drain(0..drain);
        }
    }

    fn poll_async(&mut self) {
        while let Ok(msg) = self.startup_rx.try_recv() {
            match msg {
                StartupMsg::Gpu(r) => {
                    if let Ok(ref s) = r {
                        self.push_log(format!(
                            "Detected {} GPU: {} (f16={}, timestamps={})",
                            s.api_name, s.adapter_name, s.uses_f16, s.has_timestamps
                        ));
                    }
                    self.gpu_status = Some(r);
                }
                StartupMsg::Ffmpeg(r) => self.ffmpeg_status = Some(r),
                StartupMsg::Probe(path, res) => {
                    if Path::new(&self.input_path) == path.as_path() {
                        self.probing_file = false;
                        match res {
                            Ok(info) => {
                                if let Some(fps) = info.fps_est {
                                    let r = fps.round() as usize;
                                    if (12..=240).contains(&r) {
                                        self.in_fps = r;
                                        if self.fps < r * 2 {
                                            self.fps = r * 2;
                                        }
                                    }
                                }
                                self.custom_w = info.width;
                                self.custom_h = info.height;
                                self.probed_info = Some(info);
                                self.probe_error = None;
                            }
                            Err(e) => {
                                self.probed_info = None;
                                self.probe_error = Some(e);
                            }
                        }
                    }
                }
                StartupMsg::LiveFormats(dev, res) => {
                    if self.live_dev.trim() == dev {
                        self.probing_live = false;
                        match res {
                            Ok(fmts) => {
                                if let Some(first) = fmts.first() {
                                    let supported = fmts
                                        .iter()
                                        .any(|f| f.width == self.capture_w && f.height == self.capture_h);
                                    if !supported {
                                        self.capture_w = first.width;
                                        self.capture_h = first.height;
                                    }
                                }
                                self.live_formats = Some(fmts);
                                self.live_probe_err = None;
                            }
                            Err(e) => {
                                self.live_formats = None;
                                self.live_probe_err = Some(e);
                            }
                        }
                    }
                }
            }
        }

        if let Some(rx) = self.progress_rx.clone() {
            while let Ok(ev) = rx.try_recv() {
                match ev {
                    ProgressEvent::Log(line) => self.push_log(line),
                    ProgressEvent::GpuReady(g) => self.gpu_status = Some(Ok(g)),
                    ProgressEvent::Started { total_chunks, .. } => {
                        self.total_chunks = total_chunks;
                    }
                    ProgressEvent::ChunkDone {
                        chunk_idx: _,
                        total_chunks,
                        skipped: _,
                        elapsed_secs: _,
                        chunk_secs: _,
                        ms_per_frame,
                        realtime_x,
                        eta_secs,
                        pct,
                        gpu,
                    } => {
                        self.chunk_done += 1;
                        self.total_chunks = total_chunks;
                        self.progress_pct = (pct as f32 / 100.0).clamp(0.0, 1.0);
                        self.last_ms_per_frame = ms_per_frame;
                        self.last_realtime_x = realtime_x;
                        self.last_eta_secs = eta_secs;
                        if gpu.is_some() {
                            self.last_gpu_timings = gpu;
                        }
                    }
                    ProgressEvent::LiveStats {
                        pairs,
                        dropped,
                        ms_per_pair,
                        out_fps,
                        elapsed_secs: _,
                        gpu,
                    } => {
                        self.live_pairs = pairs;
                        self.live_dropped = dropped;
                        self.live_ms_per_pair = ms_per_pair;
                        self.live_out_fps = out_fps;
                        if gpu.is_some() {
                            self.last_gpu_timings = gpu;
                        }
                    }
                    ProgressEvent::Finished(out) => {
                        self.last_output_produced = Some(out);
                    }
                }
            }
        }

        if let Some(rx) = &self.done_rx {
            if let Ok(done) = rx.try_recv() {
                match done {
                    WorkerDone::Ok(out) => {
                        self.run_status = RunStatus::Done;
                        self.progress_pct = 1.0;
                        self.last_output_produced = Some(out);
                    }
                    WorkerDone::Err(e) => {
                        let cancelled = self
                            .cancel_flag
                            .as_ref()
                            .is_some_and(|f| f.load(Ordering::Relaxed));
                        if cancelled {
                            self.run_status = RunStatus::Cancelled;
                        } else {
                            self.run_status = RunStatus::Failed;
                            self.last_error = Some(e);
                        }
                    }
                }
                self.cancel_flag = None;
                self.progress_rx = None;
                self.done_rx = None;
            }
        }
    }
}

impl eframe::App for ChronoGui {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        self.poll_async();

        // Drag & drop files anywhere
        let dropped = ui.ctx().input(|i| i.raw.dropped_files.clone());
        if let Some(file) = dropped.first() {
            let path = file.path().to_path_buf();
            if self.run_status != RunStatus::Running {
                self.source_mode = SourceMode::File;
                self.set_input_file(path);
            }
        }

        if self.run_status == RunStatus::Running || self.probing_file || self.probing_live {
            ui.ctx().request_repaint_after(std::time::Duration::from_millis(80));
        }

        let raw_w = ui.available_width();
        let (tier, forced_max_w) = self.resolve_tier(raw_w);

        // Top Studio Header
        egui::Panel::top("chronosr_header")
            .frame(
                egui::Frame::new()
                    .fill(SURFACE_PANEL)
                    .inner_margin(Margin::symmetric(14, 10)),
            )
            .show(ui, |ui| self.render_header(ui, tier));

        // Responsive Shell Routing
        match tier {
            LayoutTier::Expanded => {
                egui::Panel::right("telemetry_deck")
                    .resizable(true)
                    .default_size(400.0)
                    .min_size(330.0)
                    .frame(
                        egui::Frame::new()
                            .fill(SURFACE_PANEL)
                            .inner_margin(Margin::same(16)),
                    )
                    .show(ui, |ui| {
                        egui::ScrollArea::vertical().show(ui, |ui| {
                            self.render_telemetry_panel(ui, true);
                        });
                    });

                egui::CentralPanel::default()
                    .frame(
                        egui::Frame::new()
                            .fill(BG_ABYSS)
                            .inner_margin(Margin::same(16)),
                    )
                    .show(ui, |ui| {
                        egui::ScrollArea::vertical().show(ui, |ui| {
                            self.render_config_all(ui, false);
                        });
                    });
            }
            LayoutTier::Medium | LayoutTier::Compact => {
                // Thumb-friendly Bottom Execution & Tab Navigation Bar
                egui::Panel::bottom("mobile_dock")
                    .frame(
                        egui::Frame::new()
                            .fill(SURFACE_PANEL)
                            .inner_margin(Margin::symmetric(12, 10)),
                    )
                    .show(ui, |ui| {
                        self.render_responsive_dock(ui, tier, forced_max_w);
                    });

                egui::CentralPanel::default()
                    .frame(
                        egui::Frame::new()
                            .fill(BG_ABYSS)
                            .inner_margin(Margin::symmetric(12, 12)),
                    )
                    .show(ui, |ui| {
                        let content_w = forced_max_w.unwrap_or(ui.available_width());
                        ui.vertical_centered(|ui| {
                            ui.set_max_width(content_w);
                            egui::ScrollArea::vertical().show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                self.render_compact_or_medium_body(ui, tier);
                            });
                        });
                    });
            }
        }
    }
}

impl ChronoGui {
    fn render_header(&mut self, ui: &mut egui::Ui, tier: LayoutTier) {
        ui.horizontal_wrapped(|ui| {
            // Custom vector shutter chevron brand mark
            let (mark_rect, _) = ui.allocate_exact_size(Vec2::new(26.0, 22.0), egui::Sense::hover());
            draw_chronosr_mark(ui.painter(), mark_rect);
            ui.add_space(4.0);

            ui.label(
                RichText::new("CHRONOSR")
                    .size(if tier == LayoutTier::Compact { 16.0 } else { 18.0 })
                    .strong()
                    .color(TEXT_PRIMARY),
            );
            ui.label(
                RichText::new("v3.0")
                    .size(12.5)
                    .strong()
                    .color(ACCENT_CYAN),
            );

            ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                // Status readout
                let (st_label, st_col) = match self.run_status {
                    RunStatus::Idle => ("READY", TEXT_MUTED),
                    RunStatus::Running => ("RENDERING", STATUS_GREEN),
                    RunStatus::Done => ("COMPLETE", ACCENT_CYAN),
                    RunStatus::Cancelled => ("STOPPED", ACCENT_AMBER),
                    RunStatus::Failed => ("ERROR", STATUS_RED),
                };
                status_chip(ui, st_label, st_col, SURFACE_CTRL);

                // Layout density / multi-screen preview switcher
                if tier != LayoutTier::Compact || self.preview_profile != PreviewProfile::Auto {
                    egui::ComboBox::from_id_salt("viewport_profile")
                        .width(76.0)
                        .selected_text(format!("View: {}", self.preview_profile.label()))
                        .show_ui(ui, |ui| {
                            for prof in [
                                PreviewProfile::Auto,
                                PreviewProfile::Desktop,
                                PreviewProfile::Tablet,
                                PreviewProfile::Mobile,
                            ] {
                                ui.selectable_value(&mut self.preview_profile, prof, prof.label());
                            }
                        });
                }

                // FFmpeg status (Expanded/Medium)
                if tier != LayoutTier::Compact {
                    match &self.ffmpeg_status {
                        Some(Ok(_)) => status_chip(ui, "FFmpeg", STATUS_GREEN, SURFACE_CARD),
                        Some(Err(_)) => status_chip(ui, "FFmpeg Missing", STATUS_RED, SURFACE_CARD),
                        None => status_chip(ui, "FFmpeg...", TEXT_MUTED, SURFACE_CARD),
                    }
                }

                // Hardware Compute API badge
                match &self.gpu_status {
                    Some(Ok(g)) => {
                        let txt = if tier == LayoutTier::Compact {
                            format!("{} {}", g.api_name, if g.uses_f16 { "FP16" } else { "FP32" })
                        } else {
                            format!(
                                "{} · {} · {}",
                                g.api_name,
                                g.adapter_name,
                                if g.uses_f16 { "FP16" } else { "FP32" }
                            )
                        };
                        status_chip(ui, &txt, ACCENT_CYAN, SURFACE_CARD);
                    }
                    Some(Err(_)) => status_chip(ui, "CPU Fallback", ACCENT_AMBER, SURFACE_CARD),
                    None => status_chip(ui, "GPU...", TEXT_MUTED, SURFACE_CARD),
                }
            });
        });
    }

    fn render_compact_or_medium_body(&mut self, ui: &mut egui::Ui, tier: LayoutTier) {
        if tier == LayoutTier::Medium {
            // Two-tab layout for Medium (Tablet)
            ui.horizontal(|ui| {
                let studio_sel = self.mobile_tab != MobileTab::Telemetry;
                if mode_pill(ui, "Studio & Compute", studio_sel).clicked() {
                    self.mobile_tab = MobileTab::Studio;
                }
                if mode_pill(ui, "Telemetry & Logs", self.mobile_tab == MobileTab::Telemetry).clicked() {
                    self.mobile_tab = MobileTab::Telemetry;
                }
            });
            ui.add_space(10.0);
            if self.mobile_tab == MobileTab::Telemetry {
                self.render_telemetry_panel(ui, false);
            } else {
                self.render_config_all(ui, true);
            }
        } else {
            // Compact (Smartphone) 3-tab single-column experience
            match self.mobile_tab {
                MobileTab::Studio => self.render_studio_tab(ui, true),
                MobileTab::Compute => self.render_compute_tab(ui, true),
                MobileTab::Telemetry => self.render_telemetry_panel(ui, false),
            }
        }
    }

    fn render_responsive_dock(&mut self, ui: &mut egui::Ui, tier: LayoutTier, forced_max_w: Option<f32>) {
        let w = forced_max_w.unwrap_or(ui.available_width());
        ui.vertical_centered(|ui| {
            ui.set_max_width(w);
            if tier == LayoutTier::Compact {
                // Bottom navigation bar matching mobile screen design
                ui.columns(3, |cols| {
                    for (idx, (tab, title)) in [
                        (MobileTab::Studio, "Studio"),
                        (MobileTab::Compute, "Compute"),
                        (MobileTab::Telemetry, "Telemetry"),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let active = self.mobile_tab == tab;
                        let btn = egui::Button::new(
                            RichText::new(title)
                                .size(13.0)
                                .strong()
                                .color(if active { ACCENT_CYAN } else { TEXT_MUTED }),
                        )
                        .fill(if active { ACCENT_CYAN_DIM } else { SURFACE_CARD })
                        .min_size(Vec2::new(cols[idx].available_width(), 34.0));
                        if cols[idx].add(btn).clicked() {
                            self.mobile_tab = tab;
                        }
                    }
                });
                ui.add_space(8.0);
            }

            // Progress summary + primary action button
            if self.total_chunks > 0 || self.run_status == RunStatus::Running {
                let lbl = if self.source_mode == SourceMode::File {
                    format!(
                        "{}/{} chunks · {:.1} ms/pair · {:.2}× rt · ETA {}",
                        self.chunk_done,
                        self.total_chunks,
                        self.last_ms_per_frame,
                        self.last_realtime_x,
                        format_duration(self.last_eta_secs)
                    )
                } else {
                    format!("{} pairs · {:.1} fps", self.live_pairs, self.live_out_fps)
                };
                ui.add(
                    egui::ProgressBar::new(self.progress_pct)
                        .text(lbl)
                        .animate(self.run_status == RunStatus::Running),
                );
                ui.add_space(6.0);
            }

            self.render_action_buttons(ui, true);
        });
    }

    fn render_config_all(&mut self, ui: &mut egui::Ui, compact_fields: bool) {
        self.render_studio_tab(ui, compact_fields);
        ui.add_space(12.0);
        self.render_compute_tab(ui, compact_fields);
    }

    fn render_studio_tab(&mut self, ui: &mut egui::Ui, compact_fields: bool) {
        let locked = self.run_status == RunStatus::Running;
        ui.add_enabled_ui(!locked, |ui| {
            // Source Switcher
            ui.horizontal(|ui| {
                if mode_pill(ui, "File Boost", self.source_mode == SourceMode::File).clicked() {
                    self.source_mode = SourceMode::File;
                }
                if mode_pill(ui, "Live Capture", self.source_mode == SourceMode::Live).clicked() {
                    self.source_mode = SourceMode::Live;
                    if self.live_formats.is_none() && !self.probing_live {
                        self.trigger_live_probe();
                    }
                }
            });
            ui.add_space(10.0);

            // Source & Destination surface
            surface_card(ui, |ui| {
                if self.source_mode == SourceMode::File {
                    section_heading(ui, "Source & Destination", "Drop a video anywhere or browse");
                    if compact_fields {
                        self.render_file_fields_stacked(ui);
                    } else {
                        self.render_file_fields_grid(ui);
                    }

                    ui.add_space(6.0);
                    if self.probing_file {
                        ui.label(RichText::new("Probing media stream...").size(12.0).color(ACCENT_CYAN));
                    } else if let Some(info) = &self.probed_info {
                        let fps_s = info
                            .fps_est
                            .map(|f| format!("{f:.2} fps"))
                            .unwrap_or_else(|| "unknown fps".into());
                        let aud_s = if info.has_audio { "audio" } else { "no audio" };
                        ui.label(
                            RichText::new(format!(
                                "{}×{} · {} · {} · {} · {}",
                                info.width,
                                info.height,
                                fps_s,
                                format_duration(info.duration_secs),
                                aud_s,
                                info.color.space
                            ))
                            .size(12.5)
                            .color(STATUS_GREEN),
                        );
                    } else if let Some(err) = &self.probe_error {
                        ui.label(RichText::new(err).size(12.0).color(STATUS_RED));
                    }
                } else {
                    section_heading(
                        ui,
                        "Live Capture Device",
                        "Low-latency V4L2 / AVFoundation / DirectShow stream",
                    );
                    if compact_fields {
                        self.render_live_fields_stacked(ui);
                    } else {
                        self.render_live_fields_grid(ui);
                    }

                    if self.probing_live {
                        ui.label(RichText::new("Probing camera formats...").size(12.0).color(ACCENT_CYAN));
                    } else if let Some(fmts) = &self.live_formats {
                        ui.horizontal_wrapped(|ui| {
                            ui.label(RichText::new("Formats:").size(12.0).color(STATUS_GREEN));
                            let mut seen = Vec::<(usize, usize, String)>::new();
                            for f in fmts {
                                if !seen.iter().any(|(w, h, _)| *w == f.width && *h == f.height) {
                                    seen.push((f.width, f.height, f.input_format.clone()));
                                }
                            }
                            for (w, h, fmt) in seen.into_iter().take(6) {
                                let sel = self.capture_w == w && self.capture_h == h;
                                if mode_pill(ui, &format!("{w}×{h} ({fmt})"), sel).clicked() {
                                    self.capture_w = w;
                                    self.capture_h = h;
                                }
                            }
                        });
                    } else if let Some(err) = &self.live_probe_err {
                        ui.label(RichText::new(err).size(12.0).color(STATUS_RED));
                    }
                }
            });

            ui.add_space(12.0);

            // Frame Generation & Resolution Surface
            surface_card(ui, |ui| {
                section_heading(ui, "Frame Rate & Resolution", "Real-time optical flow timing & target geometry");

                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Input FPS").size(12.5).color(TEXT_MUTED));
                    ui.add(egui::DragValue::new(&mut self.in_fps).range(1..=240));
                    for &f in &[24usize, 30, 60] {
                        if mode_pill(ui, &format!("{f}"), self.in_fps == f).clicked() {
                            self.in_fps = f;
                            if self.fps < f {
                                self.fps = f;
                            }
                        }
                    }
                });
                ui.add_space(4.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Target FPS").size(12.5).color(TEXT_MUTED));
                    ui.add(egui::DragValue::new(&mut self.fps).range(self.in_fps.max(1)..=240));
                    for &f in &[60usize, 90, 120] {
                        if mode_pill(ui, &format!("{f}"), self.fps == f).clicked() {
                            self.fps = f.max(self.in_fps);
                        }
                    }
                });

                ui.add_space(8.0);
                ui.horizontal_wrapped(|ui| {
                    ui.label(RichText::new("Scaling").size(12.5).color(TEXT_MUTED));
                    for (rm, lbl) in [
                        (ResMode::Native, "Native 1:1"),
                        (ResMode::ScaleFactor, "Scale Factor"),
                        (ResMode::Preset, "Preset"),
                        (ResMode::Custom, "Custom"),
                    ] {
                        if mode_pill(ui, lbl, self.res_mode == rm).clicked() {
                            self.res_mode = rm;
                        }
                    }
                });

                match self.res_mode {
                    ResMode::Native => {}
                    ResMode::ScaleFactor => {
                        ui.horizontal_wrapped(|ui| {
                            ui.add(
                                egui::Slider::new(&mut self.scale_factor, 0.5..=3.0)
                                    .step_by(0.05)
                                    .text("Scale"),
                            );
                            if mode_pill(ui, "1.5×", (self.scale_factor - 1.5).abs() < 0.01).clicked() {
                                self.scale_factor = 1.5;
                            }
                            if mode_pill(ui, "2.0×", (self.scale_factor - 2.0).abs() < 0.01).clicked() {
                                self.scale_factor = 2.0;
                            }
                        });
                    }
                    ResMode::Preset => {
                        egui::ComboBox::from_id_salt("res_preset")
                            .selected_text(RES_PRESETS[self.preset_res_idx].0)
                            .show_ui(ui, |ui| {
                                for (idx, (lbl, _, _)) in RES_PRESETS.iter().enumerate() {
                                    ui.selectable_value(&mut self.preset_res_idx, idx, *lbl);
                                }
                            });
                    }
                    ResMode::Custom => {
                        ui.horizontal_wrapped(|ui| {
                            ui.add(egui::DragValue::new(&mut self.custom_w).range(16..=7680).speed(2));
                            ui.label("×");
                            ui.add(egui::DragValue::new(&mut self.custom_h).range(16..=4320).speed(2));
                            ui.label(RichText::new("Even NV12 dims").size(11.5).color(TEXT_MUTED));
                        });
                    }
                }

                let (sw, sh) = self.effective_in_dims();
                let (ow, oh) = self.resolved_out_dims();
                ui.add_space(4.0);
                ui.label(
                    RichText::new(format!("{sw}×{sh} @ {}fps  ->  {ow}×{oh} @ {}fps", self.in_fps, self.fps))
                        .size(12.5)
                        .strong()
                        .color(ACCENT_CYAN),
                );
            });
        });
    }

    fn render_compute_tab(&mut self, ui: &mut egui::Ui, compact_fields: bool) {
        let locked = self.run_status == RunStatus::Running;
        ui.add_enabled_ui(!locked, |ui| {
            // Super-Resolution Engine Card
            surface_card(ui, |ui| {
                section_heading(ui, "Super-Resolution Engine", "Spatial & temporal reconstruction kernels");
                ui.horizontal_wrapped(|ui| {
                    for (mode, title) in [
                        (UpscaleMode::None, "None"),
                        (UpscaleMode::Sgsr, "SGSR v1 (Fastest 60fps)"),
                        (UpscaleMode::Fsr1, "FSR 1.0 (EASU+RCAS)"),
                        (UpscaleMode::Tsr, "TSR (Temporal)"),
                    ] {
                        if mode_pill(ui, title, self.upscale == mode).clicked() {
                            self.upscale = mode;
                        }
                    }
                });
                let sr_desc = match self.upscale {
                    UpscaleMode::None => "Optical-flow interpolation at native resolution, or fast bilinear scaling.",
                    UpscaleMode::Sgsr => "Single-pass 12-tap edge-directed reconstruction + contrast sharpen. 60fps capable.",
                    UpscaleMode::Fsr1 => "Elliptical Lanczos-2 EASU fused into warp + 4-pixel-per-thread RCAS sharpen pass.",
                    UpscaleMode::Tsr => "Flow-guided 5-tap Catmull-Rom ping-pong history + YCoCg & occlusion guards.",
                };
                ui.label(RichText::new(sr_desc).size(12.0).color(TEXT_MUTED));
                ui.add_space(4.0);
                ui.add(
                    egui::Slider::new(&mut self.sharpness, 0.0..=1.0)
                        .fixed_decimals(2)
                        .text("Sharpness"),
                );
            });

            ui.add_space(12.0);

            // Compute Backend & Hardware Encoding
            surface_card(ui, |ui| {
                section_heading(
                    ui,
                    "Compute API & Hardware Encoding",
                    "Native GPU compute · Auto-tuned by device capability tier",
                );

                ui.horizontal_wrapped(|ui| {
                    let gpu_ref = self.gpu_status.as_ref().and_then(|r| r.as_ref().ok());
                    let tier_label = gpu_ref.map_or("CPU Fallback", |g| g.device_tier.as_str());
                    status_chip(ui, tier_label, ACCENT_CYAN, SURFACE_CTRL);
                    if ui.button("Auto-Tune Hardware").clicked() {
                        let rec = recommend_hardware_preset(gpu_ref, default_encoder());
                        self.backend = rec.backend;
                        self.upscale = rec.upscale;
                        self.encoder = rec.encoder;
                        self.hwdecode = rec.hwdecode;
                        self.workers_auto = false;
                        self.workers = rec.workers;
                        self.push_log(format!(
                            "Auto-tuned ({}): backend={}, upscale={}, encoder={}, hwdecode={}, workers={}",
                            rec.tier.as_str(),
                            rec.backend.as_str(),
                            rec.upscale.as_str(),
                            rec.encoder.as_str(),
                            rec.hwdecode,
                            rec.workers
                        ));
                    }
                    if ui.button("Open WebGPU Studio").clicked() {
                        open_web_studio();
                    }
                });
                ui.add_space(6.0);

                let cols = if compact_fields { 1 } else { 2 };
                egui::Grid::new("enc_grid")
                    .num_columns(cols)
                    .spacing([12.0, 8.0])
                    .show(ui, |ui| {
                        ui.label(RichText::new("Compute Backend").color(TEXT_MUTED));
                        if compact_fields {
                            ui.end_row();
                        }
                        egui::ComboBox::from_id_salt("backend_combo")
                            .selected_text(self.backend.as_str())
                            .show_ui(ui, |ui| {
                                for b in [
                                    Backend::Vulkan,
                                    Backend::Native,
                                    Backend::FfmpegMci,
                                    Backend::FfmpegFast,
                                    Backend::FfmpegBlend,
                                ] {
                                    ui.selectable_value(&mut self.backend, b, b.as_str());
                                }
                            });
                        ui.end_row();

                        ui.label(RichText::new("Video Encoder").color(TEXT_MUTED));
                        if compact_fields {
                            ui.end_row();
                        }
                        egui::ComboBox::from_id_salt("encoder_combo")
                            .selected_text(self.encoder.as_str())
                            .show_ui(ui, |ui| {
                                for e in [
                                    Encoder::Vaapi,
                                    Encoder::Videotoolbox,
                                    Encoder::Nvenc,
                                    Encoder::X264,
                                ] {
                                    ui.selectable_value(&mut self.encoder, e, e.as_str());
                                }
                            });
                        ui.end_row();

                        match self.encoder {
                            Encoder::Vaapi => {
                                ui.label(RichText::new("VA-API QP (lower = sharper)").color(TEXT_MUTED));
                                if compact_fields {
                                    ui.end_row();
                                }
                                ui.add(egui::Slider::new(&mut self.qp, 10..=35));
                            }
                            Encoder::X264 => {
                                ui.label(RichText::new("x264 CRF & Preset").color(TEXT_MUTED));
                                if compact_fields {
                                    ui.end_row();
                                }
                                ui.horizontal(|ui| {
                                    ui.add(egui::DragValue::new(&mut self.crf).range(0..=35));
                                    egui::ComboBox::from_id_salt("x264_preset")
                                        .selected_text(&self.preset)
                                        .show_ui(ui, |ui| {
                                            for p in ["ultrafast", "superfast", "veryfast", "faster", "fast", "medium"] {
                                                ui.selectable_value(&mut self.preset, p.to_string(), p);
                                            }
                                        });
                                });
                            }
                            Encoder::Nvenc => {
                                ui.label(RichText::new("NVENC CQ & Preset").color(TEXT_MUTED));
                                if compact_fields {
                                    ui.end_row();
                                }
                                ui.horizontal(|ui| {
                                    ui.add(egui::DragValue::new(&mut self.cq).range(10..=35));
                                    egui::ComboBox::from_id_salt("nvenc_preset")
                                        .selected_text(&self.preset)
                                        .show_ui(ui, |ui| {
                                            for p in ["p1", "p3", "p5", "p6", "p7"] {
                                                ui.selectable_value(&mut self.preset, p.to_string(), p);
                                            }
                                        });
                                });
                            }
                            Encoder::Videotoolbox => {
                                ui.label(RichText::new("VideoToolbox Quality").color(TEXT_MUTED));
                                if compact_fields {
                                    ui.end_row();
                                }
                                ui.add(egui::Slider::new(&mut self.vt_q, 20..=95));
                            }
                        }
                        ui.end_row();

                        ui.label(RichText::new("GPU Video Decode").color(TEXT_MUTED));
                        if compact_fields {
                            ui.end_row();
                        }
                        ui.checkbox(&mut self.hwdecode, "Offload decode to VA-API/CUDA/VT");
                        ui.end_row();
                    });

                ui.add_space(6.0);
                egui::CollapsingHeader::new("Advanced Chunking, Resume & Trim")
                    .default_open(false)
                    .show(ui, |ui| {
                        let acols = if compact_fields { 1 } else { 3 };
                        egui::Grid::new("adv_grid")
                            .num_columns(acols)
                            .spacing([8.0, 6.0])
                            .show(ui, |ui| {
                                ui.label("Work Dir");
                                ui.text_edit_singleline(&mut self.work_dir);
                                if ui.button("Pick").clicked() {
                                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                        self.work_dir = dir.to_string_lossy().into_owned();
                                    }
                                }
                                ui.end_row();

                                ui.label("Mirror Dir");
                                ui.text_edit_singleline(&mut self.drive_chunks);
                                if ui.button("Pick").clicked() {
                                    if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                                        self.drive_chunks = dir.to_string_lossy().into_owned();
                                    }
                                }
                                ui.end_row();

                                ui.label("Chunk Secs");
                                ui.add(egui::DragValue::new(&mut self.chunk_secs).range(2..=600));
                                ui.checkbox(&mut self.keep_chunks, "Keep chunks");
                                ui.end_row();

                                ui.label("Workers");
                                ui.horizontal(|ui| {
                                    ui.checkbox(&mut self.workers_auto, "Auto");
                                    if !self.workers_auto {
                                        ui.add(egui::DragValue::new(&mut self.workers).range(1..=16));
                                    }
                                });
                                if !compact_fields {
                                    ui.label("");
                                }
                                ui.end_row();

                                ui.label("Trim (s)");
                                ui.horizontal(|ui| {
                                    ui.add(egui::TextEdit::singleline(&mut self.start_str).desired_width(56.0));
                                    ui.label("len:");
                                    ui.add(egui::TextEdit::singleline(&mut self.limit_str).desired_width(56.0).hint_text("full"));
                                });
                                if !compact_fields {
                                    ui.label("");
                                }
                                ui.end_row();
                            });
                    });
            });
        });
    }

    fn render_file_fields_grid(&mut self, ui: &mut egui::Ui) {
        egui::Grid::new("file_grid")
            .num_columns(3)
            .spacing([8.0, 8.0])
            .show(ui, |ui| {
                let tw = (ui.available_width() - 185.0).max(120.0);
                ui.label("Input");
                let resp = ui.add_sized(
                    [tw, 28.0],
                    egui::TextEdit::singleline(&mut self.input_path).hint_text("Select MP4 / MKV / MOV..."),
                );
                if resp.lost_focus() && !self.input_path.trim().is_empty() {
                    let p = PathBuf::from(self.input_path.trim());
                    if p.exists() && self.probed_info.is_none() && !self.probing_file {
                        self.set_input_file(p);
                    }
                }
                if ui.button("Browse...").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("Video", &["mp4", "mkv", "mov", "avi", "webm", "ts", "m4v"])
                        .pick_file()
                    {
                        self.set_input_file(path);
                    }
                }
                ui.end_row();

                ui.label("Output");
                ui.add_sized(
                    [tw, 28.0],
                    egui::TextEdit::singleline(&mut self.output_path).hint_text("<input>_boosted.mp4"),
                );
                if ui.button("Save As...").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("MP4 / MKV", &["mp4", "mkv"])
                        .save_file()
                    {
                        self.output_path = path.to_string_lossy().into_owned();
                    }
                }
                ui.end_row();

                ui.label("Audio");
                ui.add_sized(
                    [tw, 28.0],
                    egui::TextEdit::singleline(&mut self.audio_path).hint_text("Optional override"),
                );
                if ui.button("Pick...").clicked() {
                    if let Some(path) = rfd::FileDialog::new().pick_file() {
                        self.audio_path = path.to_string_lossy().into_owned();
                    }
                }
                ui.end_row();
            });
    }

    fn render_file_fields_stacked(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("Input Video").size(12.0).color(TEXT_MUTED));
        ui.horizontal(|ui| {
            let w = (ui.available_width() - 88.0).max(120.0);
            let resp = ui.add_sized(
                [w, 32.0],
                egui::TextEdit::singleline(&mut self.input_path).hint_text("MP4 / MKV / MOV..."),
            );
            if resp.lost_focus() && !self.input_path.trim().is_empty() {
                let p = PathBuf::from(self.input_path.trim());
                if p.exists() && self.probed_info.is_none() && !self.probing_file {
                    self.set_input_file(p);
                }
            }
            if ui.add_sized([80.0, 32.0], egui::Button::new("Browse")).clicked() {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("Video", &["mp4", "mkv", "mov", "avi", "webm", "ts", "m4v"])
                    .pick_file()
                {
                    self.set_input_file(path);
                }
            }
        });
        ui.add_space(4.0);
        ui.label(RichText::new("Output Video").size(12.0).color(TEXT_MUTED));
        ui.horizontal(|ui| {
            let w = (ui.available_width() - 88.0).max(120.0);
            ui.add_sized(
                [w, 32.0],
                egui::TextEdit::singleline(&mut self.output_path).hint_text("<input>_boosted.mp4"),
            );
            if ui.add_sized([80.0, 32.0], egui::Button::new("Save As")).clicked() {
                if let Some(path) = rfd::FileDialog::new()
                    .add_filter("MP4 / MKV", &["mp4", "mkv"])
                    .save_file()
                {
                    self.output_path = path.to_string_lossy().into_owned();
                }
            }
        });
    }

    fn render_live_fields_grid(&mut self, ui: &mut egui::Ui) {
        egui::Grid::new("live_grid")
            .num_columns(3)
            .spacing([8.0, 8.0])
            .show(ui, |ui| {
                let tw = (ui.available_width() - 195.0).max(120.0);
                ui.label("Device");
                ui.add_sized(
                    [tw, 28.0],
                    egui::TextEdit::singleline(&mut self.live_dev)
                        .hint_text("/dev/video0 (Linux), 0 (macOS), DirectShow (Windows)"),
                );
                if ui.button("Probe Cam").clicked() {
                    self.trigger_live_probe();
                }
                ui.end_row();

                ui.label("Capture");
                ui.horizontal(|ui| {
                    ui.add(egui::DragValue::new(&mut self.capture_w).range(16..=7680).speed(2));
                    ui.label("×");
                    ui.add(egui::DragValue::new(&mut self.capture_h).range(16..=4320).speed(2));
                    if mode_pill(ui, "720p", self.capture_w == 1280).clicked() {
                        self.capture_w = 1280;
                        self.capture_h = 720;
                    }
                    if mode_pill(ui, "1080p", self.capture_w == 1920).clicked() {
                        self.capture_w = 1920;
                        self.capture_h = 1080;
                    }
                });
                ui.label("");
                ui.end_row();

                ui.label("Output");
                ui.add_sized([tw, 28.0], egui::TextEdit::singleline(&mut self.live_output_path));
                if ui.button("Save As...").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("Matroska", &["mkv"])
                        .save_file()
                    {
                        self.live_output_path = path.to_string_lossy().into_owned();
                    }
                }
                ui.end_row();

                ui.label("Audio");
                ui.add_sized(
                    [tw, 28.0],
                    egui::TextEdit::singleline(&mut self.audio_dev).hint_text("Optional audio device"),
                );
                let ab_labels = ["Auto", "Pulse", "ALSA", "AVFoundation", "DirectShow"];
                egui::ComboBox::from_id_salt("ab_combo")
                    .selected_text(ab_labels[self.audio_backend_idx])
                    .show_ui(ui, |ui| {
                        for (idx, lbl) in ab_labels.iter().enumerate() {
                            ui.selectable_value(&mut self.audio_backend_idx, idx, *lbl);
                        }
                    });
                ui.end_row();
            });
    }

    fn render_live_fields_stacked(&mut self, ui: &mut egui::Ui) {
        ui.label(RichText::new("Capture Device").size(12.0).color(TEXT_MUTED));
        ui.horizontal(|ui| {
            let w = (ui.available_width() - 88.0).max(120.0);
            ui.add_sized([w, 32.0], egui::TextEdit::singleline(&mut self.live_dev));
            if ui.add_sized([80.0, 32.0], egui::Button::new("Probe")).clicked() {
                self.trigger_live_probe();
            }
        });
        ui.add_space(4.0);
        ui.horizontal_wrapped(|ui| {
            ui.add(egui::DragValue::new(&mut self.capture_w).range(16..=7680).speed(2));
            ui.label("×");
            ui.add(egui::DragValue::new(&mut self.capture_h).range(16..=4320).speed(2));
            if mode_pill(ui, "720p", self.capture_w == 1280).clicked() {
                self.capture_w = 1280;
                self.capture_h = 720;
            }
            if mode_pill(ui, "1080p", self.capture_w == 1920).clicked() {
                self.capture_w = 1920;
                self.capture_h = 1080;
            }
        });
        ui.add_space(4.0);
        ui.label(RichText::new("Output MKV").size(12.0).color(TEXT_MUTED));
        ui.add_sized([ui.available_width(), 32.0], egui::TextEdit::singleline(&mut self.live_output_path));
    }

    fn render_action_buttons(&mut self, ui: &mut egui::Ui, full_width: bool) {
        ui.horizontal(|ui| {
            let has_out = self.last_output_produced.is_some();
            let btn_w = if full_width {
                if has_out {
                    (ui.available_width() - 128.0).max(150.0)
                } else {
                    ui.available_width()
                }
            } else {
                180.0
            };

            if self.run_status == RunStatus::Running {
                let stop_btn = egui::Button::new(
                    RichText::new("Stop Processing")
                        .size(14.5)
                        .strong()
                        .color(TEXT_PRIMARY),
                )
                .fill(Color32::from_rgb(175, 48, 52))
                .min_size(Vec2::new(btn_w, 40.0));
                if ui.add(stop_btn).clicked() {
                    self.stop_job();
                }
            } else {
                let start_label = if self.source_mode == SourceMode::Live {
                    "Start Live Capture"
                } else {
                    "Boost Video"
                };
                let start_btn = egui::Button::new(
                    RichText::new(start_label)
                        .size(14.5)
                        .strong()
                        .color(BG_ABYSS),
                )
                .fill(ACCENT_CYAN)
                .min_size(Vec2::new(btn_w, 40.0));
                if ui.add(start_btn).clicked() {
                    self.start_job();
                }
            }

            if let Some(out) = &self.last_output_produced {
                if ui
                    .add_sized([120.0, 40.0], egui::Button::new("Open Folder"))
                    .clicked()
                {
                    open_containing_folder(out);
                }
            }
        });
    }

    fn render_telemetry_panel(&mut self, ui: &mut egui::Ui, include_actions: bool) {
        if include_actions {
            self.render_action_buttons(ui, true);
            ui.add_space(10.0);
        }

        // Pipeline Progress
        surface_card(ui, |ui| {
            section_heading(ui, "Pipeline Progress", "Real-time frame pair throughput");
            if self.source_mode == SourceMode::File {
                let label = if self.total_chunks > 0 {
                    format!(
                        "{}/{} chunks · {:.1} ms/pair · {:.2}× rt · ETA {}",
                        self.chunk_done,
                        self.total_chunks,
                        self.last_ms_per_frame,
                        self.last_realtime_x,
                        format_duration(self.last_eta_secs)
                    )
                } else {
                    "Ready".to_string()
                };
                ui.add(
                    egui::ProgressBar::new(self.progress_pct)
                        .text(label)
                        .fill(ACCENT_CYAN_DIM)
                        .animate(self.run_status == RunStatus::Running),
                );
            } else {
                ui.label(
                    RichText::new(format!(
                        "Pairs: {} · Output FPS: {:.1} · {:.1} ms/pair · Dropped: {}",
                        self.live_pairs, self.live_out_fps, self.live_ms_per_pair, self.live_dropped
                    ))
                    .size(12.5)
                    .color(TEXT_PRIMARY),
                );
            }
            if let Some(err) = &self.last_error {
                ui.add_space(4.0);
                ui.label(RichText::new(err).size(12.0).color(STATUS_RED));
            }
        });

        ui.add_space(10.0);

        // Hardware GPU Pass Profiler Bar Chart + Breakdown
        surface_card(ui, |ui| {
            section_heading(ui, "GPU Stage Profiler", "Measured pass timings vs 33.3 ms 60fps budget");
            if let Some(st) = &self.last_gpu_timings {
                let na = st.warp_a_samples.max(1) as f64;
                let nb = st.warp_b_samples.max(1) as f64;
                let n = st.samples.max(1) as f64;
                let prep = st.prep_ms / na;
                let flow = (st.flow_fwd_ms + st.flow_bwd_ms) / na;
                let warp = st.warp_a_ms / na + st.warp_b_ms / nb + st.rcas_ms / n;
                draw_gpu_budget_bar(ui, prep, flow, warp);
                ui.add_space(6.0);
                egui::Grid::new("gpu_prof_grid")
                    .num_columns(2)
                    .spacing([18.0, 4.0])
                    .show(ui, |ui| {
                        prof_row(ui, "Pyramid + Census", prep, 8.0);
                        prof_row(ui, "Flow Fwd + Bwd + Mid", flow, 14.0);
                        prof_row(ui, "Warp A + B + RCAS", warp, 18.0);
                        prof_row(ui, "Peak Single Pass", st.max_single_pass_ms, 22.0);
                    });
            } else {
                ui.label(
                    RichText::new("Timestamps populate automatically once Vulkan/Metal/DX12 computes a frame pair.")
                        .size(12.0)
                        .color(TEXT_MUTED),
                );
            }
        });

        ui.add_space(10.0);

        // Equivalent CLI
        surface_card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Equivalent CLI").strong().size(13.0).color(TEXT_PRIMARY));
                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    if ui.small_button("Copy").clicked() {
                        ui.ctx().copy_text(self.cli_preview());
                    }
                });
            });
            let mut cmd_ro = self.cli_preview();
            ui.add(
                egui::TextEdit::multiline(&mut cmd_ro)
                    .desired_rows(2)
                    .desired_width(f32::INFINITY)
                    .interactive(false),
            );
        });

        ui.add_space(10.0);

        // Execution Log
        surface_card(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label(RichText::new("Execution Log").strong().size(13.0).color(TEXT_PRIMARY));
                ui.with_layout(egui::Layout::right_to_left(Align::Center), |ui| {
                    if ui.small_button("Clear").clicked() {
                        self.logs.clear();
                    }
                    if ui.small_button("Copy All").clicked() {
                        ui.ctx().copy_text(self.logs.join("\n"));
                    }
                });
            });
            egui::Frame::new()
                .fill(BG_ABYSS)
                .corner_radius(6.0)
                .inner_margin(Margin::same(8))
                .show(ui, |ui| {
                    egui::ScrollArea::vertical()
                        .stick_to_bottom(true)
                        .max_height(150.0)
                        .show(ui, |ui| {
                            for line in &self.logs {
                                ui.label(
                                    RichText::new(line)
                                        .size(11.5)
                                        .monospace()
                                        .color(TEXT_MUTED),
                                );
                            }
                        });
                });
        });
    }
}

fn draw_chronosr_mark(painter: &egui::Painter, rect: Rect) {
    let w = rect.width();
    let h = rect.height();
    let l = rect.left();
    let t = rect.top();
    let cx = rect.center().x;
    let cy = rect.center().y;

    // Rounded obsidian tile
    painter.rect_filled(rect, CornerRadius::same(5), SURFACE_CARD);

    // Left off-white chevron
    let left_chev = [
        Pos2::new(l + w * 0.22, t + h * 0.22),
        Pos2::new(l + w * 0.44, cy),
        Pos2::new(l + w * 0.22, t + h * 0.78),
        Pos2::new(l + w * 0.34, t + h * 0.78),
        Pos2::new(l + w * 0.50, cy),
        Pos2::new(l + w * 0.34, t + h * 0.22),
    ];
    painter.add(Shape::convex_polygon(
        vec![left_chev[0], left_chev[5], left_chev[4], left_chev[1]],
        TEXT_PRIMARY,
        Stroke::NONE,
    ));
    painter.add(Shape::convex_polygon(
        vec![left_chev[1], left_chev[4], left_chev[3], left_chev[2]],
        TEXT_PRIMARY,
        Stroke::NONE,
    ));

    // Right electric cyan chevron
    painter.add(Shape::convex_polygon(
        vec![
            Pos2::new(l + w * 0.66, t + h * 0.22),
            Pos2::new(l + w * 0.78, t + h * 0.22),
            Pos2::new(l + w * 0.56, cy),
            Pos2::new(l + w * 0.50, cy),
        ],
        ACCENT_CYAN,
        Stroke::NONE,
    ));
    painter.add(Shape::convex_polygon(
        vec![
            Pos2::new(l + w * 0.50, cy),
            Pos2::new(l + w * 0.56, cy),
            Pos2::new(l + w * 0.78, t + h * 0.78),
            Pos2::new(l + w * 0.66, t + h * 0.78),
        ],
        ACCENT_CYAN,
        Stroke::NONE,
    ));

    // Center kinetic amber timing line
    painter.line_segment(
        [Pos2::new(cx, t + h * 0.14), Pos2::new(cx, t + h * 0.86)],
        Stroke::new(2.0, ACCENT_AMBER),
    );
}

fn draw_gpu_budget_bar(ui: &mut egui::Ui, prep: f64, flow: f64, warp: f64) {
    let total = prep + flow + warp;
    let max_scale = total.max(38.0);
    let desired = Vec2::new(ui.available_width().max(120.0), 26.0);
    let (rect, _) = ui.allocate_exact_size(desired, egui::Sense::hover());
    let painter = ui.painter();

    painter.rect_filled(rect, CornerRadius::same(4), BG_ABYSS);

    let mut x = rect.left();
    for (val, col) in [
        (prep, TEXT_MUTED),
        (flow, Color32::from_rgb(56, 152, 236)),
        (warp, ACCENT_CYAN),
    ] {
        let seg_w = ((val / max_scale) as f32 * rect.width()).max(0.0);
        if seg_w > 0.5 {
            let seg = Rect::from_min_max(Pos2::new(x, rect.top() + 3.0), Pos2::new((x + seg_w).min(rect.right()), rect.bottom() - 3.0));
            painter.rect_filled(seg, CornerRadius::same(2), col);
            x += seg_w;
        }
    }

    // 33.3 ms 60fps real-time budget line
    let budget_x = rect.left() + (33.3 / max_scale) as f32 * rect.width();
    painter.line_segment(
        [Pos2::new(budget_x, rect.top()), Pos2::new(budget_x, rect.bottom())],
        Stroke::new(2.0, ACCENT_AMBER),
    );
    painter.text(
        Pos2::new(rect.right() - 6.0, rect.center().y),
        egui::Align2::RIGHT_CENTER,
        format!("{total:.1} ms"),
        FontId::proportional(11.5),
        if total <= 33.3 { STATUS_GREEN } else { ACCENT_AMBER },
    );
}

fn surface_card(ui: &mut egui::Ui, add_contents: impl FnOnce(&mut egui::Ui)) {
    egui::Frame::new()
        .fill(SURFACE_CARD)
        .corner_radius(8.0)
        .inner_margin(Margin::same(14))
        .show(ui, add_contents);
}

fn section_heading(ui: &mut egui::Ui, title: &str, subtitle: &str) {
    ui.label(RichText::new(title).size(14.5).strong().color(TEXT_PRIMARY));
    ui.label(RichText::new(subtitle).size(11.5).color(TEXT_MUTED));
    ui.add_space(6.0);
}

fn mode_pill(ui: &mut egui::Ui, label: &str, selected: bool) -> egui::Response {
    let btn = egui::Button::new(
        RichText::new(label)
            .size(12.5)
            .strong()
            .color(if selected { BG_ABYSS } else { TEXT_PRIMARY }),
    )
    .fill(if selected { ACCENT_CYAN } else { SURFACE_CTRL })
    .min_size(Vec2::new(0.0, 28.0));
    ui.add(btn)
}

fn status_chip(ui: &mut egui::Ui, text: &str, fg: Color32, bg: Color32) {
    egui::Frame::new()
        .fill(bg)
        .corner_radius(4.0)
        .inner_margin(Margin::symmetric(8, 3))
        .show(ui, |ui| {
            ui.label(RichText::new(text).size(11.5).strong().color(fg));
        });
}

fn prof_row(ui: &mut egui::Ui, name: &str, val_ms: f64, warn_thresh: f64) {
    ui.label(RichText::new(name).size(12.0).color(TEXT_MUTED));
    let color = if val_ms <= warn_thresh {
        STATUS_GREEN
    } else if val_ms <= 33.3 {
        ACCENT_AMBER
    } else {
        STATUS_RED
    };
    ui.label(RichText::new(format!("{val_ms:.2} ms")).size(12.0).strong().color(color));
    ui.end_row();
}

fn open_containing_folder(path: &Path) {
    let dir = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(path);
    #[cfg(target_os = "macos")]
    let _ = Command::new("open").arg(dir).spawn();
    #[cfg(target_os = "windows")]
    let _ = Command::new("explorer").arg(dir).spawn();
    #[cfg(all(unix, not(target_os = "macos")))]
    let _ = Command::new("xdg-open").arg(dir).spawn();
}

fn open_web_studio() {
    let candidates = [
        PathBuf::from("web/index.html"),
        PathBuf::from("../web/index.html"),
    ];
    if let Some(p) = candidates.into_iter().find(|p| p.exists()) {
        let abs = std::fs::canonicalize(&p).unwrap_or(p);
        #[cfg(target_os = "macos")]
        let _ = Command::new("open").arg(&abs).spawn();
        #[cfg(target_os = "windows")]
        let _ = Command::new("cmd").args(["/C", "start", "", &abs.to_string_lossy()]).spawn();
        #[cfg(all(unix, not(target_os = "macos")))]
        let _ = Command::new("xdg-open").arg(&abs).spawn();
    }
}
