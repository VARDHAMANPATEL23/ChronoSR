#!/usr/bin/env python3
"""
Chunked, resumable RIFE CUDA (Colab/Linux) & Apple Metal MPS (macOS) frame interpolator for ChronoSR.

Optimizations vs naive RIFE scripts:
- Native yuv420p rawvideo pipes (zero CPU swscale RGB<->YUV conversion!).
- Batched GPU inference (--batch N) + trailing-frame GPU cache.
- Exact BT.709/BT.601 batched YUV420p <-> RGB conversion directly on GPU (CUDA / Apple Metal MPS).
- 3-thread async pipeline (Decoder thread -> GPU -> Encoder thread) overlapping I/O & HW encoding.
- Optional NVDEC (-hwaccel cuda) or Apple VideoToolbox (-hwaccel videotoolbox) decode & encode.
- Vectorized stride-4 + 64x64 tile frame_is_static directly on Y plane.
- Preserves input color tags (bt709/tv fallback), checks params.txt, checkpoints chunks to Drive.
"""

import argparse
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

# Enable CPU fallback for any PyTorch op missing an Apple Silicon MPS kernel.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
import torch.nn.functional as F

SRC_FPS = 30


def fmt_time(sec: float) -> str:
    s = max(0, int(sec))
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}"


def probe_video(path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,color_space,color_primaries,color_transfer,color_range:format=duration",
        "-of",
        "json",
        str(path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(res.stdout)
    stream = data["streams"][0]
    dur = float(data["format"]["duration"])

    def pick(key: str, default: str) -> str:
        val = (stream.get(key) or "").strip()
        return default if (not val or val == "unknown") else val

    return {
        "w": int(stream["width"]),
        "h": int(stream["height"]),
        "duration": dur,
        "color_space": pick("color_space", "bt709"),
        "color_primaries": pick("color_primaries", "bt709"),
        "color_trc": pick("color_transfer", "bt709"),
        "color_range": pick("color_range", "tv"),
    }


def check_or_write_params(args, work_dir: Path) -> None:
    st = args.input.stat()
    entries = [
        ("input", str(args.input.resolve())),
        ("input_size", str(st.st_size)),
        ("input_mtime", f"{st.st_mtime:.6f}"),
        ("model", str(Path(args.model).resolve())),
        ("encoder", args.encoder),
        ("fps", str(args.fps)),
        ("cq", str(args.cq)),
        ("crf", str(args.crf)),
        ("preset", args.preset),
        ("fp16", str(args.fp16).lower()),
        ("scale", str(args.scale)),
        ("chunk", str(args.chunk)),
        ("start", f"{args.start:.6f}"),
        ("limit", f"{args.limit:.6f}" if args.limit is not None else "none"),
    ]
    if args.encoder == "videotoolbox":
        entries.append(("vt_q", str(args.vt_q)))
    params_path = work_dir / "params.txt"
    if params_path.exists():
        existing = {}
        for line in params_path.read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                existing[k.strip()] = v.strip()
        diffs = []
        cur = dict(entries)
        for k, v in entries:
            if k not in existing:
                diffs.append(f"{k} (missing in existing, current: {v})")
            elif existing[k] != v:
                diffs.append(f"{k} (existing: {existing[k]}, current: {v})")
        for k, v in existing.items():
            if k not in cur:
                diffs.append(f"{k} (existing: {v}, unexpected)")
        if diffs:
            raise SystemExit(
                f"ERROR: work dir '{work_dir}' params mismatch ({'; '.join(diffs)}). "
                "Use a new --work dir or delete the old one."
            )
        return

    tmp = work_dir / f"params.txt.tmp.{os.getpid()}"
    tmp.write_text("".join(f"{k}={v}\n" for k, v in entries))
    tmp.replace(params_path)


def frame_is_static_y(a_yuv: np.ndarray, b_yuv: np.ndarray, w: int, h: int) -> bool:
    ya = a_yuv[: w * h].reshape(h, w)[::4, ::4].astype(np.int16)
    yb = b_yuv[: w * h].reshape(h, w)[::4, ::4].astype(np.int16)
    diff = np.abs(ya - yb)
    if float(diff.mean()) >= 0.25:
        return False
    # 64x64 full-res tiles = 16x16 blocks in stride-4 space
    th, tw = diff.shape
    th_trim = (th // 16) * 16
    tw_trim = (tw // 16) * 16
    if th_trim > 0 and tw_trim > 0:
        tiles = diff[:th_trim, :tw_trim].reshape(th_trim // 16, 16, tw_trim // 16, 16)
        if float(tiles.mean(axis=(1, 3)).max()) > 1.5:
            return False
    # Edge tiles if dimensions aren't divisible by 64
    if th_trim < th:
        for x0 in range(0, tw, 16):
            if float(diff[th_trim:, x0 : x0 + 16].mean()) > 1.5:
                return False
    if tw_trim < tw:
        for y0 in range(0, th_trim, 16):
            if float(diff[y0 : y0 + 16, tw_trim:].mean()) > 1.5:
                return False
    return True


def is_scene_cut_y(a_yuv: np.ndarray, b_yuv: np.ndarray, w: int, h: int) -> bool:
    ya = a_yuv[: w * h].reshape(h, w)[::8, ::8].astype(np.int16)
    yb = b_yuv[: w * h].reshape(h, w)[::8, ::8].astype(np.int16)
    diff = np.abs(ya - yb)
    return float((diff > 36).mean()) > 0.60 and float(diff.mean()) > 28.0


def _probe_mps_border_native(device: torch.device) -> bool:
    """Return True if F.grid_sample(..., padding_mode='border') runs natively on MPS without CPU fallback."""
    try:
        x = torch.zeros((2, 4, 270, 480), device=device, dtype=torch.float16)
        g = torch.zeros((2, 270, 480, 2), device=device, dtype=torch.float16)
        for _ in range(3):
            F.grid_sample(x, g, mode="bilinear", padding_mode="zeros", align_corners=True)
            F.grid_sample(x, g, mode="bilinear", padding_mode="border", align_corners=True)
        torch.mps.synchronize()

        t0 = time.monotonic()
        for _ in range(15):
            F.grid_sample(x, g, mode="bilinear", padding_mode="zeros", align_corners=True)
        torch.mps.synchronize()
        t_zeros = max(1e-6, time.monotonic() - t0)

        t0 = time.monotonic()
        for _ in range(15):
            F.grid_sample(x, g, mode="bilinear", padding_mode="border", align_corners=True)
        torch.mps.synchronize()
        t_border = time.monotonic() - t0

        return t_border <= t_zeros * 2.5
    except Exception:
        return False


def _make_mps_safe_warp(border_native: bool):
    """Wrap RIFE's warp grid_sample for Apple MPS (contiguous grid, matching dtype, no CPU fallback)."""
    grid_cache: dict[tuple[str, tuple[int, ...], torch.dtype], torch.Tensor] = {}
    pad_mode = "border" if border_native else "zeros"

    def mps_warp(ten_input: torch.Tensor, ten_flow: torch.Tensor) -> torch.Tensor:
        key = (str(ten_flow.device), tuple(ten_flow.shape), ten_flow.dtype)
        grid = grid_cache.get(key)
        if grid is None:
            b, _, h, w = ten_flow.shape
            ten_h = (
                torch.linspace(-1.0, 1.0, w, device=ten_flow.device, dtype=torch.float32)
                .view(1, 1, 1, w)
                .expand(b, -1, h, -1)
            )
            ten_v = (
                torch.linspace(-1.0, 1.0, h, device=ten_flow.device, dtype=torch.float32)
                .view(1, 1, h, 1)
                .expand(b, -1, -1, w)
            )
            grid = torch.cat([ten_h, ten_v], dim=1).to(ten_flow.dtype).contiguous()
            grid_cache[key] = grid

        norm_flow = torch.cat(
            [
                ten_flow[:, 0:1] / ((ten_input.shape[3] - 1.0) / 2.0),
                ten_flow[:, 1:2] / ((ten_input.shape[2] - 1.0) / 2.0),
            ],
            dim=1,
        )
        samp_grid = (grid + norm_flow).permute(0, 2, 3, 1)
        if not border_native:
            samp_grid = samp_grid.clamp(-1.0, 1.0)
        samp_grid = samp_grid.contiguous()
        return F.grid_sample(
            ten_input.to(samp_grid.dtype),
            samp_grid,
            mode="bilinear",
            padding_mode=pad_mode,
            align_corners=True,
        ).to(ten_input.dtype)

    return mps_warp


def load_rife_model(
    rife_repo: Path,
    model_dir: Path,
    device: torch.device,
    mps_border_native: bool = True,
):
    sys.path.insert(0, str(rife_repo))
    sys.path.insert(0, str(model_dir))
    for pkg_name in ("train_log", "arch"):
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(model_dir)]
        sys.modules[pkg_name] = pkg

    safe_warp = _make_mps_safe_warp(mps_border_native) if device.type == "mps" else None
    if safe_warp is not None:
        import model.warplayer as warplayer_mod  # type: ignore

        warplayer_mod.warp = safe_warp

    import RIFE_HDv3 as rife_mod  # type: ignore

    # Practical-RIFE hardcodes cuda/cpu at import time; point both modules to target device (incl. mps).
    rife_mod.device = device
    for mod_name in ("IFNet_HDv3", "arch.IFNet_HDv3", "train_log.IFNet_HDv3"):
        m = sys.modules.get(mod_name)
        if m is not None:
            setattr(m, "device", device)

    if safe_warp is not None:
        for mod_name in (
            "model.warplayer",
            "IFNet_HDv3",
            "arch.IFNet_HDv3",
            "train_log.IFNet_HDv3",
            "RIFE_HDv3",
        ):
            m = sys.modules.get(mod_name)
            if m is not None and hasattr(m, "warp"):
                setattr(m, "warp", safe_warp)
        rife_mod.warp = safe_warp

    rife_model = rife_mod.Model()
    if not hasattr(rife_model, "version"):
        rife_model.version = 0
    rife_model.load_model(str(model_dir), -1)
    rife_model.eval()
    rife_model.flownet.to(device)
    return rife_model


class YuvRgbGpu:
    """Fast batched GPU BT.709/BT.601 YUV420p <-> RGB tensor converter."""

    def __init__(
        self,
        w: int,
        h: int,
        color_space: str,
        color_range: str,
        device: torch.device,
        rgb_dtype: torch.dtype = torch.float32,
    ):
        self.w = w
        self.h = h
        self.y_bytes = w * h
        self.uv_bytes = (w // 2) * (h // 2)
        self.frame_bytes = self.y_bytes + 2 * self.uv_bytes
        self.device = device
        self.rgb_dtype = rgb_dtype
        self.is_tv = color_range != "pc"
        if "709" in color_space:
            self.kr, self.kb = 0.2126, 0.0722
        else:
            self.kr, self.kb = 0.299, 0.114
        self.kg = 1.0 - self.kr - self.kb
        self.y_off = 16.0 if self.is_tv else 0.0
        self.y_scale = 219.0 if self.is_tv else 255.0
        self.uv_scale = 224.0 if self.is_tv else 255.0
        self.c_rv = 2.0 * (1.0 - self.kr)
        self.c_bu = 2.0 * (1.0 - self.kb)
        self.c_gu = (self.kb * self.c_bu) / self.kg
        self.c_gv = (self.kr * self.c_rv) / self.kg
        self._pin_buf: torch.Tensor | None = None

    def _get_pin_buf(self, n: int) -> torch.Tensor:
        if self._pin_buf is None or self._pin_buf.shape[0] < n:
            self._pin_buf = torch.empty(
                (n, self.frame_bytes),
                dtype=torch.uint8,
                pin_memory=(self.device.type == "cuda"),
            )
        return self._pin_buf[:n]

    def yuv_batch_to_rgb(
        self,
        frames_bytes: list[bytes],
        pad: tuple[int, int, int, int],
    ) -> torch.Tensor:
        n = len(frames_bytes)
        pin = self._get_pin_buf(n)
        pin_np = pin.numpy()
        for idx, b in enumerate(frames_bytes):
            pin_np[idx] = np.frombuffer(b, dtype=np.uint8)

        raw = pin.to(self.device, non_blocking=True)
        y = raw[:, : self.y_bytes].view(n, 1, self.h, self.w).float()
        u = (
            raw[:, self.y_bytes : self.y_bytes + self.uv_bytes]
            .view(n, 1, self.h // 2, self.w // 2)
            .float()
        )
        v = (
            raw[:, self.y_bytes + self.uv_bytes :]
            .view(n, 1, self.h // 2, self.w // 2)
            .float()
        )

        uv = F.interpolate(
            torch.cat([u, v], dim=1),
            size=(self.h, self.w),
            mode="bilinear",
            align_corners=False,
        )
        yp = (y - self.y_off) / self.y_scale
        up = (uv[:, 0:1] - 128.0) / self.uv_scale
        vp = (uv[:, 1:2] - 128.0) / self.uv_scale

        r = yp + self.c_rv * vp
        g = yp - self.c_gu * up - self.c_gv * vp
        b = yp + self.c_bu * up
        rgb = torch.cat([r, g, b], dim=1).clamp_(0.0, 1.0)
        if self.rgb_dtype != rgb.dtype:
            rgb = rgb.to(self.rgb_dtype)
        return F.pad(rgb, pad)

    def rgb_batch_to_yuv_bytes(self, rgb: torch.Tensor) -> list[bytes]:
        m = rgb.shape[0]
        crop = rgb[:, :, : self.h, : self.w].float().clamp_(0.0, 1.0)
        r = crop[:, 0:1]
        g = crop[:, 1:2]
        b = crop[:, 2:3]

        y01 = self.kr * r + self.kg * g + self.kb * b
        u01 = (-self.kr * r - self.kg * g + (1.0 - self.kb) * b) / self.c_bu
        v01 = ((1.0 - self.kr) * r - self.kg * g - self.kb * b) / self.c_rv

        y_u8 = (
            (self.y_off + self.y_scale * y01 + 0.5)
            .clamp_(0.0, 255.0)
            .to(torch.uint8)
            .reshape(m, -1)
        )
        uv01 = F.avg_pool2d(torch.cat([u01, v01], dim=1), kernel_size=2, stride=2)
        uv_u8 = (128.0 + self.uv_scale * uv01 + 0.5).clamp_(0.0, 255.0).to(torch.uint8)
        u_flat = uv_u8[:, 0].reshape(m, -1)
        v_flat = uv_u8[:, 1].reshape(m, -1)
        packed = torch.cat([y_u8, u_flat, v_flat], dim=1)
        arr = packed.cpu().numpy()
        return [arr[idx].tobytes() for idx in range(m)]


def check_hwdec(input_path: Path, hwaccel: str) -> bool:
    res = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-hwaccel",
            hwaccel,
            "-t",
            "0.2",
            "-i",
            str(input_path),
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
    )
    return res.returncode == 0


def check_encoder_avail(codec: str) -> bool:
    res = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=256x256:d=0.1",
            "-c:v",
            codec,
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
    )
    return res.returncode == 0


def probe_mps_fp16(device: torch.device) -> bool:
    try:
        x = torch.zeros((1, 1, 4, 4), device=device, dtype=torch.float32)
        with torch.amp.autocast("mps", dtype=torch.float16):
            _ = (x + 1.0).sum()
        return True
    except Exception:
        return False


def enable_direct_fp16(rife_model, device: torch.device, scale: float) -> bool:
    """Try running flownet weights natively in float16 (faster than autocast on Apple MPS)."""
    try:
        rife_model.flownet.half()
        z0 = torch.zeros((1, 3, 128, 128), device=device, dtype=torch.float16)
        z1 = torch.zeros((1, 3, 128, 128), device=device, dtype=torch.float16)
        with torch.inference_mode():
            out = rife_model.inference(z0, z1, 0.5, scale)
        if not bool(torch.isfinite(out).all()):
            raise RuntimeError("non-finite fp16 probe")
        return True
    except Exception:
        rife_model.flownet.float()
        return False


def process_chunk(
    args,
    info: dict,
    rife_model,
    conv: YuvRgbGpu,
    device: torch.device,
    hwdec_mode: str | None,
    use_fp16: bool,
    direct_fp16: bool,
    c_start: float,
    c_len: float,
    part_path: Path,
    batch_state: list[int],
) -> dict:
    w, h = info["w"], info["h"]
    frame_bytes = (w * h * 3) // 2
    n_total_out = int(round(c_len * args.fps))
    n_src_frames = ((max(n_total_out - 1, 0)) * SRC_FPS) // args.fps + 2

    cs = info["color_space"]
    cp = info["color_primaries"]
    ct = info["color_trc"]
    cr = info["color_range"]

    dec_cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if hwdec_mode is not None:
        dec_cmd += ["-hwaccel", hwdec_mode]
    dec_cmd += [
        "-ss",
        f"{c_start:.6f}",
        "-t",
        f"{c_len + 0.25:.6f}",
        "-i",
        str(args.input),
        "-an",
        "-vf",
        f"fps={SRC_FPS},format=yuv420p",
        "-frames:v",
        str(n_src_frames),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-",
    ]
    color_args = [
        "-colorspace",
        cs,
        "-color_primaries",
        cp,
        "-color_trc",
        ct,
        "-color_range",
        cr,
    ]
    enc_cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "yuv420p",
        "-s",
        f"{w}x{h}",
        "-framerate",
        str(args.fps),
        *color_args,
        "-i",
        "-",
    ]
    if args.encoder == "nvenc":
        enc_cmd += [
            "-c:v",
            "h264_nvenc",
            "-preset",
            args.preset,
            "-rc",
            "vbr",
            "-cq",
            str(args.cq),
            "-b:v",
            "0",
        ]
    elif args.encoder == "videotoolbox":
        enc_cmd += [
            "-c:v",
            "h264_videotoolbox",
            "-q:v",
            str(args.vt_q),
        ]
    else:
        enc_cmd += [
            "-c:v",
            "libx264",
            "-preset",
            args.preset,
            "-crf",
            str(args.crf),
        ]
    enc_cmd += ["-pix_fmt", "yuv420p", *color_args, str(part_path)]

    dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, bufsize=1 << 22)
    enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, bufsize=1 << 22)

    dec_q: queue.Queue[bytes | None] = queue.Queue(maxsize=64)
    enc_q: queue.Queue[bytes | None] = queue.Queue(maxsize=96)
    enc_err: list[Exception] = []

    def dec_worker():
        try:
            while True:
                buf = dec.stdout.read(frame_bytes)
                if not buf or len(buf) < frame_bytes:
                    dec_q.put(None)
                    break
                dec_q.put(buf)
        except Exception:
            dec_q.put(None)

    def enc_worker():
        try:
            while True:
                item = enc_q.get()
                if item is None:
                    break
                enc.stdin.write(item)
        except Exception as e:
            enc_err.append(e)

    t_dec = threading.Thread(target=dec_worker, daemon=True)
    t_enc = threading.Thread(target=enc_worker, daemon=True)
    t_dec.start()
    t_enc.start()

    tmp = max(64, int(round(64 / args.scale)))
    ph = ((h - 1) // tmp + 1) * tmp
    pw = ((w - 1) // tmp + 1) * tmp
    pad = (0, pw - w, 0, ph - h)

    t_dec_wait = 0.0
    t_gpu = 0.0
    t_enc_wait = 0.0

    def pull_dec() -> tuple[bytes, np.ndarray] | None:
        nonlocal t_dec_wait
        tw0 = time.monotonic()
        b = dec_q.get()
        t_dec_wait += time.monotonic() - tw0
        if b is None:
            return None
        return b, np.frombuffer(b, dtype=np.uint8)

    cached_b_ref: bytes | None = None
    cached_tensor: torch.Tensor | None = None
    slots: list[tuple] = []
    rife_jobs: list[tuple[bytes, bytes, float]] = []

    def run_rife_sub(
        i0: torch.Tensor, i1: torch.Tensor, ts: list[float]
    ) -> list[bytes]:
        if all(x == ts[0] for x in ts):
            t_arg = ts[0]
        else:
            t_arg = torch.tensor(
                ts, device=device, dtype=i0.dtype if direct_fp16 else torch.float32
            ).view(len(ts), 1, 1, 1)
        if direct_fp16:
            mid = rife_model.inference(i0, i1, t_arg, args.scale)
        elif use_fp16:
            with torch.amp.autocast(device.type, dtype=torch.float16):
                mid = rife_model.inference(i0, i1, t_arg, args.scale)
        else:
            mid = rife_model.inference(i0, i1, t_arg, args.scale)
        return conv.rgb_batch_to_yuv_bytes(mid)

    def flush_batch() -> None:
        nonlocal cached_b_ref, cached_tensor, t_gpu, t_enc_wait
        if not slots:
            return

        rife_out_bytes: list[bytes] = []
        if rife_jobs:
            tg0 = time.monotonic()
            live_map: dict[int, torch.Tensor] = {}
            if cached_b_ref is not None and cached_tensor is not None:
                live_map[id(cached_b_ref)] = cached_tensor

            missing_bytes: list[bytes] = []
            missing_ids: dict[int, int] = {}
            for pb, nb, _ in rife_jobs:
                for b in (pb, nb):
                    bid = id(b)
                    if bid not in live_map and bid not in missing_ids:
                        missing_ids[bid] = len(missing_bytes)
                        missing_bytes.append(b)

            if missing_bytes:
                up_rgb = conv.yuv_batch_to_rgb(missing_bytes, pad)
                for bid, idx in missing_ids.items():
                    live_map[bid] = up_rgb[idx : idx + 1]

            last_nb = rife_jobs[-1][1]
            cached_b_ref = last_nb
            cached_tensor = live_map[id(last_nb)]

            pos = 0
            while pos < len(rife_jobs):
                cur_b = min(batch_state[0], len(rife_jobs) - pos)
                sub = rife_jobs[pos : pos + cur_b]
                i0 = torch.cat([live_map[id(pb)] for pb, _, _ in sub], dim=0)
                i1 = torch.cat([live_map[id(nb)] for _, nb, _ in sub], dim=0)
                ts = [t_val for _, _, t_val in sub]
                try:
                    rife_out_bytes.extend(run_rife_sub(i0, i1, ts))
                    pos += cur_b
                except (torch.OutOfMemoryError, RuntimeError) as exc:
                    if not isinstance(exc, torch.OutOfMemoryError) and "out of memory" not in str(exc).lower():
                        raise
                    del i0, i1
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    elif device.type == "mps" and hasattr(torch, "mps"):
                        torch.mps.empty_cache()
                    if cur_b <= 1:
                        raise
                    batch_state[0] = max(1, cur_b // 2)
                    print(
                        f"{device.type.upper()} OOM at batch={cur_b}, falling back to --batch {batch_state[0]}",
                        flush=True,
                    )
            t_gpu += time.monotonic() - tg0

        te0 = time.monotonic()
        for item in slots:
            if enc_err:
                raise enc_err[0]
            if item[0] == "raw":
                enc_q.put(item[1])
            else:
                enc_q.put(rife_out_bytes[item[1]])
        t_enc_wait += time.monotonic() - te0

        slots.clear()
        rife_jobs.clear()

    try:
        first = pull_dec()
        if first is None:
            raise RuntimeError("decoder produced no frames")
        prev_b, prev_arr = first
        nxt_item = pull_dec()

        cur_src_idx = 0
        pair_static = None
        pair_cut = None

        with torch.inference_mode():
            for k in range(n_total_out):
                if enc_err:
                    raise enc_err[0]
                target_src = (k * SRC_FPS) // args.fps
                while cur_src_idx < target_src:
                    if nxt_item is not None:
                        prev_b, prev_arr = nxt_item
                        nxt_item = pull_dec()
                    pair_static = None
                    pair_cut = None
                    cur_src_idx += 1

                num = (k * SRC_FPS) % args.fps
                if num == 0 or nxt_item is None:
                    slots.append(("raw", prev_b))
                else:
                    nxt_b, nxt_arr = nxt_item
                    if pair_static is None:
                        pair_static = frame_is_static_y(prev_arr, nxt_arr, w, h)
                    if pair_static:
                        slots.append(("raw", prev_b))
                    else:
                        if pair_cut is None:
                            pair_cut = is_scene_cut_y(prev_arr, nxt_arr, w, h)
                        if pair_cut:
                            slots.append(("raw", prev_b))
                        else:
                            t_val = float(num) / float(args.fps)
                            rife_idx = len(rife_jobs)
                            rife_jobs.append((prev_b, nxt_b, t_val))
                            slots.append(("rife", rife_idx))

                if len(rife_jobs) >= batch_state[0] or (
                    not rife_jobs and len(slots) >= 24
                ):
                    flush_batch()

            flush_batch()

        te0 = time.monotonic()
        enc_q.put(None)
        t_enc.join()
        t_enc_wait += time.monotonic() - te0
        if enc_err:
            raise enc_err[0]

        enc.stdin.close()
        enc_rc = enc.wait()
        dec.kill()
        dec.wait()
        t_dec.join(timeout=2)
        if enc_rc != 0:
            raise RuntimeError(f"encoder exited with {enc_rc}")
        return {"dec_wait": t_dec_wait, "gpu": t_gpu, "enc_wait": t_enc_wait}
    except Exception:
        enc_q.put(None)
        try:
            enc.kill()
        except Exception:
            pass
        try:
            dec.kill()
        except Exception:
            pass
        enc.wait()
        dec.wait()
        raise


def _default_paths() -> tuple[Path, Path, Path]:
    repo_root = Path(__file__).resolve().parent.parent
    colab_repo = Path("/content/Practical-RIFE")
    if colab_repo.exists():
        return colab_repo, colab_repo / "train_log", Path("/content/rife_work")
    local_repo = repo_root / "Practical-RIFE"
    for cand in (
        repo_root / "models" / "rife_v46",
        repo_root / "models" / "rife_v425",
        local_repo / "train_log",
    ):
        if cand.exists():
            default_model = cand
            break
    else:
        default_model = repo_root / "models" / "rife_v46"
    return local_repo, default_model, Path("rife_work")


def main() -> None:
    def_repo, def_model, def_work = _default_paths()
    ap = argparse.ArgumentParser(
        description="Chunked resumable RIFE runner (CUDA & Apple Metal MPS) for ChronoSR"
    )
    ap.add_argument("-i", "--input", type=Path, required=True)
    ap.add_argument("-o", "--output", type=Path, default=None)
    ap.add_argument("--audio", type=Path, default=None)
    ap.add_argument("--work", type=Path, default=def_work)
    ap.add_argument(
        "--drive-chunks",
        type=Path,
        default=None,
        help="Optional Drive dir to checkpoint chunks",
    )
    ap.add_argument("--rife-repo", type=Path, default=def_repo)
    ap.add_argument("--model", type=Path, default=def_model)
    ap.add_argument(
        "--encoder",
        choices=["auto", "nvenc", "videotoolbox", "x264"],
        default="auto",
    )
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--chunk", type=int, default=60)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--cq", type=int, default=18)
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--vt-q", type=int, default=68, help="VideoToolbox -q:v (1..100, higher=better)")
    ap.add_argument("--preset", type=str, default=None)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--fp16", action="store_true", default=True)
    ap.add_argument("--no-fp16", dest="fp16", action="store_false")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--limit", type=float, default=None)
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()

    if args.output is None:
        args.output = args.input.with_name(f"{args.input.stem}_{args.fps}fps_rife.mp4")
    if args.audio is None:
        args.audio = args.input

    if args.encoder == "auto":
        if torch.cuda.is_available() and check_encoder_avail("h264_nvenc"):
            args.encoder = "nvenc"
        elif sys.platform == "darwin" and check_encoder_avail("h264_videotoolbox"):
            args.encoder = "videotoolbox"
        else:
            args.encoder = "x264"
    if args.preset is None:
        args.preset = "p5" if args.encoder == "nvenc" else "veryfast"

    info = probe_video(args.input)
    dur = info["duration"]
    total = (
        min(dur - args.start, args.limit)
        if args.limit is not None
        else (dur - args.start)
    )
    if total <= 0:
        raise SystemExit(f"Invalid range: start={args.start}, dur={dur}")

    if not args.output.parent.exists():
        raise SystemExit(f"Output directory does not exist: {args.output.parent}")
    args.work.mkdir(parents=True, exist_ok=True)
    if args.drive_chunks is not None:
        args.drive_chunks.mkdir(parents=True, exist_ok=True)
        drive_params = args.drive_chunks / "params.txt"
        local_params = args.work / "params.txt"
        if drive_params.exists() and not local_params.exists():
            shutil.copy2(drive_params, local_params)

    check_or_write_params(args, args.work)
    if args.drive_chunks is not None:
        drive_params = args.drive_chunks / "params.txt"
        if not drive_params.exists():
            shutil.copy2(args.work / "params.txt", drive_params)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cudnn.enabled = True
        torch.backends.cudnn.benchmark = True
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    mps_border_native = True
    if device.type == "cuda":
        hwdec_mode = "cuda" if check_hwdec(args.input, "cuda") else None
        use_fp16 = bool(args.fp16)
        gpu_label = torch.cuda.get_device_name(0)
    elif device.type == "mps":
        hwdec_mode = (
            "videotoolbox"
            if sys.platform == "darwin" and check_hwdec(args.input, "videotoolbox")
            else None
        )
        mps_border_native = _probe_mps_border_native(device)
        use_fp16 = bool(args.fp16 and probe_mps_fp16(device))
        if args.fp16 and not use_fp16:
            print("warning: PyTorch MPS float16 autocast unavailable; using FP32", flush=True)
        gpu_label = "Apple Metal (MPS)"
    else:
        hwdec_mode = None
        use_fp16 = False
        gpu_label = "CPU"

    rife_model = load_rife_model(
        args.rife_repo, args.model, device, mps_border_native=mps_border_native
    )
    direct_fp16 = bool(
        use_fp16 and device.type == "mps" and enable_direct_fp16(rife_model, device, args.scale)
    )
    rgb_dtype = torch.float16 if direct_fp16 else torch.float32
    conv = YuvRgbGpu(
        info["w"],
        info["h"],
        info["color_space"],
        info["color_range"],
        device,
        rgb_dtype=rgb_dtype,
    )

    batch_state = [max(1, args.batch)]
    enc_label = (
        f"videotoolbox(q={args.vt_q})"
        if args.encoder == "videotoolbox"
        else f"{args.encoder}({args.preset})"
    )
    mps_info = (
        f" mps_warp={'border' if mps_border_native else 'clamp-zeros'} direct_fp16={direct_fp16}"
        if device.type == "mps"
        else ""
    )
    print(
        f"GPU={gpu_label} hwdec={hwdec_mode or 'cpu'} scale={args.scale} fp16={use_fp16}{mps_info} "
        f"batch={batch_state[0]} input={args.input} ({info['w']}x{info['h']}, {fmt_time(total)}) "
        f"-> {args.fps}fps enc={enc_label}",
        flush=True,
    )

    n_chunks = max(1, math.ceil(total / args.chunk))
    t0 = time.monotonic()
    worked = 0
    for i in range(n_chunks):
        c_start = args.start + i * args.chunk
        c_len = min(float(args.chunk), args.start + total - c_start)
        fin = args.work / f"chunk_{i:05d}.mp4"
        part = args.work / f"chunk_{i:05d}.part.mp4"
        drive_fin = (
            (args.drive_chunks / fin.name) if args.drive_chunks is not None else None
        )

        if not fin.exists() and drive_fin is not None and drive_fin.exists():
            shutil.copy2(drive_fin, fin)

        if fin.exists():
            print(
                f"[{fmt_time(time.monotonic() - t0)}] chunk {i + 1:>4}/{n_chunks} already done, skipped",
                flush=True,
            )
            continue

        ct0 = time.monotonic()
        prof = process_chunk(
            args,
            info,
            rife_model,
            conv,
            device,
            hwdec_mode,
            use_fp16,
            direct_fp16,
            c_start,
            c_len,
            part,
            batch_state,
        )
        part.replace(fin)
        td0 = time.monotonic()
        if drive_fin is not None:
            tmp_d = args.drive_chunks / f"{fin.name}.tmp"
            shutil.copy2(fin, tmp_d)
            tmp_d.replace(drive_fin)
        tdrive = time.monotonic() - td0

        worked += 1
        dt = time.monotonic() - ct0
        el = time.monotonic() - t0
        eta = (el / max(1, worked)) * (n_chunks - (i + 1))
        print(
            f"[{fmt_time(el)}] chunk {i + 1:>4}/{n_chunks} done in {dt:6.1f}s "
            f"({c_len / dt:.2f}x rt | gpu={prof['gpu']:.1f}s dec_w={prof['dec_wait']:.1f}s "
            f"enc_w={prof['enc_wait']:.1f}s drv={tdrive:.1f}s) | {100.0 * (i + 1) / n_chunks:5.1f}% | ETA {fmt_time(eta)}",
            flush=True,
        )

    list_file = args.work / "list.txt"
    with list_file.open("w") as f:
        for i in range(n_chunks):
            p = (args.work / f"chunk_{i:05d}.mp4").resolve()
            f.write(f"file '{p}'\n")

    join_cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-nostdin",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_file),
    ]
    if args.start > 0 or args.limit is not None:
        join_cmd += ["-ss", f"{args.start:.6f}", "-t", f"{total:.6f}"]
    join_cmd += [
        "-i",
        str(args.audio),
        "-map",
        "0:v",
        "-map",
        "1:a?",
        "-c",
        "copy",
        "-shortest",
        str(args.output),
    ]
    print(
        f"[{fmt_time(time.monotonic() - t0)}] joining {n_chunks} chunks -> {args.output}",
        flush=True,
    )
    subprocess.run(join_cmd, check=True)

    if not args.keep:
        shutil.rmtree(args.work, ignore_errors=True)
    print(f"[{fmt_time(time.monotonic() - t0)}] DONE -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
