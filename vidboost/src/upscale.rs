//! Super-resolution & temporal accumulation kernels (`none`, `sgsr`, `fsr1`, `tsr`)
//! shared by the v2.5 CLI/GPU configuration (`UpscaleMode`) and CPU fallback (`CpuTsrHistory`).

use rayon::prelude::*;

use crate::interp::{eval_flow_and_weight, sample_flow_l0, Frame, MotionField};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum UpscaleMode {
    None,
    Sgsr,
    Fsr1,
    Tsr,
}

impl UpscaleMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_ascii_lowercase().as_str() {
            "none" | "off" => Some(Self::None),
            "sgsr" => Some(Self::Sgsr),
            "fsr1" | "fsr" => Some(Self::Fsr1),
            "tsr" => Some(Self::Tsr),
            _ => None,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Sgsr => "sgsr",
            Self::Fsr1 => "fsr1",
            Self::Tsr => "tsr",
        }
    }

    pub fn as_u32(&self) -> u32 {
        match self {
            Self::None => 0,
            Self::Sgsr => 1,
            Self::Fsr1 => 2,
            Self::Tsr => 3,
        }
    }
}

pub struct CpuTsrHistory {
    pub y: Vec<f32>,
    pub uv: Vec<(f32, f32)>,
    pub w: usize,
    pub h: usize,
    pub valid: bool,
}

impl CpuTsrHistory {
    pub fn new(ow: usize, oh: usize) -> Self {
        Self {
            y: vec![0.0; ow * oh],
            uv: vec![(128.0, 128.0); (ow / 2) * (oh / 2)],
            w: ow,
            h: oh,
            valid: false,
        }
    }
}

#[inline]
fn lanczos2_tap(ox: f32, oy: f32, dir_x: f32, dir_y: f32, stretch: f32, lob: f32, clp: f32) -> f32 {
    let rotx = ox * dir_x + oy * dir_y;
    let roty = -ox * dir_y + oy * dir_x;
    let sx = rotx * stretch;
    let d2 = (sx * sx + roty * roty).min(clp);
    let wb = 0.4 * d2 - 1.0;
    let wa = lob * d2 - 1.0;
    (1.5625 * wb * wb - 0.5625) * wa * wa
}

/// 12-tap edge-directed spatial sample (used for SGSR and FSR1 EASU CPU fallback).
#[inline]
pub(crate) fn sample_edge_12tap<F>(
    sample_fn: &F,
    px: f32,
    py: f32,
    sharpness: f32,
    apply_ring_sharpen: bool,
) -> f32
where
    F: Fn(f32, f32) -> f32,
{
    let fx0 = px.floor();
    let fy0 = py.floor();
    let ox = px - fx0;
    let oy = py - fy0;

    let b = sample_fn(fx0, fy0 - 1.0);
    let c = sample_fn(fx0 + 1.0, fy0 - 1.0);
    let e = sample_fn(fx0 - 1.0, fy0);
    let f = sample_fn(fx0, fy0);
    let g = sample_fn(fx0 + 1.0, fy0);
    let h = sample_fn(fx0 + 2.0, fy0);
    let i = sample_fn(fx0 - 1.0, fy0 + 1.0);
    let j = sample_fn(fx0, fy0 + 1.0);
    let k = sample_fn(fx0 + 1.0, fy0 + 1.0);
    let l = sample_fn(fx0 + 2.0, fy0 + 1.0);
    let n = sample_fn(fx0, fy0 + 2.0);
    let o = sample_fn(fx0 + 1.0, fy0 + 2.0);

    let dx = ((g - e) * (1.0 - ox) + (h - f) * ox) * (1.0 - oy)
        + ((k - i) * (1.0 - ox) + (l - j) * ox) * oy;
    let dy = ((j - b) * (1.0 - ox) + (k - c) * ox) * (1.0 - oy)
        + ((n - f) * (1.0 - ox) + (o - g) * ox) * oy;

    let d_len2 = dx * dx + dy * dy;
    let (dir_x, dir_y, aniso) = if d_len2 > 1e-4 {
        let inv_l = 1.0 / d_len2.sqrt();
        let g_max = dx.abs().max(dy.abs());
        let g_sum = dx.abs() + dy.abs() + 1e-4;
        (dx * inv_l, dy * inv_l, ((g_max / g_sum - 0.5) * 2.0).clamp(0.0, 1.0))
    } else {
        (1.0, 0.0, 0.0)
    };
    let stretch = 1.0 / (1.0 + aniso * 0.75);
    let lob = 0.5 - 0.29 * aniso;
    let clp = 1.0 / lob;

    let taps = [
        (0.0 - ox, -1.0 - oy, b),
        (1.0 - ox, -1.0 - oy, c),
        (-1.0 - ox, 0.0 - oy, e),
        (0.0 - ox, 0.0 - oy, f),
        (1.0 - ox, 0.0 - oy, g),
        (2.0 - ox, 0.0 - oy, h),
        (-1.0 - ox, 1.0 - oy, i),
        (0.0 - ox, 1.0 - oy, j),
        (1.0 - ox, 1.0 - oy, k),
        (2.0 - ox, 1.0 - oy, l),
        (0.0 - ox, 2.0 - oy, n),
        (1.0 - ox, 2.0 - oy, o),
    ];
    let mut acc = 0.0f32;
    let mut wsum = 0.0f32;
    for &(tx, ty, val) in &taps {
        let w = lanczos2_tap(tx, ty, dir_x, dir_y, stretch, lob, clp);
        acc += val * w;
        wsum += w;
    }
    let min4 = f.min(g.min(j.min(k)));
    let max4 = f.max(g.max(j.max(k)));
    let base = (acc / wsum.max(1e-4)).clamp(min4, max4);

    if apply_ring_sharpen && sharpness > 0.0 {
        let ring_avg = (f + g + j + k) * 0.25;
        (base + sharpness * 0.65 * (base - ring_avg)).clamp(min4, max4)
    } else {
        base
    }
}

#[inline]
pub fn yuv_to_ycocg(y: f32, u: f32, v: f32) -> (f32, f32, f32) {
    let yn = y / 255.0;
    let cb = u / 255.0 - 0.5;
    let cr = v / 255.0 - 0.5;
    let r = yn + 1.402 * cr;
    let g = yn - 0.344136 * cb - 0.714136 * cr;
    let b = yn + 1.772 * cb;
    let co = r - b;
    let tmp = b + co * 0.5;
    let cg = g - tmp;
    let yy = tmp + cg * 0.5;
    (yy, co, cg)
}

#[inline]
pub fn ycocg_to_yuv(yy: f32, co: f32, cg: f32) -> (f32, f32, f32) {
    let tmp = yy - cg * 0.5;
    let g = cg + tmp;
    let b = tmp - co * 0.5;
    let r = b + co;
    let y = (0.299 * r + 0.587 * g + 0.114 * b) * 255.0;
    let u = (-0.168736 * r - 0.331264 * g + 0.5 * b + 0.5) * 255.0;
    let v = (0.5 * r - 0.418688 * g - 0.081312 * b + 0.5) * 255.0;
    (y.clamp(0.0, 255.0), u.clamp(0.0, 255.0), v.clamp(0.0, 255.0))
}

#[inline]
fn rcas_luma(c: f32, n: f32, s: f32, w: f32, e: f32, sharpness: f32) -> f32 {
    if sharpness <= 0.0 {
        return c;
    }
    let cn = c / 255.0;
    let nn = n / 255.0;
    let sn = s / 255.0;
    let wn = w / 255.0;
    let en = e / 255.0;
    let mx4 = nn.max(sn.max(wn.max(en)));
    let mn4 = nn.min(sn.min(wn.min(en)));
    let hit_min = mn4.min(cn) / (4.0 * mx4).max(1e-4);
    let hit_max = (1.0 - mx4.max(cn)) / (4.0 * mn4 - 4.0).min(-1e-4);
    let lobe = (-0.1875f32).max(hit_min.min(hit_max)).min(0.0) * sharpness.clamp(0.0, 1.0);
    (((cn + lobe * (nn + sn + wn + en)) / (1.0 + 4.0 * lobe)) * 255.0).clamp(0.0, 255.0)
}

#[inline]
fn sample_hist_bilinear(p: &[f32], w: usize, h: usize, sx: f32, sy: f32) -> f32 {
    let cx = sx.clamp(0.0, (w - 1) as f32);
    let cy = sy.clamp(0.0, (h - 1) as f32);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = cx - x0 as f32;
    let fy = cy - y0 as f32;
    let top = p[y0 * w + x0] * (1.0 - fx) + p[y0 * w + x1] * fx;
    let bot = p[y1 * w + x0] * (1.0 - fx) + p[y1 * w + x1] * fx;
    top * (1.0 - fy) + bot * fy
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_tsr_temporal(
    a: &Frame,
    b: &Frame,
    mf: Option<&MotionField>,
    t: f32,
    dt_hist: f32,
    is_pass_b: bool,
    ow: usize,
    oh: usize,
    curr_y: &mut Vec<f32>,
    curr_uv: &mut Vec<(f32, f32)>,
    hist: &mut CpuTsrHistory,
) {
    let (sw, sh) = (a.w, a.h);
    let ay = a.y();
    let by = b.y();
    let ocw = ow / 2;
    let och = oh / 2;
    let scale_x = sw as f32 / ow as f32;
    let scale_y = sh as f32 / oh as f32;

    if hist.valid && hist.w == ow && hist.h == oh && dt_hist > 0.0 {
        let mut next_y = vec![0.0f32; ow * oh];
        let mut next_uv = vec![(128.0f32, 128.0f32); ocw * och];
        let hist_y = &hist.y;
        let hist_uv = &hist.uv;
        next_y.par_chunks_mut(ow).enumerate().for_each(|(oy, row)| {
            let py = (oy as f32 + 0.5) * scale_y - 0.5;
            for (ox, dst) in row.iter_mut().enumerate() {
                let px = (ox as f32 + 0.5) * scale_x - 0.5;
                let (mvx, mvy, hud, occ) = if let Some(mf_ref) = mf {
                    if is_pass_b {
                        let fb = sample_flow_l0(&mf_ref.flow_b1, mf_ref.bw1, mf_ref.bh1, px, py);
                        (dt_hist * fb.0, dt_hist * fb.1, false, false)
                    } else {
                        let (v, _, is_hud, occluded) =
                            eval_flow_and_weight(ay, by, sw, sh, mf_ref, px, py, t);
                        (-dt_hist * v.0, -dt_hist * v.1, is_hud, occluded)
                    }
                } else {
                    (0.0, 0.0, false, false)
                };
                let hx = (ox as f32) + mvx / scale_x;
                let hy = (oy as f32) + mvy / scale_y;
                let oob = hx < 0.0 || hy < 0.0 || hx >= ow as f32 || hy >= oh as f32;
                let c_curr = curr_y[oy * ow + ox];
                if hud || occ || oob {
                    *dst = c_curr;
                    continue;
                }
                let (cu, cv) = curr_uv[(oy / 2) * ocw + (ox / 2)];
                let mut m1 = (0.0f32, 0.0f32, 0.0f32);
                let mut m2 = (0.0f32, 0.0f32, 0.0f32);
                for dy in -1..=1i32 {
                    let ny = (oy as i32 + dy).clamp(0, oh as i32 - 1) as usize;
                    for dx in -1..=1i32 {
                        let nx = (ox as i32 + dx).clamp(0, ow as i32 - 1) as usize;
                        let nyv = curr_y[ny * ow + nx];
                        let yc = yuv_to_ycocg(nyv, cu, cv);
                        m1.0 += yc.0;
                        m1.1 += yc.1;
                        m1.2 += yc.2;
                        m2.0 += yc.0 * yc.0;
                        m2.1 += yc.1 * yc.1;
                        m2.2 += yc.2 * yc.2;
                    }
                }
                let inv9 = 1.0 / 9.0;
                m1 = (m1.0 * inv9, m1.1 * inv9, m1.2 * inv9);
                let sd0 = (m2.0 * inv9 - m1.0 * m1.0).max(0.0).sqrt();
                let sd1 = (m2.1 * inv9 - m1.1 * m1.1).max(0.0).sqrt();
                let sd2 = (m2.2 * inv9 - m1.2 * m1.2).max(0.0).sqrt();
                let gamma = 1.25;
                let hy_raw = sample_hist_bilinear(hist_y, ow, oh, hx, hy);
                let hcx = ((hx * 0.5) as usize).min(ocw - 1);
                let hcy = ((hy * 0.5) as usize).min(och - 1);
                let (hu_raw, hv_raw) = hist_uv[hcy * ocw + hcx];
                let hc = yuv_to_ycocg(hy_raw, hu_raw, hv_raw);
                let clamped = (
                    hc.0.clamp(m1.0 - gamma * sd0, m1.0 + gamma * sd0),
                    hc.1.clamp(m1.1 - gamma * sd1, m1.1 + gamma * sd1),
                    hc.2.clamp(m1.2 - gamma * sd2, m1.2 + gamma * sd2),
                );
                let (hy_clamped, _, _) = ycocg_to_yuv(clamped.0, clamped.1, clamped.2);
                *dst = c_curr * 0.15 + hy_clamped * 0.85;
            }
        });
        next_uv.par_chunks_mut(ocw).enumerate().for_each(|(cy, row)| {
            for (cx, dst) in row.iter_mut().enumerate() {
                let (cu, cv) = curr_uv[cy * ocw + cx];
                let (hu, hv) = hist_uv[cy * ocw + cx];
                *dst = (cu * 0.25 + hu * 0.75, cv * 0.25 + hv * 0.75);
            }
        });
        *curr_y = next_y;
        *curr_uv = next_uv;
    }
    hist.y.copy_from_slice(curr_y);
    hist.uv.copy_from_slice(curr_uv);
    hist.valid = true;
}

pub(crate) fn write_luma_plane(
    curr_y: &[f32],
    ow: usize,
    oh: usize,
    apply_rcas: bool,
    sharpness: f32,
    out_y: &mut [u8],
) {
    if apply_rcas && sharpness > 0.0 {
        out_y.par_chunks_mut(ow).enumerate().for_each(|(oy, row)| {
            let ym = oy.saturating_sub(1);
            let yp = (oy + 1).min(oh - 1);
            for (ox, dst) in row.iter_mut().enumerate() {
                let xm = ox.saturating_sub(1);
                let xp = (ox + 1).min(ow - 1);
                let v = rcas_luma(
                    curr_y[oy * ow + ox],
                    curr_y[ym * ow + ox],
                    curr_y[yp * ow + ox],
                    curr_y[oy * ow + xm],
                    curr_y[oy * ow + xp],
                    sharpness,
                );
                *dst = v.round().clamp(0.0, 255.0) as u8;
            }
        });
    } else {
        for (dst, &v) in out_y.iter_mut().zip(curr_y.iter()) {
            *dst = v.round().clamp(0.0, 255.0) as u8;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ycocg_roundtrip_preserves_yuv() {
        for &(y, u, v) in &[(16.0, 128.0, 128.0), (180.0, 90.0, 200.0), (110.0, 210.0, 60.0)] {
            let (yy, co, cg) = yuv_to_ycocg(y, u, v);
            let (ry, ru, rv) = ycocg_to_yuv(yy, co, cg);
            assert!((y - ry).abs() < 0.5);
            assert!((u - ru).abs() < 0.5);
            assert!((v - rv).abs() < 0.5);
        }
    }
}
