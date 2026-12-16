//! Native v2.5 motion-compensated frame interpolation & super-resolution (NV12, CPU fallback):
//!   1. Contiguous NV12 frame layout (Y plane + interleaved UV plane, 1.5 bytes/px) with zero-alloc read_into
//!   2. 4-level Luma-only pyramid at low-res input dimensions (L0 1/1 -> L1 1/2 -> L2 1/4 -> L3 1/8)
//!   3. Hard Scene-Cut Gate on 1/8 Luma level (MAD + 16-bin Luma histogram diff)
//!   4. 4x-packed 3x3 (8-bit) Census Transform + Hamming distance matching (`count_ones`)
//!   5. Coarse-to-fine Bidirectional Flow (`F_0to1`, `F_1to0`, `F_mid`) solved up to 1/2 resolution (`L1`)
//!   6. Fused Synthesis & Upscaling (`none`, `sgsr`, `fsr1`, `tsr` with YCoCg clamping & history reprojection)

use rayon::prelude::*;
use std::io::{self, Read, Write};

use crate::upscale::{self, CpuTsrHistory, UpscaleMode};

#[inline]
pub fn nv12_size(w: usize, h: usize) -> usize {
    w * h + (w / 2) * (h / 2) * 2
}

#[derive(Clone)]
pub struct Frame {
    /// Contiguous NV12 buffer: Y plane `[0 .. w*h]`, interleaved UV plane `[w*h .. w*h*3/2]`.
    pub data: Vec<u8>,
    pub w: usize,
    pub h: usize,
    /// Monotonic presentation timestamp in microseconds.
    pub pts_us: u64,
}

impl Frame {
    pub fn new_zeroed(w: usize, h: usize) -> Self {
        Self {
            data: vec![0u8; nv12_size(w, h)],
            w,
            h,
            pts_us: 0,
        }
    }

    #[inline]
    pub fn y(&self) -> &[u8] {
        &self.data[..self.w * self.h]
    }

    #[cfg(test)]
    #[inline]
    pub fn y_mut(&mut self) -> &mut [u8] {
        let n = self.w * self.h;
        &mut self.data[..n]
    }

    #[inline]
    pub fn uv(&self) -> &[u8] {
        &self.data[self.w * self.h..]
    }

    #[cfg(test)]
    #[inline]
    pub fn uv_mut(&mut self) -> &mut [u8] {
        let n = self.w * self.h;
        &mut self.data[n..]
    }

    /// Reads one NV12 frame directly into `self.data` with zero heap allocation.
    /// Returns `Ok(true)` if a full frame was read, `Ok(false)` on clean EOF.
    pub fn read_into<R: Read>(&mut self, r: &mut R) -> io::Result<bool> {
        let needed = nv12_size(self.w, self.h);
        if self.data.len() != needed {
            self.data.resize(needed, 0);
        }
        match r.read_exact(&mut self.data) {
            Ok(()) => Ok(true),
            Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => Ok(false),
            Err(e) => Err(e),
        }
    }

    #[inline]
    pub fn write<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(&self.data)
    }
}

pub struct MotionField {
    /// L1 symmetric midpoint flow (`t=0.5`) in L1-pixel units on 4x4 L1 grid (= 8x8 full-res L0).
    pub flow_m1: Vec<(f32, f32)>,
    /// L1 forward flow (`A -> B`) in L1-pixel units on 4x4 L1 grid.
    pub flow_f1: Vec<(f32, f32)>,
    /// L1 backward flow (`B -> A`) in L1-pixel units on 4x4 L1 grid.
    pub flow_b1: Vec<(f32, f32)>,
    pub bw1: usize,
    pub bh1: usize,
    pub is_scene_cut: bool,
}

/// Fast strided luma check to bypass work on duplicate/static gameplay frames.
pub fn frame_is_static(a: &Frame, b: &Frame) -> bool {
    if a.w != b.w || a.h != b.h || a.w == 0 || a.h == 0 {
        return false;
    }
    let ay = a.y();
    let by = b.y();
    let tiles_x = a.w.div_ceil(64);
    let tiles_y = a.h.div_ceil(64);
    let mut tile_sums = vec![0u32; tiles_x * tiles_y];
    let mut tile_cnts = vec![0u32; tiles_x * tiles_y];
    let mut sum = 0u64;
    let mut cnt = 0u64;
    for y in (0..a.h).step_by(4) {
        let row = y * a.w;
        let ty_base = (y / 64) * tiles_x;
        for x in (0..a.w).step_by(4) {
            let d = ay[row + x].abs_diff(by[row + x]) as u32;
            sum += d as u64;
            cnt += 1;
            let ti = ty_base + (x / 64);
            tile_sums[ti] += d;
            tile_cnts[ti] += 1;
        }
    }
    if cnt == 0 || (sum * 4) >= cnt {
        return false;
    }
    for (&tsum, &tcnt) in tile_sums.iter().zip(tile_cnts.iter()) {
        if tcnt > 0 && tsum * 2 > tcnt * 3 {
            return false;
        }
    }
    true
}

const RANGE_L3: i32 = 10; // +-10 px at 1/8 scale = +-80 px at full resolution
const CENSUS_DEADZONE: i32 = 2;

fn down2(src: &[u8], w: usize, h: usize) -> (Vec<u8>, usize, usize) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut out = vec![0u8; nw * nh];
    out.par_chunks_mut(nw).enumerate().for_each(|(y, row)| {
        let y0 = (y * 2).min(h - 1);
        let y1 = (y * 2 + 1).min(h - 1);
        let r0 = y0 * w;
        let r1 = y1 * w;
        for (x, cell) in row.iter_mut().enumerate().take(nw) {
            let x0 = (x * 2).min(w - 1);
            let x1 = (x * 2 + 1).min(w - 1);
            let s = src[r0 + x0] as u32
                + src[r0 + x1] as u32
                + src[r1 + x0] as u32
                + src[r1 + x1] as u32;
            *cell = ((s + 2) >> 2) as u8;
        }
    });
    (out, nw, nh)
}

/// Hard Scene-Cut Gate on 1/8 Luma level using fast MAD + 16-bin Luma histogram diff.
pub fn detect_scene_cut_l3(a3: &[u8], b3: &[u8]) -> bool {
    let n = a3.len().min(b3.len());
    if n == 0 {
        return false;
    }
    let mut ha = [0u32; 16];
    let mut hb = [0u32; 16];
    let mut sum_abs = 0u64;
    for i in 0..n {
        let va = a3[i];
        let vb = b3[i];
        sum_abs += va.abs_diff(vb) as u64;
        ha[(va >> 4) as usize] += 1;
        hb[(vb >> 4) as usize] += 1;
    }
    let mad = sum_abs as f32 / n as f32;
    let mut hist_l1 = 0u64;
    for bin in 0..16 {
        hist_l1 += ha[bin].abs_diff(hb[bin]) as u64;
    }
    let hist_diff = hist_l1 as f32 / (2.0 * n as f32);
    (hist_diff > 0.30 && mad > 18.0) || (mad > 28.0 && hist_diff > 0.14) || mad > 40.0
}

/// 3x3 8-bit Census Transform (4 horizontal pixels packed per u32) for L3/L2/L1.
fn census_3x3_packed(plane: &[u8], w: usize, h: usize) -> Vec<u32> {
    let wi = w as i32;
    let hi = h as i32;
    let pw = w.div_ceil(4);
    let mut out = vec![0u32; pw * h];
    out.par_chunks_mut(pw).enumerate().for_each(|(y, row)| {
        let yi = y as i32;
        let ym = (yi - 1).clamp(0, hi - 1) as usize * w;
        let y0 = y * w;
        let yp = (yi + 1).clamp(0, hi - 1) as usize * w;
        for (gx4, dst) in row.iter_mut().enumerate() {
            let mut packed = 0u32;
            for k in 0..4usize {
                let x = gx4 * 4 + k;
                if x >= w {
                    break;
                }
                let xi = x as i32;
                let xm = (xi - 1).clamp(0, wi - 1) as usize;
                let xp = (xi + 1).clamp(0, wi - 1) as usize;
                let c = plane[y0 + x] as i32 + CENSUS_DEADZONE;
                let mut bits = 0u32;
                let nbrs = [
                    plane[ym + xm],
                    plane[ym + x],
                    plane[ym + xp],
                    plane[y0 + xm],
                    plane[y0 + xp],
                    plane[yp + xm],
                    plane[yp + x],
                    plane[yp + xp],
                ];
                for (b, &nv) in nbrs.iter().enumerate() {
                    if (nv as i32) > c {
                        bits |= 1u32 << b;
                    }
                }
                packed |= bits << (k * 8);
            }
            *dst = packed;
        }
    });
    out
}

#[inline]
fn load_packed_row(cen: &[u32], pw: usize, x: usize, y: usize, cw: usize) -> u32 {
    let wx = x >> 2;
    let rem = x & 3;
    let row = y * pw;
    let w0 = cen[row + wx];
    let v = if rem == 0 {
        w0
    } else {
        let w1 = cen[row + (wx + 1).min(pw - 1)];
        (w0 >> (rem * 8)) | (w1 << ((4 - rem) * 8))
    };
    if cw == 4 {
        v
    } else {
        v & ((1u32 << (cw * 8)) - 1)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn census_hamming_4x4(
    ca: &[u32],
    cb: &[u32],
    w: usize,
    h: usize,
    bx: usize,
    by: usize,
    vx: i32,
    vy: i32,
) -> u32 {
    let wi = w as i32;
    let hi = h as i32;
    let bxi = bx as i32;
    let byi = by as i32;
    let cw = ((bxi + 4).min(wi) - bxi) as usize;
    let ch = ((byi + 4).min(hi) - byi) as usize;
    let b0x = bxi + vx;
    let b0y = byi + vy;
    if b0x < 0 || b0y < 0 || b0x + cw as i32 > wi || b0y + ch as i32 > hi {
        return u32::MAX;
    }
    let pw = w.div_ceil(4);
    let mut s = 0u32;
    for r in 0..ch {
        let a_row = load_packed_row(ca, pw, bx, by + r, cw);
        let b_row = load_packed_row(cb, pw, b0x as usize, b0y as usize + r, cw);
        s += (a_row ^ b_row).count_ones();
    }
    s
}

#[inline]
fn median4(a: (i32, i32), b: (i32, i32), c: (i32, i32), d: (i32, i32)) -> (i32, i32) {
    let mut xs = [a.0, b.0, c.0, d.0];
    let mut ys = [a.1, b.1, c.1, d.1];
    xs.sort_unstable();
    ys.sort_unstable();
    ((xs[1] + xs[2]) / 2, (ys[1] + ys[2]) / 2)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn luma_sad_4x4(
    pa: &[u8],
    pb: &[u8],
    w: usize,
    h: usize,
    a0x: i32,
    a0y: i32,
    b0x: i32,
    b0y: i32,
) -> u32 {
    let wi = w as i32 - 1;
    let hi = h as i32 - 1;
    let mut sum = 0u32;
    for dy in [1i32, 2i32] {
        let ay = (a0y + dy).clamp(0, hi) as usize * w;
        let by = (b0y + dy).clamp(0, hi) as usize * w;
        for dx in [1i32, 2i32] {
            let ax = (a0x + dx).clamp(0, wi) as usize;
            let bx = (b0x + dx).clamp(0, wi) as usize;
            sum += pa[ay + ax].abs_diff(pb[by + bx]) as u32;
        }
    }
    (sum * 3) >> 3
}

#[inline]
fn reg_cost(hamming: u32, sad: u32, v: (i32, i32), med: (i32, i32), lambda: u32) -> u32 {
    if hamming == u32::MAX {
        return u32::MAX;
    }
    let smooth = lambda * (v.0.abs_diff(med.0) + v.1.abs_diff(med.1));
    hamming.saturating_add(sad).saturating_add(smooth)
}

fn coarse_dir_l3(
    ca: &[u32],
    cb: &[u32],
    pa: &[u8],
    pb: &[u8],
    w: usize,
    h: usize,
) -> (Vec<(i32, i32)>, usize, usize) {
    let bw = w.div_ceil(4);
    let bh = h.div_ceil(4);
    let vecs = (0..bw * bh)
        .into_par_iter()
        .map(|i| {
            let (bi, bj) = (i % bw, i / bw);
            let (bx, by) = (bi * 4, bj * 4);
            let mut best = (0, 0);
            let h0 = census_hamming_4x4(ca, cb, w, h, bx, by, 0, 0);
            let mut best_cost = if h0 == u32::MAX {
                u32::MAX
            } else {
                h0.saturating_add(luma_sad_4x4(pa, pb, w, h, bx as i32, by as i32, bx as i32, by as i32))
            };
            for vy in -RANGE_L3..=RANGE_L3 {
                for vx in -RANGE_L3..=RANGE_L3 {
                    if vx == 0 && vy == 0 {
                        continue;
                    }
                    let s = census_hamming_4x4(ca, cb, w, h, bx, by, vx, vy);
                    if s == u32::MAX {
                        continue;
                    }
                    let sad = luma_sad_4x4(pa, pb, w, h, bx as i32, by as i32, bx as i32 + vx, by as i32 + vy);
                    let pen = 2 * (vx.unsigned_abs() + vy.unsigned_abs());
                    let c = s.saturating_add(sad).saturating_add(pen);
                    if c < best_cost {
                        best_cost = c;
                        best = (vx, vy);
                    }
                }
            }
            best
        })
        .collect();
    (vecs, bw, bh)
}

#[allow(clippy::too_many_arguments)]
fn refine_dir_level(
    ca: &[u32],
    cb: &[u32],
    pa: &[u8],
    pb: &[u8],
    w: usize,
    h: usize,
    prev: &[(i32, i32)],
    pbw: usize,
    pbh: usize,
    passes: usize,
) -> (Vec<(i32, i32)>, usize, usize) {
    let bw = w.div_ceil(4);
    let bh = h.div_ceil(4);
    let mut cur: Vec<(i32, i32)> = (0..bw * bh)
        .into_par_iter()
        .map(|i| {
            let (bi, bj) = (i % bw, i / bw);
            let (bx, by) = (bi * 4, bj * 4);
            let pi = (bi / 2).min(pbw - 1);
            let pj = (bj / 2).min(pbh - 1);
            let p_c = prev[pj * pbw + pi];
            let p_w = prev[pj * pbw + pi.saturating_sub(1)];
            let p_e = prev[pj * pbw + (pi + 1).min(pbw - 1)];
            let p_n = prev[pj.saturating_sub(1) * pbw + pi];
            let p_s = prev[(pj + 1).min(pbh - 1) * pbw + pi];
            let sc = |v: (i32, i32)| (v.0 * 2, v.1 * 2);
            let med = median4(sc(p_n), sc(p_s), sc(p_w), sc(p_e));
            let cands = [(0, 0), sc(p_c), sc(p_w), sc(p_e), sc(p_n), sc(p_s)];
            let mut best = (0, 0);
            let mut best_cost = u32::MAX;
            for (k, &cand) in cands.iter().enumerate() {
                if cands[..k].contains(&cand) {
                    continue;
                }
                let hm = census_hamming_4x4(ca, cb, w, h, bx, by, cand.0, cand.1);
                let sad = if hm == u32::MAX {
                    0
                } else {
                    luma_sad_4x4(pa, pb, w, h, bx as i32, by as i32, bx as i32 + cand.0, by as i32 + cand.1)
                };
                let c = reg_cost(hm, sad, cand, med, 4);
                if c < best_cost {
                    best_cost = c;
                    best = cand;
                }
            }
            let seed = best;
            for (dx, dy) in [(-2, 0), (2, 0), (0, -2), (0, 2)] {
                let v = (seed.0 + dx, seed.1 + dy);
                let hm = census_hamming_4x4(ca, cb, w, h, bx, by, v.0, v.1);
                let sad = if hm == u32::MAX {
                    0
                } else {
                    luma_sad_4x4(pa, pb, w, h, bx as i32, by as i32, bx as i32 + v.0, by as i32 + v.1)
                };
                let c = reg_cost(hm, sad, v, med, 4);
                if c < best_cost {
                    best_cost = c;
                    best = v;
                }
            }
            let seed1 = best;
            for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                let v = (seed1.0 + dx, seed1.1 + dy);
                let hm = census_hamming_4x4(ca, cb, w, h, bx, by, v.0, v.1);
                let sad = if hm == u32::MAX {
                    0
                } else {
                    luma_sad_4x4(pa, pb, w, h, bx as i32, by as i32, bx as i32 + v.0, by as i32 + v.1)
                };
                let c = reg_cost(hm, sad, v, med, 4);
                if c < best_cost {
                    best_cost = c;
                    best = v;
                }
            }
            best
        })
        .collect();

    for _ in 0..passes {
        cur = (0..bw * bh)
            .into_par_iter()
            .map(|i| {
                let (bi, bj) = (i % bw, i / bw);
                let (bx, by) = (bi * 4, bj * 4);
                let c0 = cur[i];
                let vn = cur[bj.saturating_sub(1) * bw + bi];
                let vs = cur[(bj + 1).min(bh - 1) * bw + bi];
                let vw = cur[bj * bw + bi.saturating_sub(1)];
                let ve = cur[bj * bw + (bi + 1).min(bw - 1)];
                let med = median4(vn, vs, vw, ve);
                let mut best = c0;
                let hm0 = census_hamming_4x4(ca, cb, w, h, bx, by, c0.0, c0.1);
                let sad0 = if hm0 == u32::MAX {
                    0
                } else {
                    luma_sad_4x4(pa, pb, w, h, bx as i32, by as i32, bx as i32 + c0.0, by as i32 + c0.1)
                };
                let mut best_cost = reg_cost(hm0, sad0, c0, med, 4);
                let jcands = [vn, vs, vw, ve, (0, 0)];
                for (k, &cand) in jcands.iter().enumerate() {
                    if cand == c0 || jcands[..k].contains(&cand) {
                        continue;
                    }
                    let hm = census_hamming_4x4(ca, cb, w, h, bx, by, cand.0, cand.1);
                    let sad = if hm == u32::MAX {
                        0
                    } else {
                        luma_sad_4x4(pa, pb, w, h, bx as i32, by as i32, bx as i32 + cand.0, by as i32 + cand.1)
                    };
                    let c = reg_cost(hm, sad, cand, med, 4);
                    if c < best_cost {
                        best_cost = c;
                        best = cand;
                    }
                }
                let seed = best;
                for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                    let v = (seed.0 + dx, seed.1 + dy);
                    let hm = census_hamming_4x4(ca, cb, w, h, bx, by, v.0, v.1);
                    let sad = if hm == u32::MAX {
                        0
                    } else {
                        luma_sad_4x4(pa, pb, w, h, bx as i32, by as i32, bx as i32 + v.0, by as i32 + v.1)
                    };
                    let c = reg_cost(hm, sad, v, med, 4);
                    if c < best_cost {
                        best_cost = c;
                        best = v;
                    }
                }
                best
            })
            .collect();
    }

    (cur, bw, bh)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn census_sym_hamming_4x4(
    ca: &[u32],
    cb: &[u32],
    pa: &[u8],
    pb: &[u8],
    w: usize,
    h: usize,
    bx: usize,
    by: usize,
    vx: i32,
    vy: i32,
) -> u32 {
    let ax = vx.div_euclid(2);
    let ay = vy.div_euclid(2);
    let bx_off = vx - ax;
    let by_off = vy - ay;
    let wi = w as i32;
    let hi = h as i32;
    let bxi = bx as i32;
    let byi = by as i32;
    let cw = ((bxi + 4).min(wi) - bxi) as usize;
    let ch = ((byi + 4).min(hi) - byi) as usize;
    let a0x = bxi - ax;
    let a0y = byi - ay;
    let b0x = bxi + bx_off;
    let b0y = byi + by_off;
    if a0x < 0 || a0y < 0 || a0x + cw as i32 > wi || a0y + ch as i32 > hi
        || b0x < 0 || b0y < 0 || b0x + cw as i32 > wi || b0y + ch as i32 > hi
    {
        return u32::MAX;
    }
    let pw = w.div_ceil(4);
    let mut s = 0u32;
    for r in 0..ch {
        let a_row = load_packed_row(ca, pw, a0x as usize, a0y as usize + r, cw);
        let b_row = load_packed_row(cb, pw, b0x as usize, b0y as usize + r, cw);
        s += (a_row ^ b_row).count_ones();
    }
    s.saturating_add(luma_sad_4x4(pa, pb, w, h, a0x, a0y, b0x, b0y))
}

#[allow(clippy::too_many_arguments)]
fn solve_midpoint_l1(
    ca: &[u32],
    cb: &[u32],
    pa: &[u8],
    pb: &[u8],
    w: usize,
    h: usize,
    f1: &[(i32, i32)],
    b1: &[(i32, i32)],
    bw: usize,
    bh: usize,
) -> Vec<(f32, f32)> {
    let mut mid: Vec<(i32, i32)> = (0..bw * bh)
        .into_par_iter()
        .map(|i| {
            let (bi, bj) = (i % bw, i / bw);
            let (bx, by) = (bi * 4, bj * 4);
            let fc = f1[i];
            let bc = b1[i];
            let afx = (bi as i32 - fc.0 / 8).clamp(0, bw as i32 - 1) as usize;
            let afy = (bj as i32 - fc.1 / 8).clamp(0, bh as i32 - 1) as usize;
            let abx = (bi as i32 - bc.0 / 8).clamp(0, bw as i32 - 1) as usize;
            let aby = (bj as i32 - bc.1 / 8).clamp(0, bh as i32 - 1) as usize;
            let im = bi.saturating_sub(1);
            let ip = (bi + 1).min(bw - 1);
            let jm = bj.saturating_sub(1);
            let jp = (bj + 1).min(bh - 1);
            let im2 = bi.saturating_sub(2);
            let ip2 = (bi + 2).min(bw - 1);
            let jm2 = bj.saturating_sub(2);
            let jp2 = (bj + 2).min(bh - 1);

            let cands = [
                (0, 0),
                fc,
                (-bc.0, -bc.1),
                f1[afy * bw + afx],
                (-b1[aby * bw + abx].0, -b1[aby * bw + abx].1),
                f1[bj * bw + im],
                f1[bj * bw + ip],
                f1[jm * bw + bi],
                f1[jp * bw + bi],
                (-b1[bj * bw + im2].0, -b1[bj * bw + im2].1),
                (-b1[bj * bw + ip2].0, -b1[bj * bw + ip2].1),
                f1[jm2 * bw + bi],
                f1[jp2 * bw + bi],
            ];
            let mut best = (0, 0);
            let mut best_cost = u32::MAX;
            for (k, &cand) in cands.iter().enumerate() {
                if cands[..k].contains(&cand) {
                    continue;
                }
                let s = census_sym_hamming_4x4(ca, cb, pa, pb, w, h, bx, by, cand.0, cand.1);
                if s < best_cost {
                    best_cost = s;
                    best = cand;
                }
            }
            best
        })
        .collect();

    mid = (0..bw * bh)
        .into_par_iter()
        .map(|i| {
            let (bi, bj) = (i % bw, i / bw);
            let (bx, by) = (bi * 4, bj * 4);
            let c0 = mid[i];
            let vn = mid[bj.saturating_sub(1) * bw + bi];
            let vs = mid[(bj + 1).min(bh - 1) * bw + bi];
            let vw = mid[bj * bw + bi.saturating_sub(1)];
            let ve = mid[bj * bw + (bi + 1).min(bw - 1)];
            let med = median4(vn, vs, vw, ve);
            let mut best = c0;
            let mut best_cost = reg_cost(
                census_sym_hamming_4x4(ca, cb, pa, pb, w, h, bx, by, c0.0, c0.1),
                0,
                c0,
                med,
                4,
            );
            for cand in [vn, vs, vw, ve, (0, 0)] {
                if cand == c0 {
                    continue;
                }
                let c = reg_cost(
                    census_sym_hamming_4x4(ca, cb, pa, pb, w, h, bx, by, cand.0, cand.1),
                    0,
                    cand,
                    med,
                    4,
                );
                if c < best_cost {
                    best_cost = c;
                    best = cand;
                }
            }
            let seed = best;
            for (dx, dy) in [(-1, 0), (1, 0), (0, -1), (0, 1)] {
                let v = (seed.0 + dx, seed.1 + dy);
                let c = reg_cost(
                    census_sym_hamming_4x4(ca, cb, pa, pb, w, h, bx, by, v.0, v.1),
                    0,
                    v,
                    med,
                    4,
                );
                if c < best_cost {
                    best_cost = c;
                    best = v;
                }
            }
            best
        })
        .collect();

    (0..bw * bh)
        .into_par_iter()
        .map(|i| {
            let (bi, bj) = (i % bw, i / bw);
            let (bx, by) = (bi * 4, bj * 4);
            let v = mid[i];
            if v == (0, 0) {
                return (0.0, 0.0);
            }
            let c0 = census_sym_hamming_4x4(ca, cb, pa, pb, w, h, bx, by, v.0, v.1);
            if c0 == u32::MAX {
                return (v.0 as f32, v.1 as f32);
            }
            let cl = census_sym_hamming_4x4(ca, cb, pa, pb, w, h, bx, by, v.0 - 1, v.1);
            let cr = census_sym_hamming_4x4(ca, cb, pa, pb, w, h, bx, by, v.0 + 1, v.1);
            let cu = census_sym_hamming_4x4(ca, cb, pa, pb, w, h, bx, by, v.0, v.1 - 1);
            let cd = census_sym_hamming_4x4(ca, cb, pa, pb, w, h, bx, by, v.0, v.1 + 1);
            let dx = if cl != u32::MAX && cr != u32::MAX && cl >= c0 && cr >= c0 {
                let denom = (cl + cr) as f32 - 2.0 * c0 as f32;
                if denom > 1.0 {
                    (0.5 * (cl as f32 - cr as f32) / denom).clamp(-0.5, 0.5)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            let dy = if cu != u32::MAX && cd != u32::MAX && cu >= c0 && cd >= c0 {
                let denom = (cu + cd) as f32 - 2.0 * c0 as f32;
                if denom > 1.0 {
                    (0.5 * (cu as f32 - cd as f32) / denom).clamp(-0.5, 0.5)
                } else {
                    0.0
                }
            } else {
                0.0
            };
            (v.0 as f32 + dx, v.1 as f32 + dy)
        })
        .collect()
}

pub fn estimate(a: &Frame, b: &Frame) -> MotionField {
    let (w, h) = (a.w, a.h);
    let (a1, w1, h1) = down2(a.y(), w, h);
    let (b1, _, _) = down2(b.y(), w, h);
    let (a2, w2, h2) = down2(&a1, w1, h1);
    let (b2, _, _) = down2(&b1, w1, h1);
    let (a3, w3, h3) = down2(&a2, w2, h2);
    let (b3, _, _) = down2(&b2, w2, h2);

    let bw1 = w1.div_ceil(4);
    let bh1 = h1.div_ceil(4);

    if detect_scene_cut_l3(&a3, &b3) {
        return MotionField {
            flow_m1: vec![(0.0, 0.0); bw1 * bh1],
            flow_f1: vec![(0.0, 0.0); bw1 * bh1],
            flow_b1: vec![(0.0, 0.0); bw1 * bh1],
            bw1,
            bh1,
            is_scene_cut: true,
        };
    }

    let ca3 = census_3x3_packed(&a3, w3, h3);
    let cb3 = census_3x3_packed(&b3, w3, h3);
    let ca2 = census_3x3_packed(&a2, w2, h2);
    let cb2 = census_3x3_packed(&b2, w2, h2);
    let ca1 = census_3x3_packed(&a1, w1, h1);
    let cb1 = census_3x3_packed(&b1, w1, h1);

    let (f3, bw3, bh3) = coarse_dir_l3(&ca3, &cb3, &a3, &b3, w3, h3);
    let (f2, bw2, bh2) = refine_dir_level(&ca2, &cb2, &a2, &b2, w2, h2, &f3, bw3, bh3, 1);
    let (f1_i, _, _) = refine_dir_level(&ca1, &cb1, &a1, &b1, w1, h1, &f2, bw2, bh2, 1);

    let (b3_f, _, _) = coarse_dir_l3(&cb3, &ca3, &b3, &a3, w3, h3);
    let (b2_f, _, _) = refine_dir_level(&cb2, &ca2, &b2, &a2, w2, h2, &b3_f, bw3, bh3, 1);
    let (b1_i, _, _) = refine_dir_level(&cb1, &ca1, &b1, &a1, w1, h1, &b2_f, bw2, bh2, 1);

    let flow_m1 = solve_midpoint_l1(&ca1, &cb1, &a1, &b1, w1, h1, &f1_i, &b1_i, bw1, bh1);
    let flow_f1 = f1_i.into_iter().map(|(x, y)| (x as f32, y as f32)).collect();
    let flow_b1 = b1_i.into_iter().map(|(x, y)| (x as f32, y as f32)).collect();

    MotionField {
        flow_m1,
        flow_f1,
        flow_b1,
        bw1,
        bh1,
        is_scene_cut: false,
    }
}

#[inline]
fn sample_bilinear_u8(p: &[u8], w: usize, h: usize, sx: f32, sy: f32) -> f32 {
    let cx = sx.clamp(0.0, (w - 1) as f32);
    let cy = sy.clamp(0.0, (h - 1) as f32);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = cx - x0 as f32;
    let fy = cy - y0 as f32;
    let r0 = y0 * w;
    let r1 = y1 * w;
    let top = p[r0 + x0] as f32 * (1.0 - fx) + p[r0 + x1] as f32 * fx;
    let bot = p[r1 + x0] as f32 * (1.0 - fx) + p[r1 + x1] as f32 * fx;
    top * (1.0 - fy) + bot * fy
}

#[inline]
fn sample_bilinear_uv(uv: &[u8], cw: usize, ch: usize, sx: f32, sy: f32) -> (f32, f32) {
    let cx = sx.clamp(0.0, (cw - 1) as f32);
    let cy = sy.clamp(0.0, (ch - 1) as f32);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(cw - 1);
    let y1 = (y0 + 1).min(ch - 1);
    let fx = cx - x0 as f32;
    let fy = cy - y0 as f32;
    let i00 = (y0 * cw + x0) * 2;
    let i10 = (y0 * cw + x1) * 2;
    let i01 = (y1 * cw + x0) * 2;
    let i11 = (y1 * cw + x1) * 2;
    let u_top = uv[i00] as f32 * (1.0 - fx) + uv[i10] as f32 * fx;
    let u_bot = uv[i01] as f32 * (1.0 - fx) + uv[i11] as f32 * fx;
    let v_top = uv[i00 + 1] as f32 * (1.0 - fx) + uv[i10 + 1] as f32 * fx;
    let v_bot = uv[i01 + 1] as f32 * (1.0 - fx) + uv[i11 + 1] as f32 * fx;
    (u_top * (1.0 - fy) + u_bot * fy, v_top * (1.0 - fy) + v_bot * fy)
}

#[inline]
pub(crate) fn sample_flow_l0(flow: &[(f32, f32)], bw1: usize, bh1: usize, px: f32, py: f32) -> (f32, f32) {
    let gx = ((px + 0.5) * 0.125 - 0.5).clamp(0.0, (bw1 - 1) as f32);
    let gy = ((py + 0.5) * 0.125 - 0.5).clamp(0.0, (bh1 - 1) as f32);
    let x0 = gx.floor() as usize;
    let y0 = gy.floor() as usize;
    let x1 = (x0 + 1).min(bw1 - 1);
    let y1 = (y0 + 1).min(bh1 - 1);
    let fx = gx - x0 as f32;
    let fy = gy - y0 as f32;
    let v00 = flow[y0 * bw1 + x0];
    let v10 = flow[y0 * bw1 + x1];
    let v01 = flow[y1 * bw1 + x0];
    let v11 = flow[y1 * bw1 + x1];
    let tx = (v00.0 * (1.0 - fx) + v10.0 * fx) * (1.0 - fy)
        + (v01.0 * (1.0 - fx) + v11.0 * fx) * fy;
    let ty = (v00.1 * (1.0 - fx) + v10.1 * fx) * (1.0 - fy)
        + (v01.1 * (1.0 - fx) + v11.1 * fx) * fy;
    (tx * 2.0, ty * 2.0)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_flow_and_weight(
    ay: &[u8],
    by: &[u8],
    w: usize,
    h: usize,
    mf: &MotionField,
    px: f32,
    py: f32,
    t: f32,
) -> ((f32, f32), f32, bool, bool) {
    let (v, wt_b, _fb, is_hud, occluded) = eval_flow_full(ay, by, w, h, mf, px, py, t);
    (v, wt_b, is_hud, occluded)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_flow_full(
    ay: &[u8],
    by: &[u8],
    w: usize,
    h: usize,
    mf: &MotionField,
    px: f32,
    py: f32,
    t: f32,
) -> ((f32, f32), f32, f32, bool, bool) {
    let xi = (px.round() as i32).clamp(0, w as i32 - 1);
    let yi = (py.round() as i32).clamp(0, h as i32 - 1);

    let mut max_static_diff = 0u8;
    let mut min_y = 255u8;
    let mut max_y = 0u8;
    'hud: for dy in -1..=2i32 {
        let yy = (yi + dy).clamp(0, h as i32 - 1) as usize;
        let row = yy * w;
        for dx in -1..=2i32 {
            let xx = (xi + dx).clamp(0, w as i32 - 1) as usize;
            let va = ay[row + xx];
            let d = va.abs_diff(by[row + xx]);
            if d > max_static_diff {
                max_static_diff = d;
                if max_static_diff >= 4 {
                    break 'hud;
                }
            }
            if va < min_y {
                min_y = va;
            }
            if va > max_y {
                max_y = va;
            }
        }
    }
    if max_static_diff < 4 && max_y.saturating_sub(min_y) > 4 {
        return ((0.0, 0.0), t, 0.0, true, false);
    }

    let gx = ((px + 0.5) * 0.125 - 0.5).clamp(0.0, (mf.bw1 - 1) as f32);
    let gy = ((py + 0.5) * 0.125 - 0.5).clamp(0.0, (mf.bh1 - 1) as f32);
    let bx0 = gx.floor() as usize;
    let by0 = gy.floor() as usize;
    let bx1 = (bx0 + 1).min(mf.bw1 - 1);
    let by1 = (by0 + 1).min(mf.bh1 - 1);
    let fx = gx - bx0 as f32;
    let fy = gy - by0 as f32;

    let idxs = [
        (by0 * mf.bw1 + bx0, (1.0 - fx) * (1.0 - fy)),
        (by0 * mf.bw1 + bx1, fx * (1.0 - fy)),
        (by1 * mf.bw1 + bx0, (1.0 - fx) * fy),
        (by1 * mf.bw1 + bx1, fx * fy),
    ];

    let omt = 1.0 - t;
    let mut cands = [((0.0f32, 0.0f32), 0.0f32); 4];
    let mut best_w = -1.0f32;
    let mut best_v = (0.0f32, 0.0f32);
    for (k, &(idx, wsp)) in idxs.iter().enumerate() {
        let vm = mf.flow_m1[idx];
        let vx = vm.0 * 2.0;
        let vy = vm.1 * 2.0;
        let p0x = px - t * vx;
        let p0y = py - t * vy;
        let p1x = px + omt * vx;
        let p1y = py + omt * vy;
        let d0 = sample_bilinear_u8(ay, w, h, p0x, p0y) - sample_bilinear_u8(by, w, h, p1x, p1y);
        let d1 = sample_bilinear_u8(ay, w, h, p0x - 1.25, p0y + 1.25)
            - sample_bilinear_u8(by, w, h, p1x - 1.25, p1y + 1.25);
        let d2 = sample_bilinear_u8(ay, w, h, p0x + 1.25, p0y - 1.25)
            - sample_bilinear_u8(by, w, h, p1x + 1.25, p1y - 1.25);
        let err2 = (d0 * d0 + d1 * d1 + d2 * d2) * (1.0 / 3.0);
        let wt = wsp * (130.0 / (130.0 + err2));
        cands[k] = ((vx, vy), wt);
        if wt > best_w {
            best_w = wt;
            best_v = (vx, vy);
        }
    }

    let mut vx_acc = 0.0f32;
    let mut vy_acc = 0.0f32;
    let mut w_sum = 0.0f32;
    for &(cv, wt) in &cands {
        if (cv.0 - best_v.0).abs() + (cv.1 - best_v.1).abs() <= 2.5 {
            vx_acc += wt * cv.0;
            vy_acc += wt * cv.1;
            w_sum += wt;
        }
    }
    let v = if w_sum > 1e-6 {
        (vx_acc / w_sum, vy_acc / w_sum)
    } else {
        best_v
    };

    if v.0.abs() + v.1.abs() > 0.25 {
        let a0 = ay[yi as usize * w + xi as usize] as f32;
        let b0 = by[yi as usize * w + xi as usize] as f32;
        let ya = sample_bilinear_u8(ay, w, h, px - t * v.0, py - t * v.1);
        if (a0 - b0).abs() <= 2.0 && (a0 - ya).abs() > 12.0 {
            let xm = (xi - 1).max(0) as usize;
            let xp = (xi + 1).min(w as i32 - 1) as usize;
            let ym = (yi - 1).max(0) as usize;
            let yp = (yi + 1).min(h as i32 - 1) as usize;
            let axm = ay[yi as usize * w + xm] as f32;
            let axp = ay[yi as usize * w + xp] as f32;
            let aym = ay[ym * w + xi as usize] as f32;
            let ayp = ay[yp * w + xi as usize] as f32;
            let spatial_grad = (a0 - axm)
                .abs()
                .max((a0 - axp).abs())
                .max((a0 - aym).abs())
                .max((a0 - ayp).abs());
            if spatial_grad > 6.0 {
                let nbr = ay[yi as usize * w + xm].abs_diff(by[yi as usize * w + xm]) as u32
                    + ay[yi as usize * w + xp].abs_diff(by[yi as usize * w + xp]) as u32
                    + ay[ym * w + xi as usize].abs_diff(by[ym * w + xi as usize]) as u32
                    + ay[yp * w + xi as usize].abs_diff(by[yp * w + xi as usize]) as u32;
                if nbr <= 10 {
                    return ((0.0, 0.0), t, 0.0, true, false);
                }
            }
        }
    }

    let p0x = px - t * v.0;
    let p0y = py - t * v.1;
    let p1x = px + (1.0 - t) * v.0;
    let p1y = py + (1.0 - t) * v.1;

    let f_at_0 = sample_flow_l0(&mf.flow_f1, mf.bw1, mf.bh1, p0x, p0y);
    let b_at_f = sample_flow_l0(&mf.flow_b1, mf.bw1, mf.bh1, p0x + f_at_0.0, p0y + f_at_0.1);
    let perr_0 = (sample_bilinear_u8(ay, w, h, p0x, p0y)
        - sample_bilinear_u8(by, w, h, p0x + f_at_0.0, p0y + f_at_0.1))
    .abs();
    let perr_th0 = if f_at_0.0.hypot(f_at_0.1) < 1.5 { 17.85 } else { 51.0 };
    let err_0 = (f_at_0.0 + b_at_f.0).hypot(f_at_0.1 + b_at_f.1)
        + ((perr_0 - perr_th0).max(0.0) / 255.0) * 32.0;

    let b_at_1 = sample_flow_l0(&mf.flow_b1, mf.bw1, mf.bh1, p1x, p1y);
    let f_at_b = sample_flow_l0(&mf.flow_f1, mf.bw1, mf.bh1, p1x + b_at_1.0, p1y + b_at_1.1);
    let perr_1 = (sample_bilinear_u8(by, w, h, p1x, p1y)
        - sample_bilinear_u8(ay, w, h, p1x + b_at_1.0, p1y + b_at_1.1))
    .abs();
    let perr_th1 = if b_at_1.0.hypot(b_at_1.1) < 1.5 { 17.85 } else { 51.0 };
    let err_1 = (b_at_1.0 + f_at_b.0).hypot(b_at_1.1 + f_at_b.1)
        + ((perr_1 - perr_th1).max(0.0) / 255.0) * 32.0;

    let v_len = v.0.hypot(v.1);
    let occ_thresh = 3.5 + 0.15 * v_len;
    let occluded = err_0 > occ_thresh || err_1 > occ_thresh;
    let min_err = err_0.min(err_1);
    let max_err = err_0.max(err_1);
    let fb_lo = (occ_thresh * 0.80).max(2.8);
    let fb_span = (occ_thresh * 0.45).max(1.5);
    let mut fb = ((min_err - fb_lo) / fb_span).clamp(0.0, 1.0);
    if v_len > 2.5 && max_err > occ_thresh {
        let fb_fg = ((max_err - occ_thresh) / (occ_thresh * 0.5).max(2.0)).clamp(0.0, 1.0);
        fb = fb.max(fb_fg);
    }
    let rel = 1.0 - fb;
    let wt_b = if err_0 > occ_thresh && err_1 <= occ_thresh {
        let alpha = ((err_0 - occ_thresh) * 0.35).clamp(0.0, 1.0) * rel;
        t * (1.0 - alpha)
    } else if err_1 > occ_thresh && err_0 <= occ_thresh {
        let alpha = ((err_1 - occ_thresh) * 0.35).clamp(0.0, 1.0) * rel;
        t + (1.0 - t) * alpha
    } else {
        t
    };

    (v, wt_b, fb, false, occluded)
}

/// CPU fallback synthesis matching v2.5 modes (`none`, `sgsr`, `fsr1`, `tsr`).
#[allow(clippy::too_many_arguments)]
pub fn synthesize_frame_into(
    a: &Frame,
    b: &Frame,
    mf: Option<&MotionField>,
    t: f32,
    dt_hist: f32,
    is_pass_b: bool,
    mode: UpscaleMode,
    sharpness: f32,
    mut tsr_hist: Option<&mut CpuTsrHistory>,
    out: &mut Frame,
) {
    let (sw, sh) = (a.w, a.h);
    let (ow, oh) = (out.w, out.h);
    let needed = nv12_size(ow, oh);
    if out.data.len() != needed {
        out.data.resize(needed, 0);
    }

    if !is_pass_b && mf.is_some_and(|m| m.is_scene_cut) {
        let use_b = t > 0.5;
        let src = if use_b { b } else { a };
        if let Some(h) = tsr_hist.as_deref_mut() {
            h.valid = false;
        }
        synthesize_frame_into(src, src, None, 0.0, 0.0, true, mode, sharpness, tsr_hist, out);
        return;
    }

    let ay = a.y();
    let by = b.y();
    let auv = a.uv();
    let buv = b.uv();
    let scw = sw / 2;
    let sch = sh / 2;
    let ocw = ow / 2;
    let och = oh / 2;
    let scale_x = sw as f32 / ow as f32;
    let scale_y = sh as f32 / oh as f32;
    let use_spatial = mode != UpscaleMode::None || ow != sw || oh != sh;
    let use_ring_sharpen = mode == UpscaleMode::Sgsr || mode == UpscaleMode::Tsr;

    let mut curr_y = vec![0.0f32; ow * oh];
    let mut curr_uv = vec![(128.0f32, 128.0f32); ocw * och];

    // Pass 1: spatial + flow-warped synthesis
    curr_y.par_chunks_mut(ow).enumerate().for_each(|(oy, row)| {
        let py = (oy as f32 + 0.5) * scale_y - 0.5;
        for (ox, dst) in row.iter_mut().enumerate() {
            let px = (ox as f32 + 0.5) * scale_x - 0.5;
            if is_pass_b {
                let src_y = if t > 0.5 { by } else { ay };
                let sampler = |sx: f32, sy: f32| sample_bilinear_u8(src_y, sw, sh, sx, sy);
                *dst = if use_spatial {
                    upscale::sample_edge_12tap(&sampler, px, py, sharpness, use_ring_sharpen)
                } else {
                    sampler(px, py)
                };
            } else {
                let mf_ref = mf.expect("motion field required for Pass A");
                let (v, wt_b, fb, is_hud, _) = eval_flow_full(ay, by, sw, sh, mf_ref, px, py, t);
                let sampler = |sx: f32, sy: f32| -> f32 {
                    if is_hud {
                        let ya = sample_bilinear_u8(ay, sw, sh, sx, sy);
                        let yb = sample_bilinear_u8(by, sw, sh, sx, sy);
                        ya * (1.0 - t) + yb * t
                    } else {
                        let ya = sample_bilinear_u8(ay, sw, sh, sx - t * v.0, sy - t * v.1);
                        let yb = sample_bilinear_u8(by, sw, sh, sx + (1.0 - t) * v.0, sy + (1.0 - t) * v.1);
                        let mc = ya * (1.0 - wt_b) + yb * wt_b;
                        let mut fb_eff = fb;
                        let d_mc = (ya - yb).abs();
                        if (wt_b - t).abs() < 0.20 && d_mc > 36.0 {
                            fb_eff = fb_eff.max(((d_mc - 36.0) / 36.0).clamp(0.0, 1.0));
                        }
                        if fb_eff <= 0.001 {
                            mc
                        } else {
                            let coloc = sample_bilinear_u8(ay, sw, sh, sx, sy) * (1.0 - t)
                                + sample_bilinear_u8(by, sw, sh, sx, sy) * t;
                            mc * (1.0 - fb_eff) + coloc * fb_eff
                        }
                    }
                };
                *dst = if use_spatial {
                    upscale::sample_edge_12tap(&sampler, px, py, sharpness, use_ring_sharpen)
                } else {
                    sampler(px, py)
                };
            }
        }
    });

    curr_uv.par_chunks_mut(ocw).enumerate().for_each(|(cy, row)| {
        let py = (cy as f32 * 2.0 + 1.0) * scale_y - 0.5;
        let sy = (cy as f32 + 0.5) * (sch as f32 / och as f32) - 0.5;
        for (cx, dst) in row.iter_mut().enumerate() {
            let px = (cx as f32 * 2.0 + 1.0) * scale_x - 0.5;
            let sx = (cx as f32 + 0.5) * (scw as f32 / ocw as f32) - 0.5;
            if is_pass_b {
                let src_uv = if t > 0.5 { buv } else { auv };
                *dst = sample_bilinear_uv(src_uv, scw, sch, sx, sy);
            } else {
                let mf_ref = mf.expect("motion field required for Pass A");
                let (v, wt_b, fb, is_hud, _) = eval_flow_full(ay, by, sw, sh, mf_ref, px, py, t);
                *dst = if is_hud {
                    let (ua, va) = sample_bilinear_uv(auv, scw, sch, sx, sy);
                    let (ub, vb) = sample_bilinear_uv(buv, scw, sch, sx, sy);
                    (ua * (1.0 - t) + ub * t, va * (1.0 - t) + vb * t)
                } else {
                    let (ua, va) = sample_bilinear_uv(auv, scw, sch, sx - t * v.0 * 0.5, sy - t * v.1 * 0.5);
                    let (ub, vb) = sample_bilinear_uv(buv, scw, sch, sx + (1.0 - t) * v.0 * 0.5, sy + (1.0 - t) * v.1 * 0.5);
                    let mc = (ua * (1.0 - wt_b) + ub * wt_b, va * (1.0 - wt_b) + vb * wt_b);
                    let mut fb_eff = fb;
                    let d_uv = (ua - ub).hypot(va - vb);
                    if (wt_b - t).abs() < 0.20 && d_uv > 15.0 {
                        fb_eff = fb_eff.max(((d_uv - 15.0) / 15.0).clamp(0.0, 1.0));
                    }
                    if fb_eff <= 0.001 {
                        mc
                    } else {
                        let (cu0, cv0) = sample_bilinear_uv(auv, scw, sch, sx, sy);
                        let (cu1, cv1) = sample_bilinear_uv(buv, scw, sch, sx, sy);
                        let coloc = (cu0 * (1.0 - t) + cu1 * t, cv0 * (1.0 - t) + cv1 * t);
                        (
                            mc.0 * (1.0 - fb_eff) + coloc.0 * fb_eff,
                            mc.1 * (1.0 - fb_eff) + coloc.1 * fb_eff,
                        )
                    }
                };
            }
        }
    });

    // Optional TSR temporal accumulation with 3x3 YCoCg clamping
    if mode == UpscaleMode::Tsr {
        if let Some(hist) = tsr_hist {
            upscale::apply_tsr_temporal(
                a,
                b,
                mf,
                t,
                dt_hist,
                is_pass_b,
                ow,
                oh,
                &mut curr_y,
                &mut curr_uv,
                hist,
            );
        }
    }

    let (out_y, out_uv) = out.data.split_at_mut(ow * oh);
    upscale::write_luma_plane(
        &curr_y,
        ow,
        oh,
        mode == UpscaleMode::Fsr1,
        sharpness,
        out_y,
    );

    for (i, &(u, v)) in curr_uv.iter().enumerate() {
        out_uv[i * 2] = u.round().clamp(0.0, 255.0) as u8;
        out_uv[i * 2 + 1] = v.round().clamp(0.0, 255.0) as u8;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blank_frame(w: usize, h: usize, val: u8) -> Frame {
        let mut f = Frame::new_zeroed(w, h);
        f.y_mut().fill(val);
        f.uv_mut().fill(128);
        f
    }

    #[test]
    fn static_identical_frames() {
        let a = blank_frame(1920, 1080, 100);
        let b = a.clone();
        assert!(frame_is_static(&a, &b));
    }

    #[test]
    fn static_uniform_pm1_noise() {
        let a = blank_frame(1920, 1080, 100);
        let mut b = a.clone();
        for y in 0..1080 {
            for x in 0..1920 {
                if ((x / 4 + y / 4) % 5) == 0 {
                    let delta = if ((x + y) & 1) == 0 { 1i16 } else { -1i16 };
                    let idx = y * 1920 + x;
                    b.y_mut()[idx] = (a.y()[idx] as i16 + delta) as u8;
                }
            }
        }
        assert!(frame_is_static(&a, &b));
    }

    #[test]
    fn not_static_small_24x24_moving_patch() {
        let a = blank_frame(1920, 1080, 100);
        let mut b_in = a.clone();
        for y in 100..124 {
            for x in 100..124 {
                b_in.y_mut()[y * 1920 + x] = 160;
            }
        }
        assert!(!frame_is_static(&a, &b_in));

        let mut b_edge = a.clone();
        for y in 52..76 {
            for x in 52..76 {
                b_edge.y_mut()[y * 1920 + x] = 160;
            }
        }
        assert!(!frame_is_static(&a, &b_edge));
    }

    #[test]
    fn not_static_global_brightness_shift_3() {
        let a = blank_frame(1920, 1080, 100);
        let b = blank_frame(1920, 1080, 103);
        assert!(!frame_is_static(&a, &b));
    }

    #[test]
    fn scene_cut_gate_triggers_on_cut_not_pan() {
        let a = vec![40u8; 240 * 135];
        let b_cut = vec![200u8; 240 * 135];
        assert!(detect_scene_cut_l3(&a, &b_cut));

        let mut p0 = vec![0u8; 240 * 135];
        let mut p1 = vec![0u8; 240 * 135];
        for y in 0..135 {
            for x in 0..240 {
                p0[y * 240 + x] = ((x * 3) % 256) as u8;
                p1[y * 240 + x] = ((((x + 4) % 240) * 3) % 256) as u8;
            }
        }
        assert!(!detect_scene_cut_l3(&p0, &p1));

        let mut h0 = vec![20u8; 240 * 135];
        let mut h1 = vec![220u8; 240 * 135];
        for i in 0..h0.len() / 2 {
            h0[i] = 220;
            h1[i] = 20;
        }
        assert!(detect_scene_cut_l3(&h0, &h1));
    }
}
