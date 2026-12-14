//! Native v2.0 motion-compensated frame interpolation & upscaling (NV12, CPU fallback):
//!   1. Contiguous NV12 frame layout (Y plane + interleaved UV plane, 1.5 bytes/px) with zero-alloc read_into
//!   2. 4-level Luma-only pyramid (L0 1/1 -> L1 1/2 -> L2 1/4 -> L3 1/8)
//!   3. Hard Scene-Cut Gate on 1/8 Luma level (MAD + 16-bin Luma histogram diff)
//!   4. 5x5 24-bit Census Transform + Hamming distance matching (`count_ones`)
//!   5. Coarse-to-fine Bidirectional Flow (`F_0to1`, `F_1to0`) solved up to 1/2 resolution (`L1`) with sub-pixel parabolic fit
//!   6. Fused Warp: Joint-Bilateral Flow Upsample guided by full-res Luma edges, Forward-Backward Occlusion Mask,
//!      4x4 Static-Region / HUD Lock, and optional Edge-Directed Upscale + CAS sharpening

use rayon::prelude::*;
use std::io::{self, Read, Write};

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
/// Requires both whole-frame mean abs diff < 0.25 AND every 64x64 tile mean <= 1.5
/// so a small moving object on a static background is not frozen.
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

const RANGE_L3: i32 = 6; // +-6 px at 1/8 scale = +-48 px at full resolution
const CENSUS_DEADZONE: i32 = 1; // reject +-1 quantization flicker while preserving gentle gradients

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

/// 4x4 packed 3x3 Census Hamming matching cost (`count_ones(c0 ^ c1)`) around block `(bx, by)`.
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
fn reg_cost(hamming: u32, v: (i32, i32), med: (i32, i32), lambda: u32) -> u32 {
    if hamming == u32::MAX {
        return u32::MAX;
    }
    let smooth = lambda * (v.0.abs_diff(med.0) + v.1.abs_diff(med.1));
    hamming.saturating_add(smooth)
}

fn coarse_dir_l3(ca: &[u32], cb: &[u32], w: usize, h: usize) -> (Vec<(i32, i32)>, usize, usize) {
    let bw = w.div_ceil(4);
    let bh = h.div_ceil(4);
    let vecs = (0..bw * bh)
        .into_par_iter()
        .map(|i| {
            let (bi, bj) = (i % bw, i / bw);
            let (bx, by) = (bi * 4, bj * 4);
            let mut best = (0, 0);
            let mut best_cost = census_hamming_4x4(ca, cb, w, h, bx, by, 0, 0);
            for vy in -RANGE_L3..=RANGE_L3 {
                for vx in -RANGE_L3..=RANGE_L3 {
                    if vx == 0 && vy == 0 {
                        continue;
                    }
                    let s = census_hamming_4x4(ca, cb, w, h, bx, by, vx, vy);
                    if s == u32::MAX {
                        continue;
                    }
                    let pen = 2 * (vx.unsigned_abs() + vy.unsigned_abs());
                    let c = s.saturating_add(pen);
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
                let c = reg_cost(
                    census_hamming_4x4(ca, cb, w, h, bx, by, cand.0, cand.1),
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
            for (dx, dy) in [(-2, 0), (2, 0), (0, -2), (0, 2)] {
                let v = (seed.0 + dx, seed.1 + dy);
                let c = reg_cost(census_hamming_4x4(ca, cb, w, h, bx, by, v.0, v.1), v, med, 4);
                if c < best_cost {
                    best_cost = c;
                    best = v;
                }
            }
            let seed1 = best;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let v = (seed1.0 + dx, seed1.1 + dy);
                    let c = reg_cost(census_hamming_4x4(ca, cb, w, h, bx, by, v.0, v.1), v, med, 4);
                    if c < best_cost {
                        best_cost = c;
                        best = v;
                    }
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
                let mut best_cost = reg_cost(
                    census_hamming_4x4(ca, cb, w, h, bx, by, c0.0, c0.1),
                    c0,
                    med,
                    4,
                );
                let jcands = [vn, vs, vw, ve, (0, 0)];
                for (k, &cand) in jcands.iter().enumerate() {
                    if cand == c0 || jcands[..k].contains(&cand) {
                        continue;
                    }
                    let c = reg_cost(
                        census_hamming_4x4(ca, cb, w, h, bx, by, cand.0, cand.1),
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
                for dy in -1..=1 {
                    for dx in -1..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let v = (seed.0 + dx, seed.1 + dy);
                        let c =
                            reg_cost(census_hamming_4x4(ca, cb, w, h, bx, by, v.0, v.1), v, med, 4);
                        if c < best_cost {
                            best_cost = c;
                            best = v;
                        }
                    }
                }
                best
            })
            .collect();
    }

    (cur, bw, bh)
}

/// Parabolic sub-pixel polish at L1 (`1/2` resolution) using 4 cardinal Census costs.
fn subpixel_polish_l1(
    ca: &[u32],
    cb: &[u32],
    w: usize,
    h: usize,
    flow: &[(i32, i32)],
    bw: usize,
    bh: usize,
) -> Vec<(f32, f32)> {
    (0..bw * bh)
        .into_par_iter()
        .map(|i| {
            let (bi, bj) = (i % bw, i / bw);
            let (bx, by) = (bi * 4, bj * 4);
            let v = flow[i];
            if v == (0, 0) {
                return (0.0, 0.0);
            }
            let c0 = census_hamming_4x4(ca, cb, w, h, bx, by, v.0, v.1);
            if c0 == u32::MAX {
                return (v.0 as f32, v.1 as f32);
            }
            let cl = census_hamming_4x4(ca, cb, w, h, bx, by, v.0 - 1, v.1);
            let cr = census_hamming_4x4(ca, cb, w, h, bx, by, v.0 + 1, v.1);
            let cu = census_hamming_4x4(ca, cb, w, h, bx, by, v.0, v.1 - 1);
            let cd = census_hamming_4x4(ca, cb, w, h, bx, by, v.0, v.1 + 1);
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

/// Symmetric 4x4 packed 3x3 Census Hamming cost at midpoint `(bx, by)` in L1 pixels.
#[inline]
#[allow(clippy::too_many_arguments)]
fn census_sym_hamming_4x4(
    ca: &[u32],
    cb: &[u32],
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
    s
}

/// Solves symmetric midpoint flow at L1 (`1/2` res) by advecting F_0to1 and -F_1to0 + Jacobi + sub-pixel polish.
#[allow(clippy::too_many_arguments)]
fn solve_midpoint_l1(
    ca: &[u32],
    cb: &[u32],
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
            // Advect F from A to midpoint and B from B to midpoint (1 L1 block = 4 L1 px -> /8 for half-step)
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
                let s = census_sym_hamming_4x4(ca, cb, w, h, bx, by, cand.0, cand.1);
                if s < best_cost {
                    best_cost = s;
                    best = cand;
                }
            }
            best
        })
        .collect();

    // 1 Jacobi spatial propagation + +-1 diamond polish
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
                census_sym_hamming_4x4(ca, cb, w, h, bx, by, c0.0, c0.1),
                c0,
                med,
                4,
            );
            for cand in [vn, vs, vw, ve, (0, 0)] {
                if cand == c0 {
                    continue;
                }
                let c = reg_cost(
                    census_sym_hamming_4x4(ca, cb, w, h, bx, by, cand.0, cand.1),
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
                    census_sym_hamming_4x4(ca, cb, w, h, bx, by, v.0, v.1),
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

    // Parabolic subpixel polish on symmetric cost
    (0..bw * bh)
        .into_par_iter()
        .map(|i| {
            let (bi, bj) = (i % bw, i / bw);
            let (bx, by) = (bi * 4, bj * 4);
            let v = mid[i];
            if v == (0, 0) {
                return (0.0, 0.0);
            }
            let c0 = census_sym_hamming_4x4(ca, cb, w, h, bx, by, v.0, v.1);
            if c0 == u32::MAX {
                return (v.0 as f32, v.1 as f32);
            }
            let cl = census_sym_hamming_4x4(ca, cb, w, h, bx, by, v.0 - 1, v.1);
            let cr = census_sym_hamming_4x4(ca, cb, w, h, bx, by, v.0 + 1, v.1);
            let cu = census_sym_hamming_4x4(ca, cb, w, h, bx, by, v.0, v.1 - 1);
            let cd = census_sym_hamming_4x4(ca, cb, w, h, bx, by, v.0, v.1 + 1);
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

    // Forward flow F_0to1: L3 -> L2 -> L1 (stop at 1/2 resolution)
    let (f3, bw3, bh3) = coarse_dir_l3(&ca3, &cb3, w3, h3);
    let (f2, bw2, bh2) = refine_dir_level(&ca2, &cb2, w2, h2, &f3, bw3, bh3, 1);
    let (f1_i, _, _) = refine_dir_level(&ca1, &cb1, w1, h1, &f2, bw2, bh2, 1);
    let flow_f1 = subpixel_polish_l1(&ca1, &cb1, w1, h1, &f1_i, bw1, bh1);

    // Backward flow F_1to0: L3 -> L2 -> L1 (stop at 1/2 resolution)
    let (b3_f, _, _) = coarse_dir_l3(&cb3, &ca3, w3, h3);
    let (b2_f, _, _) = refine_dir_level(&cb2, &ca2, w2, h2, &b3_f, bw3, bh3, 1);
    let (b1_i, _, _) = refine_dir_level(&cb1, &ca1, w1, h1, &b2_f, bw2, bh2, 1);
    let flow_b1 = subpixel_polish_l1(&cb1, &ca1, w1, h1, &b1_i, bw1, bh1);

    // Midpoint flow aligned at t=0.5 on L1
    let flow_m1 = solve_midpoint_l1(&ca1, &cb1, w1, h1, &f1_i, &b1_i, bw1, bh1);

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
fn sample_flow_l0(flow: &[(f32, f32)], bw1: usize, bh1: usize, px: f32, py: f32) -> (f32, f32) {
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
    (tx * 2.0, ty * 2.0) // L1 px -> L0 px
}

/// Joint-bilateral upsample of 1/2-res bidirectional flow to full-res `(px, py)` guided by Luma edges,
/// plus forward-backward occlusion mask and 4x4 static HUD lock.
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_flow_and_weight(
    ay: &[u8],
    by: &[u8],
    w: usize,
    h: usize,
    mf: &MotionField,
    px: f32,
    py: f32,
    t: f32,
) -> ((f32, f32), f32, bool) {
    let xi = (px.round() as i32).clamp(0, w as i32 - 1);
    let yi = (py.round() as i32).clamp(0, h as i32 - 1);

    // 4x4 neighborhood Static-Region / HUD Lock (only lock textured/edge static regions so moving objects over flat backgrounds are never erased)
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
        return ((0.0, 0.0), t, true);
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

    let mut vx_acc = 0.0f32;
    let mut vy_acc = 0.0f32;
    let mut w_sum = 0.0f32;
    for &(idx, wsp) in &idxs {
        let vm = mf.flow_m1[idx];
        let vx = vm.0 * 2.0;
        let vy = vm.1 * 2.0;
        let ya = sample_bilinear_u8(ay, w, h, px - t * vx, py - t * vy);
        let yb = sample_bilinear_u8(by, w, h, px + (1.0 - t) * vx, py + (1.0 - t) * vy);
        let diff = ya - yb;
        let wt = wsp * (25.0 / (25.0 + diff * diff));
        vx_acc += wt * vx;
        vy_acc += wt * vy;
        w_sum += wt;
    }
    let v = if w_sum > 1e-6 {
        (vx_acc / w_sum, vy_acc / w_sum)
    } else {
        (0.0, 0.0)
    };

    // Thin 1-2px static HUD glyph guard: require actual spatial edge at (xi, yi) so moving objects over flat backgrounds are never erased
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
                    return ((0.0, 0.0), t, true);
                }
            }
        }
    }

    // Bidirectional forward-backward occlusion consistency check
    let p0x = px - t * v.0;
    let p0y = py - t * v.1;
    let p1x = px + (1.0 - t) * v.0;
    let p1y = py + (1.0 - t) * v.1;

    let f_at_0 = sample_flow_l0(&mf.flow_f1, mf.bw1, mf.bh1, p0x, p0y);
    let b_at_f = sample_flow_l0(&mf.flow_b1, mf.bw1, mf.bh1, p0x + f_at_0.0, p0y + f_at_0.1);
    let err_0 = (f_at_0.0 + b_at_f.0).hypot(f_at_0.1 + b_at_f.1);

    let b_at_1 = sample_flow_l0(&mf.flow_b1, mf.bw1, mf.bh1, p1x, p1y);
    let f_at_b = sample_flow_l0(&mf.flow_f1, mf.bw1, mf.bh1, p1x + b_at_1.0, p1y + b_at_1.1);
    let err_1 = (b_at_1.0 + f_at_b.0).hypot(b_at_1.1 + f_at_b.1);

    let occ_thresh = 3.5 + 0.15 * v.0.hypot(v.1);
    let wt_b = if err_0 > occ_thresh && err_1 <= occ_thresh {
        0.0 // Occluded in Frame 1 -> sample exclusively from Frame 0
    } else if err_1 > occ_thresh && err_0 <= occ_thresh {
        1.0 // Occluded in Frame 0 -> sample exclusively from Frame 1
    } else if err_0 > occ_thresh && err_1 > occ_thresh {
        if err_0 > err_1 + 1.5 {
            0.0
        } else if err_1 > err_0 + 1.5 {
            1.0
        } else {
            t
        }
    } else {
        t
    };

    (v, wt_b, false)
}

#[inline]
fn cas_sharpen(c: f32, n: f32, s: f32, w: f32, e: f32, strength: f32) -> f32 {
    let min_g = c.min(n.min(s.min(w.min(e))));
    let max_g = c.max(n.max(s.max(w.max(e))));
    let amp = (min_g.min(255.0 - max_g) / max_g.max(1.0)).clamp(0.0, 1.0);
    let wt = -amp.sqrt() * strength;
    ((c + wt * (n + s + w + e)) / (1.0 + 4.0 * wt)).clamp(0.0, 255.0)
}

/// Interpolate (and optionally spatially upscale + CAS sharpen) directly into a pre-allocated NV12 `Frame`.
pub fn interpolate_at_into(a: &Frame, b: &Frame, mf: &MotionField, t: f32, out: &mut Frame) {
    let (sw, sh) = (a.w, a.h);
    let (ow, oh) = (out.w, out.h);
    let needed = nv12_size(ow, oh);
    if out.data.len() != needed {
        out.data.resize(needed, 0);
    }
    let upscale = ow > sw || oh > sh;
    let scale_x = sw as f32 / ow as f32;
    let scale_y = sh as f32 / oh as f32;

    if mf.is_scene_cut {
        let src = if t <= 0.5 { a } else { b };
        if ow == sw && oh == sh {
            out.data.copy_from_slice(&src.data);
        } else {
            upscale_into(src, out);
        }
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

    let (out_y, out_uv) = out.data.split_at_mut(ow * oh);

    // Luma pass
    out_y.par_chunks_mut(ow).enumerate().for_each(|(oy, row)| {
        let py = (oy as f32 + 0.5) * scale_y - 0.5;
        for (ox, dst) in row.iter_mut().enumerate() {
            let px = (ox as f32 + 0.5) * scale_x - 0.5;
            let (v, wt_b, is_hud) = eval_flow_and_weight(ay, by, sw, sh, mf, px, py, t);
            let sample_at = |sx: f32, sy: f32| -> f32 {
                if is_hud {
                    let ya = sample_bilinear_u8(ay, sw, sh, sx, sy);
                    let yb = sample_bilinear_u8(by, sw, sh, sx, sy);
                    ya * (1.0 - t) + yb * t
                } else {
                    let ya = sample_bilinear_u8(ay, sw, sh, sx - t * v.0, sy - t * v.1);
                    let yb =
                        sample_bilinear_u8(by, sw, sh, sx + (1.0 - t) * v.0, sy + (1.0 - t) * v.1);
                    ya * (1.0 - wt_b) + yb * wt_b
                }
            };
            let val = if upscale {
                let c = sample_at(px, py);
                let n = sample_at(px, py - scale_y);
                let s = sample_at(px, py + scale_y);
                let w_s = sample_at(px - scale_x, py);
                let e_s = sample_at(px + scale_x, py);
                cas_sharpen(c, n, s, w_s, e_s, 0.14)
            } else {
                sample_at(px, py)
            };
            *dst = val.round().clamp(0.0, 255.0) as u8;
        }
    });

    // Interleaved UV chroma pass
    out_uv
        .par_chunks_mut(ocw * 2)
        .enumerate()
        .take(och)
        .for_each(|(cy, row)| {
            let py = (cy as f32 * 2.0 + 1.0) * scale_y - 0.5;
            let sy = (cy as f32 + 0.5) * (sch as f32 / och as f32) - 0.5;
            for cx in 0..ocw {
                let px = (cx as f32 * 2.0 + 1.0) * scale_x - 0.5;
                let sx = (cx as f32 + 0.5) * (scw as f32 / ocw as f32) - 0.5;
                let (v, wt_b, is_hud) = eval_flow_and_weight(ay, by, sw, sh, mf, px, py, t);
                let (u, vv) = if is_hud {
                    let (ua, va) = sample_bilinear_uv(auv, scw, sch, sx, sy);
                    let (ub, vb) = sample_bilinear_uv(buv, scw, sch, sx, sy);
                    (ua * (1.0 - t) + ub * t, va * (1.0 - t) + vb * t)
                } else {
                    let (ua, va) = sample_bilinear_uv(
                        auv,
                        scw,
                        sch,
                        sx - t * v.0 * 0.5,
                        sy - t * v.1 * 0.5,
                    );
                    let (ub, vb) = sample_bilinear_uv(
                        buv,
                        scw,
                        sch,
                        sx + (1.0 - t) * v.0 * 0.5,
                        sy + (1.0 - t) * v.1 * 0.5,
                    );
                    (ua * (1.0 - wt_b) + ub * wt_b, va * (1.0 - wt_b) + vb * wt_b)
                };
                row[cx * 2] = u.round().clamp(0.0, 255.0) as u8;
                row[cx * 2 + 1] = vv.round().clamp(0.0, 255.0) as u8;
            }
        });
}

/// Spatial edge-aware upscale + CAS sharpening of a single NV12 frame into `out`.
pub fn upscale_into(src: &Frame, out: &mut Frame) {
    let (sw, sh) = (src.w, src.h);
    let (ow, oh) = (out.w, out.h);
    let needed = nv12_size(ow, oh);
    if out.data.len() != needed {
        out.data.resize(needed, 0);
    }
    if ow == sw && oh == sh {
        out.data.copy_from_slice(&src.data);
        return;
    }
    let scale_x = sw as f32 / ow as f32;
    let scale_y = sh as f32 / oh as f32;
    let sy_plane = src.y();
    let suv = src.uv();
    let scw = sw / 2;
    let sch = sh / 2;
    let ocw = ow / 2;
    let och = oh / 2;
    let (out_y, out_uv) = out.data.split_at_mut(ow * oh);

    out_y.par_chunks_mut(ow).enumerate().for_each(|(oy, row)| {
        let py = (oy as f32 + 0.5) * scale_y - 0.5;
        for (ox, dst) in row.iter_mut().enumerate() {
            let px = (ox as f32 + 0.5) * scale_x - 0.5;
            let c = sample_bilinear_u8(sy_plane, sw, sh, px, py);
            let n = sample_bilinear_u8(sy_plane, sw, sh, px, py - scale_y);
            let s = sample_bilinear_u8(sy_plane, sw, sh, px, py + scale_y);
            let w_s = sample_bilinear_u8(sy_plane, sw, sh, px - scale_x, py);
            let e_s = sample_bilinear_u8(sy_plane, sw, sh, px + scale_x, py);
            *dst = cas_sharpen(c, n, s, w_s, e_s, 0.14).round().clamp(0.0, 255.0) as u8;
        }
    });

    out_uv
        .par_chunks_mut(ocw * 2)
        .enumerate()
        .take(och)
        .for_each(|(cy, row)| {
            let sy = (cy as f32 + 0.5) * (sch as f32 / och as f32) - 0.5;
            for cx in 0..ocw {
                let sx = (cx as f32 + 0.5) * (scw as f32 / ocw as f32) - 0.5;
                let (u, vv) = sample_bilinear_uv(suv, scw, sch, sx, sy);
                row[cx * 2] = u.round().clamp(0.0, 255.0) as u8;
                row[cx * 2 + 1] = vv.round().clamp(0.0, 255.0) as u8;
            }
        });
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

        // Same histogram shifted spatially -> not a cut
        let mut p0 = vec![0u8; 240 * 135];
        let mut p1 = vec![0u8; 240 * 135];
        for y in 0..135 {
            for x in 0..240 {
                p0[y * 240 + x] = ((x * 3) % 256) as u8;
                p1[y * 240 + x] = ((((x + 4) % 240) * 3) % 256) as u8;
            }
        }
        assert!(!detect_scene_cut_l3(&p0, &p1));

        // Same-histogram cut (e.g. inverted halves) with high MAD > 40
        let mut h0 = vec![20u8; 240 * 135];
        let mut h1 = vec![220u8; 240 * 135];
        for i in 0..h0.len() / 2 {
            h0[i] = 220;
            h1[i] = 20;
        }
        assert!(detect_scene_cut_l3(&h0, &h1));
    }
}
