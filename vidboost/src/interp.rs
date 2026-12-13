//! Native motion-compensated frame interpolation (V3):
//!   1. 4-level luma pyramid (L0 full, L1 1/2, L2 1/4, L3 1/8)
//!   2. Coarse-to-fine Bidirectional Flow (F: A->B and B: B->A) up to L1 (4x4 L1 = 8x8 L0)
//!      with overlapping 6x6 patch SAD, neighbor propagation, and smoothness regularization
//!   3. L0 4x4 grid Symmetric Midpoint Flow (M) in 1/4-pixel (fp4) precision,
//!      seeded from F, -B, advected F/-B, and refined with Jacobi neighbor + sub-pixel polish
//!   4. Edge-aware Joint-Bilateral + Error-Weighted AOBMC & Bidirectional Occlusion Resolution
use rayon::prelude::*;
use std::io::{self, Read, Write};

#[derive(Clone)]
pub struct Frame {
    pub y: Vec<u8>,
    pub u: Vec<u8>,
    pub v: Vec<u8>,
    pub w: usize,
    pub h: usize,
}

impl Frame {
    pub fn read<R: Read>(r: &mut R, w: usize, h: usize) -> io::Result<Option<Frame>> {
        let mut y = vec![0u8; w * h];
        let mut u = vec![0u8; (w / 2) * (h / 2)];
        let mut v = vec![0u8; (w / 2) * (h / 2)];
        for p in [&mut y, &mut u, &mut v] {
            match r.read_exact(p) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
                Err(e) => return Err(e),
            }
        }
        Ok(Some(Frame { y, u, v, w, h }))
    }
    pub fn write<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(&self.y)?;
        w.write_all(&self.u)?;
        w.write_all(&self.v)
    }
}

pub struct MotionField {
    pub vecs: Vec<(i32, i32)>, // L0 midpoint flow in 1/4-px (fp4) on 4x4 grid
    pub errs: Vec<u16>,        // per-4x4-cell symmetric SAD/px
    pub bw_n: usize,           // L0 4x4 grid width
    pub bh_n: usize,           // L0 4x4 grid height
    pub flow_f1: Vec<(i32, i32)>, // L1 forward flow (in L1 px) on 4x4 L1 grid (= 8x8 L0)
    pub err_f1: Vec<u16>,
    pub flow_b1: Vec<(i32, i32)>, // L1 backward flow (in L1 px) on 4x4 L1 grid
    pub err_b1: Vec<u16>,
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
            let d = a.y[row + x].abs_diff(b.y[row + x]) as u32;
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

#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn sad_6x6_interior_sse2(a_ptr: *const u8, b_ptr: *const u8, w: usize) -> u32 {
    use std::arch::x86_64::*;
    let mask = _mm_cvtsi64_si128(0x0000_FFFF_FFFF_FFFFi64);
    let mut acc = _mm_setzero_si128();
    for r in 0..6 {
        let off = r * w;
        let va = _mm_and_si128(_mm_loadl_epi64(a_ptr.add(off) as *const __m128i), mask);
        let vb = _mm_and_si128(_mm_loadl_epi64(b_ptr.add(off) as *const __m128i), mask);
        acc = _mm_add_epi32(acc, _mm_sad_epu8(va, vb));
    }
    _mm_cvtsi128_si32(acc) as u32
}

const BS_L0: usize = 4; // 4x4 flow grid at L0
const RANGE_L3: i32 = 6; // +-6 px at 1/8 scale = +-48 px at full resolution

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

/// Overlapping 6x6 directional SAD centered around 4x4 cell `(bx, by)`.
/// Requires core 4x4 to be in bounds; halo 1 px clamps cleanly to image border.
#[inline]
#[allow(clippy::too_many_arguments)]
fn sad_dir_6x6(
    a: &[u8],
    b: &[u8],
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
    let cx1 = (bxi + 4).min(wi);
    let cy1 = (byi + 4).min(hi);
    let cw = (cx1 - bxi).max(1);
    let ch = (cy1 - byi).max(1);
    let b0x = bxi + vx;
    let b0y = byi + vy;
    if b0x < 0 || b0y < 0 || b0x + cw > wi || b0y + ch > hi {
        return u32::MAX;
    }
    #[cfg(target_arch = "x86_64")]
    if bxi >= 1 && bxi + 7 <= wi && byi >= 1 && byi + 5 <= hi
        && b0x >= 1 && b0x + 7 <= wi && b0y >= 1 && b0y + 5 <= hi
    {
        let a_off = (byi - 1) as usize * w + (bxi - 1) as usize;
        let b_off = (b0y - 1) as usize * w + (b0x - 1) as usize;
        // SAFETY: Bounds above ensure 6 rows starting at a_off/b_off have >= 8 bytes up to row 5+2,
        // and we checked +7 <= wi so even the 6th row (+0..+7) stays strictly inside slice.
        return unsafe { sad_6x6_interior_sse2(a.as_ptr().add(a_off), b.as_ptr().add(b_off), w) };
    }
    let mut s = 0u32;
    for r in -1..5i32 {
        let ay = (byi + r).clamp(0, hi - 1) as usize;
        let byp = (b0y + r).clamp(0, hi - 1) as usize;
        let ra = ay * w;
        let rb = byp * w;
        for c in -1..5i32 {
            let ax = (bxi + c).clamp(0, wi - 1) as usize;
            let bxp = (b0x + c).clamp(0, wi - 1) as usize;
            s += (a[ra + ax] as i32 - b[rb + bxp] as i32).unsigned_abs();
        }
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
fn reg_cost_dir(sad: u32, v: (i32, i32), med: (i32, i32), lambda: u32) -> u32 {
    if sad == u32::MAX {
        return u32::MAX;
    }
    let smooth = lambda * (v.0.abs_diff(med.0) + v.1.abs_diff(med.1));
    let zero_tie = v.0.unsigned_abs() + v.1.unsigned_abs();
    sad.saturating_add(smooth).saturating_add(zero_tie)
}

fn coarse_dir_l3(a: &[u8], b: &[u8], w: usize, h: usize) -> (Vec<(i32, i32)>, usize, usize) {
    let bw = w.div_ceil(4);
    let bh = h.div_ceil(4);
    let vecs = (0..bw * bh)
        .into_par_iter()
        .map(|i| {
            let (bi, bj) = (i % bw, i / bw);
            let (bx, by) = (bi * 4, bj * 4);
            let mut best = (0, 0);
            let mut best_cost = sad_dir_6x6(a, b, w, h, bx, by, 0, 0);
            for vy in -RANGE_L3..=RANGE_L3 {
                for vx in -RANGE_L3..=RANGE_L3 {
                    if vx == 0 && vy == 0 {
                        continue;
                    }
                    let s = sad_dir_6x6(a, b, w, h, bx, by, vx, vy);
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
    a: &[u8],
    b: &[u8],
    w: usize,
    h: usize,
    prev: &[(i32, i32)],
    pbw: usize,
    pbh: usize,
    passes: usize,
) -> (Vec<(i32, i32)>, Vec<u16>, usize, usize) {
    let bw = w.div_ceil(4);
    let bh = h.div_ceil(4);
    // Upsample & search +-2 around parent + parent cardinal neighbors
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
                let s = sad_dir_6x6(a, b, w, h, bx, by, cand.0, cand.1);
                let c = reg_cost_dir(s, cand, med, 6);
                if c < best_cost {
                    best_cost = c;
                    best = cand;
                }
            }
            let seed = best;
            for (dx, dy) in [(-2, 0), (2, 0), (0, -2), (0, 2)] {
                let v = (seed.0 + dx, seed.1 + dy);
                let s = sad_dir_6x6(a, b, w, h, bx, by, v.0, v.1);
                let c = reg_cost_dir(s, v, med, 6);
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
                    let s = sad_dir_6x6(a, b, w, h, bx, by, v.0, v.1);
                    let c = reg_cost_dir(s, v, med, 6);
                    if c < best_cost {
                        best_cost = c;
                        best = v;
                    }
                }
            }
            best
        })
        .collect();

    // Jacobi spatial propagation + +-1 refinement passes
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
                let mut best_cost =
                    reg_cost_dir(sad_dir_6x6(a, b, w, h, bx, by, c0.0, c0.1), c0, med, 6);
                let jcands = [vn, vs, vw, ve, (0, 0)];
                for (k, &cand) in jcands.iter().enumerate() {
                    if cand == c0 || jcands[..k].contains(&cand) {
                        continue;
                    }
                    let s = sad_dir_6x6(a, b, w, h, bx, by, cand.0, cand.1);
                    let c = reg_cost_dir(s, cand, med, 6);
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
                        let s = sad_dir_6x6(a, b, w, h, bx, by, v.0, v.1);
                        let c = reg_cost_dir(s, v, med, 6);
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

    let errs = (0..bw * bh)
        .into_par_iter()
        .map(|i| {
            let (bi, bj) = (i % bw, i / bw);
            let (bx, by) = (bi * 4, bj * 4);
            let v = cur[i];
            let s = sad_dir_6x6(a, b, w, h, bx, by, v.0, v.1);
            if s == u32::MAX {
                255
            } else {
                (s / 36).min(255) as u16
            }
        })
        .collect();

    (cur, errs, bw, bh)
}

/// Bilinear sample at fixed-point 1/4-pixel (`fp4`) coordinates.
#[inline]
fn sample_fp4(p: &[u8], w: usize, h: usize, sx: i32, sy: i32) -> i32 {
    let max_x = (w as i32 - 1) * 4;
    let max_y = (h as i32 - 1) * 4;
    let cx = sx.clamp(0, max_x);
    let cy = sy.clamp(0, max_y);
    let x0 = (cx >> 2) as usize;
    let y0 = (cy >> 2) as usize;
    let fx = cx & 3;
    let fy = cy & 3;
    if fx == 0 && fy == 0 {
        return p[y0 * w + x0] as i32;
    }
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let r0 = y0 * w;
    let r1 = y1 * w;
    let top = p[r0 + x0] as i32 * (4 - fx) + p[r0 + x1] as i32 * fx;
    let bot = p[r1 + x0] as i32 * (4 - fx) + p[r1 + x1] as i32 * fx;
    (top * (4 - fy) + bot * fy + 8) >> 4
}

/// Overlapping 6x6 symmetric SAD at L0 using 1/4-px (`fp4`) vector `(vx, vy)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn sad_sym_6x6_fp4(
    a: &[u8],
    b: &[u8],
    w: usize,
    h: usize,
    bx: usize,
    by: usize,
    vx: i32,
    vy: i32,
) -> u32 {
    // Symmetric split in fp4: a_off = floor(v / 2), b_off = v - a_off
    let ax_fp4 = vx.div_euclid(2);
    let ay_fp4 = vy.div_euclid(2);
    let bx_fp4 = vx - ax_fp4;
    let by_fp4 = vy - ay_fp4;
    let wi4 = (w as i32) * 4;
    let hi4 = (h as i32) * 4;
    let cx0 = (bx as i32) * 4;
    let cy0 = (by as i32) * 4;
    let cx1 = (bx as i32 + 4).min(w as i32) * 4;
    let cy1 = (by as i32 + 4).min(h as i32) * 4;
    if cx0 - ax_fp4 < 0
        || cy0 - ay_fp4 < 0
        || cx1 - ax_fp4 > wi4
        || cy1 - ay_fp4 > hi4
        || cx0 + bx_fp4 < 0
        || cy0 + by_fp4 < 0
        || cx1 + bx_fp4 > wi4
        || cy1 + by_fp4 > hi4
    {
        return u32::MAX;
    }

    let mut s = 0u32;
    if (ax_fp4 & 3) == 0 && (ay_fp4 & 3) == 0 && (bx_fp4 & 3) == 0 && (by_fp4 & 3) == 0 {
        let axp = ax_fp4 >> 2;
        let ayp = ay_fp4 >> 2;
        let bxp = bx_fp4 >> 2;
        let byp = by_fp4 >> 2;
        let wi = w as i32;
        let hi = h as i32;
        let bxi = bx as i32;
        let byi = by as i32;
        #[cfg(target_arch = "x86_64")]
        {
            let ax0 = bxi - axp - 1;
            let ay0 = byi - ayp - 1;
            let bx0 = bxi + bxp - 1;
            let by0 = byi + byp - 1;
            if ax0 >= 0 && ax0 + 8 <= wi && ay0 >= 0 && ay0 + 6 <= hi
                && bx0 >= 0 && bx0 + 8 <= wi && by0 >= 0 && by0 + 6 <= hi
            {
                let a_off = ay0 as usize * w + ax0 as usize;
                let b_off = by0 as usize * w + bx0 as usize;
                return unsafe {
                    sad_6x6_interior_sse2(a.as_ptr().add(a_off), b.as_ptr().add(b_off), w)
                };
            }
        }
        for r in -1..5i32 {
            let ay = (byi + r - ayp).clamp(0, hi - 1) as usize;
            let byy = (byi + r + byp).clamp(0, hi - 1) as usize;
            let ra = ay * w;
            let rb = byy * w;
            for c in -1..5i32 {
                let ax = (bxi + c - axp).clamp(0, wi - 1) as usize;
                let bxx = (bxi + c + bxp).clamp(0, wi - 1) as usize;
                s += (a[ra + ax] as i32 - b[rb + bxx] as i32).unsigned_abs();
            }
        }
        return s;
    }

    for r in -1..5i32 {
        let py4 = (by as i32 + r) * 4;
        for c in -1..5i32 {
            let px4 = (bx as i32 + c) * 4;
            let pa = sample_fp4(a, w, h, px4 - ax_fp4, py4 - ay_fp4);
            let pb = sample_fp4(b, w, h, px4 + bx_fp4, py4 + by_fp4);
            s += (pa - pb).unsigned_abs();
        }
    }
    s
}

#[inline]
fn reg_cost_l0(sad: u32, v: (i32, i32), med: (i32, i32)) -> u32 {
    if sad == u32::MAX {
        return u32::MAX;
    }
    let d = v.0.abs_diff(med.0) + v.1.abs_diff(med.1);
    let smooth = 2 * d + (d.saturating_mul(d) / 16).min(900);
    let zero_tie = (v.0.unsigned_abs() + v.1.unsigned_abs()) >> 2;
    sad.saturating_add(smooth).saturating_add(zero_tie)
}

pub fn estimate(a: &Frame, b: &Frame) -> MotionField {
    let (w, h) = (a.w, a.h);
    let (a1, w1, h1) = down2(&a.y, w, h);
    let (b1, _, _) = down2(&b.y, w, h);
    let (a2, w2, h2) = down2(&a1, w1, h1);
    let (b2, _, _) = down2(&b1, w1, h1);
    let (a3, w3, h3) = down2(&a2, w2, h2);
    let (b3, _, _) = down2(&b2, w2, h2);

    // Forward flow F: A -> B across L3 -> L2 -> L1
    let (f3, bw3, bh3) = coarse_dir_l3(&a3, &b3, w3, h3);
    let (f2, _, bw2, bh2) = refine_dir_level(&a2, &b2, w2, h2, &f3, bw3, bh3, 1);
    let (flow_f1, err_f1, bw1, bh1) = refine_dir_level(&a1, &b1, w1, h1, &f2, bw2, bh2, 2);

    // Backward flow B: B -> A across L3 -> L2 -> L1
    let (b3_f, _, _) = coarse_dir_l3(&b3, &a3, w3, h3);
    let (b2_f, _, _, _) = refine_dir_level(&b2, &a2, w2, h2, &b3_f, bw3, bh3, 1);
    let (flow_b1, err_b1, _, _) = refine_dir_level(&b1, &a1, w1, h1, &b2_f, bw2, bh2, 2);

    // L0 4x4 Midpoint flow init from F1, -B1, neighbors, and advected F1/-B1 (in fp4: 1 L1 px = 8 fp4)
    let (bw4, bh4) = (w.div_ceil(BS_L0), h.div_ceil(BS_L0));
    let mut mid: Vec<(i32, i32)> = (0..bw4 * bh4)
        .into_par_iter()
        .map(|i| {
            let (bi, bj) = (i % bw4, i / bw4);
            let (bx, by) = (bi * BS_L0, bj * BS_L0);
            let i1 = (bi / 2).min(bw1 - 1);
            let j1 = (bj / 2).min(bh1 - 1);
            let im = i1.saturating_sub(1);
            let ip = (i1 + 1).min(bw1 - 1);
            let jm = j1.saturating_sub(1);
            let jp = (j1 + 1).min(bh1 - 1);

            let fc = flow_f1[j1 * bw1 + i1];
            let bc = flow_b1[j1 * bw1 + i1];
            // Advect F back by -F/2 in L1 grid (1 L1 cell = 4 L1 px) and B forward by +(-B)/2
            let af_x = (i1 as i32 - fc.0 / 8).clamp(0, bw1 as i32 - 1) as usize;
            let af_y = (j1 as i32 - fc.1 / 8).clamp(0, bh1 as i32 - 1) as usize;
            let ab_x = (i1 as i32 - bc.0 / 8).clamp(0, bw1 as i32 - 1) as usize;
            let ab_y = (j1 as i32 - bc.1 / 8).clamp(0, bh1 as i32 - 1) as usize;

            let f_adv = flow_f1[af_y * bw1 + af_x];
            let b_adv = flow_b1[ab_y * bw1 + ab_x];

            let cands = [
                (0, 0),
                (fc.0 * 8, fc.1 * 8),
                (-bc.0 * 8, -bc.1 * 8),
                (f_adv.0 * 8, f_adv.1 * 8),
                (-b_adv.0 * 8, -b_adv.1 * 8),
                (flow_f1[j1 * bw1 + im].0 * 8, flow_f1[j1 * bw1 + im].1 * 8),
                (flow_f1[j1 * bw1 + ip].0 * 8, flow_f1[j1 * bw1 + ip].1 * 8),
                (flow_f1[jm * bw1 + i1].0 * 8, flow_f1[jm * bw1 + i1].1 * 8),
                (flow_f1[jp * bw1 + i1].0 * 8, flow_f1[jp * bw1 + i1].1 * 8),
                (-flow_b1[j1 * bw1 + im].0 * 8, -flow_b1[j1 * bw1 + im].1 * 8),
                (-flow_b1[j1 * bw1 + ip].0 * 8, -flow_b1[j1 * bw1 + ip].1 * 8),
                (-flow_b1[jm * bw1 + i1].0 * 8, -flow_b1[jm * bw1 + i1].1 * 8),
                (-flow_b1[jp * bw1 + i1].0 * 8, -flow_b1[jp * bw1 + i1].1 * 8),
            ];
            let f8 = (fc.0 * 8, fc.1 * 8);
            let b8 = (-bc.0 * 8, -bc.1 * 8);
            let mut best = (0, 0);
            let mut best_cost = u32::MAX;
            for (k, &cand) in cands.iter().enumerate() {
                if cands[..k].contains(&cand) {
                    continue;
                }
                let s = sad_sym_6x6_fp4(&a.y, &b.y, w, h, bx, by, cand.0, cand.1);
                let zero_tie = (cand.0.unsigned_abs() + cand.1.unsigned_abs()) >> 2;
                let df = cand.0.abs_diff(f8.0) + cand.1.abs_diff(f8.1);
                let db = cand.0.abs_diff(b8.0) + cand.1.abs_diff(b8.1);
                let dl1 = 2 * df.min(db);
                let c = s.saturating_add(zero_tie).saturating_add(dl1);
                if c < best_cost {
                    best_cost = c;
                    best = cand;
                }
            }
            best
        })
        .collect();

    // Pass 1: Jacobi spatial propagation + +-4 fp4 (+-1 px) + +-2 fp4 (+-0.5 px)
    // Pass 2: Jacobi spatial propagation + +-2 fp4 (+-0.5 px) + +-1 fp4 (+-0.25 px)
    for pass in 0..2 {
        mid = (0..bw4 * bh4)
            .into_par_iter()
            .map(|i| {
                let (bi, bj) = (i % bw4, i / bw4);
                let (bx, by) = (bi * BS_L0, bj * BS_L0);
                let c0 = mid[i];
                let vn = mid[bj.saturating_sub(1) * bw4 + bi];
                let vs = mid[(bj + 1).min(bh4 - 1) * bw4 + bi];
                let vw = mid[bj * bw4 + bi.saturating_sub(1)];
                let ve = mid[bj * bw4 + (bi + 1).min(bw4 - 1)];
                let med = median4(vn, vs, vw, ve);

                let mut best = c0;
                let mut best_cost = reg_cost_l0(
                    sad_sym_6x6_fp4(&a.y, &b.y, w, h, bx, by, c0.0, c0.1),
                    c0,
                    med,
                );
                let mcands = [vn, vs, vw, ve, (0, 0)];
                for (k, &cand) in mcands.iter().enumerate() {
                    if cand == c0 || mcands[..k].contains(&cand) {
                        continue;
                    }
                    let c = reg_cost_l0(
                        sad_sym_6x6_fp4(&a.y, &b.y, w, h, bx, by, cand.0, cand.1),
                        cand,
                        med,
                    );
                    if c < best_cost {
                        best_cost = c;
                        best = cand;
                    }
                }
                if pass == 0 {
                    // +-4 fp4 (+-1 px) cross + diag
                    let seed = best;
                    for dy in [-4, 0, 4] {
                        for dx in [-4, 0, 4] {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let v = (seed.0 + dx, seed.1 + dy);
                            let c = reg_cost_l0(
                                sad_sym_6x6_fp4(&a.y, &b.y, w, h, bx, by, v.0, v.1),
                                v,
                                med,
                            );
                            if c < best_cost {
                                best_cost = c;
                                best = v;
                            }
                        }
                    }
                } else {
                    // +-2 fp4 (+-0.5 px) 4-pt cross
                    let seed2 = best;
                    for (dx, dy) in [(-2, 0), (2, 0), (0, -2), (0, 2)] {
                        let v = (seed2.0 + dx, seed2.1 + dy);
                        let c = reg_cost_l0(
                            sad_sym_6x6_fp4(&a.y, &b.y, w, h, bx, by, v.0, v.1),
                            v,
                            med,
                        );
                        if c < best_cost {
                            best_cost = c;
                            best = v;
                        }
                    }
                    // +-1 fp4 (+-0.25 px) 3x3
                    let seed1 = best;
                    for dy in -1..=1 {
                        for dx in -1..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let v = (seed1.0 + dx, seed1.1 + dy);
                            let c = reg_cost_l0(
                                sad_sym_6x6_fp4(&a.y, &b.y, w, h, bx, by, v.0, v.1),
                                v,
                                med,
                            );
                            if c < best_cost {
                                best_cost = c;
                                best = v;
                            }
                        }
                    }
                }
                best
            })
            .collect();
    }

    // Outlier-only 3x3 median cleanup + compute final per-cell residual error
    let (vecs, errs): (Vec<(i32, i32)>, Vec<u16>) = (0..bw4 * bh4)
        .into_par_iter()
        .map(|i| {
            let (bi, bj) = (i % bw4, i / bw4);
            let (bx, by) = (bi * BS_L0, bj * BS_L0);
            let mut xs = [0i32; 9];
            let mut ys = [0i32; 9];
            let mut n = 0;
            for dy in -1..=1i32 {
                for dx in -1..=1i32 {
                    let x = (bi as i32 + dx).clamp(0, bw4 as i32 - 1) as usize;
                    let y = (bj as i32 + dy).clamp(0, bh4 as i32 - 1) as usize;
                    let q = mid[y * bw4 + x];
                    xs[n] = q.0;
                    ys[n] = q.1;
                    n += 1;
                }
            }
            xs.sort_unstable();
            ys.sort_unstable();
            let med = (xs[4], ys[4]);
            let self_v = mid[i];
            let s_self = sad_sym_6x6_fp4(&a.y, &b.y, w, h, bx, by, self_v.0, self_v.1);
            let (chosen, s_chosen) = if self_v.0.abs_diff(med.0) + self_v.1.abs_diff(med.1) > 4 {
                let s_med = sad_sym_6x6_fp4(&a.y, &b.y, w, h, bx, by, med.0, med.1);
                if s_med <= s_self.saturating_add(72) {
                    (med, s_med)
                } else {
                    (self_v, s_self)
                }
            } else {
                (self_v, s_self)
            };
            let err = if s_chosen == u32::MAX {
                255
            } else {
                (s_chosen / 36).min(255) as u16
            };
            (chosen, err)
        })
        .unzip();

    let total_blocks = errs.len().max(1);
    let total_err: usize = errs.iter().map(|&e| e as usize).sum();
    let high_err_cnt = errs.iter().filter(|&&e| e > 36).count();
    let is_scene_cut = high_err_cnt * 100 > total_blocks * 60 && total_err > total_blocks * 28;

    MotionField {
        vecs,
        errs,
        bw_n: bw4,
        bh_n: bh4,
        flow_f1,
        err_f1,
        flow_b1,
        err_b1,
        bw1,
        bh1,
        is_scene_cut,
    }
}

/// Bilinear sample at fixed-point 1/16-pixel coordinates `(sx, sy)`.
#[inline]
fn sample_fp16(p: &[u8], w: usize, h: usize, sx: i32, sy: i32) -> u32 {
    let max_x = (w as i32 - 1) * 16;
    let max_y = (h as i32 - 1) * 16;
    let cx = sx.clamp(0, max_x);
    let cy = sy.clamp(0, max_y);
    let x0 = (cx >> 4) as usize;
    let y0 = (cy >> 4) as usize;
    let fx = (cx & 15) as u32;
    let fy = (cy & 15) as u32;
    if fx == 0 && fy == 0 {
        return p[y0 * w + x0] as u32;
    }
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let r0 = y0 * w;
    let r1 = y1 * w;
    let top = p[r0 + x0] as u32 * (16 - fx) + p[r0 + x1] as u32 * fx;
    let bot = p[r1 + x0] as u32 * (16 - fx) + p[r1 + x1] as u32 * fx;
    (top * (16 - fy) + bot * fy + 128) >> 8
}

/// Synthesize `(pa, pb)` at `(x, y)` from `fp4` vector `(vx, vy)` using `a_scale = t * plane_fp4_to_fp16`, `b_scale = (1-t) * plane_fp4_to_fp16`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn sample_pair(
    a: &[u8],
    b: &[u8],
    w: usize,
    h: usize,
    x: i32,
    y: i32,
    vx: i32,
    vy: i32,
    a_scale: f32,
    b_scale: f32,
) -> (u32, u32) {
    let ax_off = (vx as f32 * a_scale).round() as i32;
    let ay_off = (vy as f32 * a_scale).round() as i32;
    let bx_off = (vx as f32 * b_scale).round() as i32;
    let by_off = (vy as f32 * b_scale).round() as i32;
    let px16 = x * 16;
    let py16 = y * 16;
    let pa = sample_fp16(a, w, h, px16 - ax_off, py16 - ay_off);
    let pb = sample_fp16(b, w, h, px16 + bx_off, py16 + by_off);
    (pa, pb)
}

#[inline]
fn l1_occ_cost(
    flow_self: &[(i32, i32)],
    err_self: &[u16],
    flow_other: &[(i32, i32)],
    bw1: usize,
    bh1: usize,
    cx: i32,
    cy: i32,
) -> u32 {
    let xi = cx.clamp(0, bw1 as i32 - 1) as usize;
    let yi = cy.clamp(0, bh1 as i32 - 1) as usize;
    let idx = yi * bw1 + xi;
    let v = flow_self[idx];
    let e = err_self[idx] as u32;
    let ox = (cx + v.0 / 4).clamp(0, bw1 as i32 - 1) as usize;
    let oy = (cy + v.1 / 4).clamp(0, bh1 as i32 - 1) as usize;
    let vo = flow_other[oy * bw1 + ox];
    let cons = v.0.abs_diff(-vo.0) + v.1.abs_diff(-vo.1);
    e + 4 * cons
}

#[allow(clippy::too_many_arguments)]
fn warp_plane_v3(
    a: &[u8],
    b: &[u8],
    out: &mut [u8],
    w: usize,
    h: usize,
    blk: usize,
    mf: &MotionField,
    t: f32,
    is_chroma: bool,
) {
    let bw_n = mf.bw_n;
    let bh_n = mf.bh_n;
    let vecs = &mf.vecs;
    let errs = &mf.errs;
    let half_blk = (blk / 2) as i32;
    let blk_i = blk as i32;
    let wt_b = (t * 256.0).round().clamp(0.0, 256.0) as u32;
    // vecs are fp4 in full-res luma units (1 px = 4). Luma fp16 scale = 4.0, chroma fp16 scale = 2.0
    let plane_scale = if is_chroma { 2.0f32 } else { 4.0f32 };
    let a_scale = t * plane_scale;
    let b_scale = (1.0 - t) * plane_scale;
    let l1_div_shift = if is_chroma { 2i32 } else { 3i32 }; // L1 cell = 8 L0 px = 4 chroma px
    if mf.is_scene_cut {
        out.copy_from_slice(a);
        return;
    }
    let occ_thresh = if is_chroma { 18u32 } else { 24u32 };
    let hud_d_lim = if is_chroma { 1u32 } else { 2u32 };
    let hud_nbr_lim = if is_chroma { 6u32 } else { 10u32 };
    let hud_diff_lim = if is_chroma { 7u32 } else { 12u32 };

    out.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let ty = y as i32 - half_blk;
        let (by0, by1, wy) = if ty < 0 {
            (0usize, 0usize, 0u32)
        } else {
            let b0 = (ty / blk_i) as usize;
            if b0 >= bh_n - 1 {
                (bh_n - 1, bh_n - 1, 0u32)
            } else {
                let rem = (ty % blk_i) as u32;
                (b0, b0 + 1, (rem * 16 + (blk as u32 / 2)) / blk as u32)
            }
        };
        let py = y as i32;
        for (x, dst) in row.iter_mut().enumerate() {
            let tx = x as i32 - half_blk;
            let (bx0, bx1, wx) = if tx < 0 {
                (0usize, 0usize, 0u32)
            } else {
                let b0 = (tx / blk_i) as usize;
                if b0 >= bw_n - 1 {
                    (bw_n - 1, bw_n - 1, 0u32)
                } else {
                    let rem = (tx % blk_i) as u32;
                    (b0, b0 + 1, (rem * 16 + (blk as u32 / 2)) / blk as u32)
                }
            };

            let i00 = by0 * bw_n + bx0;
            let i10 = by0 * bw_n + bx1;
            let i01 = by1 * bw_n + bx0;
            let i11 = by1 * bw_n + bx1;

            let v00 = vecs[i00];
            let v10 = vecs[i10];
            let v01 = vecs[i01];
            let v11 = vecs[i11];

            let px = x as i32;
            let (pa, pb, dom_v) = if v00 == v10 && v00 == v01 && v00 == v11 {
                let (pa0, pb0) = sample_pair(a, b, w, h, px, py, v00.0, v00.1, a_scale, b_scale);
                (pa0, pb0, v00)
            } else {
                // Edge-aware Joint-Bilateral + Error-weighted AOBMC
                let e00 = errs[i00] as u32;
                let e10 = errs[i10] as u32;
                let e01 = errs[i01] as u32;
                let e11 = errs[i11] as u32;

                let (a00, b00) = sample_pair(a, b, w, h, px, py, v00.0, v00.1, a_scale, b_scale);
                let (a10, b10) = sample_pair(a, b, w, h, px, py, v10.0, v10.1, a_scale, b_scale);
                let (a01, b01) = sample_pair(a, b, w, h, px, py, v01.0, v01.1, a_scale, b_scale);
                let (a11, b11) = sample_pair(a, b, w, h, px, py, v11.0, v11.1, a_scale, b_scale);

                let d00 = a00.abs_diff(b00);
                let d10 = a10.abs_diff(b10);
                let d01 = a01.abs_diff(b01);
                let d11 = a11.abs_diff(b11);

                let aw00 = (16 - wx)
                    * (16 - wy)
                    * (4096 / (64 + e00 * e00)).max(1)
                    * (2048 / (32 + d00 * d00)).max(1);
                let aw10 = wx
                    * (16 - wy)
                    * (4096 / (64 + e10 * e10)).max(1)
                    * (2048 / (32 + d10 * d10)).max(1);
                let aw01 = (16 - wx)
                    * wy
                    * (4096 / (64 + e01 * e01)).max(1)
                    * (2048 / (32 + d01 * d01)).max(1);
                let aw11 =
                    wx * wy * (4096 / (64 + e11 * e11)).max(1) * (2048 / (32 + d11 * d11)).max(1);
                let wsum = (aw00 + aw10 + aw01 + aw11).max(1);

                let pa_w = (aw00 * a00 + aw10 * a10 + aw01 * a01 + aw11 * a11 + wsum / 2) / wsum;
                let pb_w = (aw00 * b00 + aw10 * b10 + aw01 * b01 + aw11 * b11 + wsum / 2) / wsum;
                let mut best_v = v00;
                let mut best_w = aw00;
                if aw10 > best_w {
                    best_w = aw10;
                    best_v = v10;
                }
                if aw01 > best_w {
                    best_w = aw01;
                    best_v = v01;
                }
                if aw11 > best_w {
                    best_v = v11;
                }
                (pa_w, pb_w, best_v)
            };

            if dom_v != (0, 0) {
                let base_idx = y * w + x;
                let a0 = a[base_idx] as u32;
                let b0 = b[base_idx] as u32;
                if a0.abs_diff(b0) <= hud_d_lim && a0.abs_diff(pa) > hud_diff_lim {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(w - 1);
                    let ym = y.saturating_sub(1);
                    let yp = (y + 1).min(h - 1);
                    let nbr_sum = (a[y * w + xm] as u32).abs_diff(b[y * w + xm] as u32)
                        + (a[y * w + xp] as u32).abs_diff(b[y * w + xp] as u32)
                        + (a[ym * w + x] as u32).abs_diff(b[ym * w + x] as u32)
                        + (a[yp * w + x] as u32).abs_diff(b[yp * w + x] as u32);
                    if nbr_sum <= hud_nbr_lim {
                        *dst = ((a0 * (256 - wt_b) + b0 * wt_b + 128) >> 8) as u8;
                        continue;
                    }
                }
            }

            let diff = pa.abs_diff(pb);
            if diff <= occ_thresh {
                *dst = ((pa * (256 - wt_b) + pb * wt_b + 128) >> 8) as u8;
            } else {
                // Bidirectional occlusion visibility check via L1 forward/backward flow consistency
                let ax_l1 = (px
                    - ((dom_v.0 as f32 * (t * 0.25)) * if is_chroma { 0.5 } else { 1.0 }).round()
                        as i32)
                    >> l1_div_shift;
                let ay_l1 = (py
                    - ((dom_v.1 as f32 * (t * 0.25)) * if is_chroma { 0.5 } else { 1.0 }).round()
                        as i32)
                    >> l1_div_shift;
                let bx_l1 = (px
                    + ((dom_v.0 as f32 * ((1.0 - t) * 0.25)) * if is_chroma { 0.5 } else { 1.0 })
                        .round() as i32)
                    >> l1_div_shift;
                let by_l1 = (py
                    + ((dom_v.1 as f32 * ((1.0 - t) * 0.25)) * if is_chroma { 0.5 } else { 1.0 })
                        .round() as i32)
                    >> l1_div_shift;

                let cost_a = l1_occ_cost(
                    &mf.flow_f1,
                    &mf.err_f1,
                    &mf.flow_b1,
                    mf.bw1,
                    mf.bh1,
                    ax_l1,
                    ay_l1,
                );
                let cost_b = l1_occ_cost(
                    &mf.flow_b1,
                    &mf.err_b1,
                    &mf.flow_f1,
                    mf.bw1,
                    mf.bh1,
                    bx_l1,
                    by_l1,
                );

                let wt_eff = if cost_a + 18 < cost_b {
                    // Occluded in B, clearly visible in A -> favor pa
                    (wt_b / 4).min(64)
                } else if cost_b + 18 < cost_a {
                    // Occluded in A, clearly visible in B -> favor pb
                    256 - ((256 - wt_b) / 4).min(64)
                } else {
                    wt_b
                };

                let mc = (pa * (256 - wt_eff) + pb * wt_eff + 128) >> 8;
                // Only fall back to static temporal blend on extreme global scene-cut / severe failure
                if cost_a > 110 && cost_b > 110 {
                    let base_idx = y * w + x;
                    let blend =
                        (a[base_idx] as u32 * (256 - wt_b) + b[base_idx] as u32 * wt_b + 128) >> 8;
                    let k = ((diff - occ_thresh) * 192 / 64).min(192);
                    *dst = ((mc * (256 - k) + blend * k + 128) >> 8) as u8;
                } else {
                    *dst = mc as u8;
                }
            }
        }
    });
}

pub fn interpolate_at(a: &Frame, b: &Frame, mf: &MotionField, t: f32) -> Frame {
    let (w, h) = (a.w, a.h);
    let mut out = Frame {
        y: vec![0; w * h],
        u: vec![0; (w / 2) * (h / 2)],
        v: vec![0; (w / 2) * (h / 2)],
        w,
        h,
    };
    warp_plane_v3(&a.y, &b.y, &mut out.y, w, h, BS_L0, mf, t, false);
    warp_plane_v3(&a.u, &b.u, &mut out.u, w / 2, h / 2, BS_L0 / 2, mf, t, true);
    warp_plane_v3(&a.v, &b.v, &mut out.v, w / 2, h / 2, BS_L0 / 2, mf, t, true);
    out
}

#[allow(dead_code)]
pub fn interpolate(a: &Frame, b: &Frame, _w: usize, _h: usize) -> Frame {
    let mf = estimate(a, b);
    interpolate_at(a, b, &mf, 0.5)
}


#[cfg(test)]
mod tests {
    use super::*;

    fn blank_frame(w: usize, h: usize, val: u8) -> Frame {
        Frame {
            y: vec![val; w * h],
            u: vec![128; (w / 2) * (h / 2)],
            v: vec![128; (w / 2) * (h / 2)],
            w,
            h,
        }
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
        // Sparse +/-1 codec noise spread uniformly across the entire frame (mean 0.20 < 0.25, max tile <= 0.25)
        for y in 0..1080 {
            for x in 0..1920 {
                if ((x / 4 + y / 4) % 5) == 0 {
                    let delta = if ((x + y) & 1) == 0 { 1i16 } else { -1i16 };
                    b.y[y * 1920 + x] = (a.y[y * 1920 + x] as i16 + delta) as u8;
                }
            }
        }
        assert!(frame_is_static(&a, &b));
    }

    #[test]
    fn not_static_small_24x24_moving_patch() {
        let a = blank_frame(1920, 1080, 100);
        // Inside single tile
        let mut b_in = a.clone();
        for y in 100..124 {
            for x in 100..124 {
                b_in.y[y * 1920 + x] = 160;
            }
        }
        assert!(!frame_is_static(&a, &b_in));

        // Worst-case straddling 4 tile corners at (52, 52)
        let mut b_edge = a.clone();
        for y in 52..76 {
            for x in 52..76 {
                b_edge.y[y * 1920 + x] = 160;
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
}
