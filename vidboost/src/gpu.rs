//! Vulkan GPU compute motion-compensated interpolation V3-Opt (`wgpu` on Intel UHD 620 / Vulkan):
//!   1. Hardware R8Unorm 2D textures + linear sampler for L0 frames (1-cycle hardware bilinear + 2D tex cache)
//!   2. 4-level luma pyramid (L0 full, L1 1/2 via hardware 2x2 tex filter, L2 1/4, L3 1/8)
//!   3. Coarse-to-fine Bidirectional Flow (F1: A->B, B1: B->A) with deduplicated candidate search & diamond polish
//!   4. L0 4x4 grid Symmetric Midpoint Flow (M) in 1/4-px (`fp4`) precision using hardware texture SAD + dedup
//!   5. Edge-aware Joint-Bilateral + Error-Weighted AOBMC, Bidirectional Occlusion, Static HUD Lock & Scene-Cut Guard

use crate::interp::Frame;
use bytemuck::{Pod, Zeroable};
use std::sync::Arc;
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DownParams {
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct DirParams {
    w: u32,
    h: u32,
    bw: u32,
    bh: u32,
    pbw: u32,
    pbh: u32,
    range: i32,
    lambda: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct MidParams {
    w: u32,
    h: u32,
    bw4: u32,
    bh4: u32,
    bw1: u32,
    bh1: u32,
    pass_idx: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct WarpParams {
    w: u32,
    h: u32,
    bw_n: u32,
    bh_n: u32,
    bw1: u32,
    bh1: u32,
    blk: u32,
    occ_thresh: u32,
    wt_b: u32,
    total_u32: u32,
    is_chroma: u32,
    t_q8: u32,
    a_scale: f32,
    b_scale: f32,
    inv_w: f32,
    inv_h: f32,
}

const SHADER_PYR_TEX: &str = r#"
struct DownParams {
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
};

@group(0) @binding(0) var<uniform> dp: DownParams;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var samp_lin: sampler;
@group(0) @binding(3) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn down2_tex(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= dp.dw || y >= dp.dh) { return; }
    let u = min(f32(x * 2u + 1u), f32(dp.sw) - 0.5) / f32(dp.sw);
    let v = min(f32(y * 2u + 1u), f32(dp.sh) - 0.5) / f32(dp.sh);
    let val = textureSampleLevel(src_tex, samp_lin, vec2<f32>(u, v), 0.0).r * 255.0;
    dst[y * dp.dw + x] = u32(round(val));
}
"#;

const SHADER_PYR_BUF: &str = r#"
struct DownParams {
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
};

@group(0) @binding(0) var<uniform> dp: DownParams;
@group(0) @binding(1) var<storage, read> src: array<u32>;
@group(0) @binding(2) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(8, 8, 1)
fn down2_u32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= dp.dw || y >= dp.dh) { return; }
    let x0 = min(x * 2u, dp.sw - 1u);
    let x1 = min(x * 2u + 1u, dp.sw - 1u);
    let y0 = min(y * 2u, dp.sh - 1u);
    let y1 = min(y * 2u + 1u, dp.sh - 1u);
    let r0 = y0 * dp.sw;
    let r1 = y1 * dp.sw;
    let s = src[r0 + x0] + src[r0 + x1] + src[r1 + x0] + src[r1 + x1];
    dst[y * dp.dw + x] = (s + 2u) >> 2u;
}
"#;

const SHADER_DIR: &str = r#"
struct DirParams {
    w: u32,
    h: u32,
    bw: u32,
    bh: u32,
    pbw: u32,
    pbh: u32,
    range: i32,
    lambda: u32,
};

@group(0) @binding(0) var<uniform> p: DirParams;
@group(0) @binding(1) var<storage, read> plane_a: array<u32>;
@group(0) @binding(2) var<storage, read> plane_b: array<u32>;
@group(0) @binding(3) var<storage, read> prev_flow: array<vec2<i32>>;
@group(0) @binding(4) var<storage, read_write> flow_out: array<vec2<i32>>;
@group(0) @binding(5) var<storage, read_write> err_out: array<u32>;

fn sad_dir_6x6(bx: u32, by: u32, vx: i32, vy: i32) -> u32 {
    let wi = i32(p.w);
    let hi = i32(p.h);
    let bxi = i32(bx);
    let byi = i32(by);
    let cx1 = min(bxi + 4, wi);
    let cy1 = min(byi + 4, hi);
    let cw = max(cx1 - bxi, 1);
    let ch = max(cy1 - byi, 1);
    let b0x = bxi + vx;
    let b0y = byi + vy;
    if (b0x < 0 || b0y < 0 || b0x + cw > wi || b0y + ch > hi) {
        return 0xffffffffu;
    }
    var s: u32 = 0u;
    for (var r: i32 = -1; r < 5; r = r + 1) {
        let ay = u32(clamp(byi + r, 0, hi - 1));
        let byp = u32(clamp(b0y + r, 0, hi - 1));
        let ra = ay * p.w;
        let rb = byp * p.w;
        for (var c: i32 = -1; c < 5; c = c + 1) {
            let ax = u32(clamp(bxi + c, 0, wi - 1));
            let bxp = u32(clamp(b0x + c, 0, wi - 1));
            let pa = i32(plane_a[ra + ax]);
            let pb = i32(plane_b[rb + bxp]);
            s = s + u32(abs(pa - pb));
        }
    }
    return s;
}

fn median4(a: vec2<i32>, b: vec2<i32>, c: vec2<i32>, d: vec2<i32>) -> vec2<i32> {
    var xs = array<i32, 4>(a.x, b.x, c.x, d.x);
    var ys = array<i32, 4>(a.y, b.y, c.y, d.y);
    for (var i: u32 = 0u; i < 3u; i = i + 1u) {
        for (var j: u32 = i + 1u; j < 4u; j = j + 1u) {
            if (xs[j] < xs[i]) { let t = xs[i]; xs[i] = xs[j]; xs[j] = t; }
            if (ys[j] < ys[i]) { let t = ys[i]; ys[i] = ys[j]; ys[j] = t; }
        }
    }
    return vec2<i32>((xs[1] + xs[2]) / 2, (ys[1] + ys[2]) / 2);
}

fn reg_cost(sad: u32, v: vec2<i32>, med: vec2<i32>) -> u32 {
    if (sad == 0xffffffffu) { return 0xffffffffu; }
    let sm = p.lambda * u32(abs(v.x - med.x) + abs(v.y - med.y));
    let zt = u32(abs(v.x) + abs(v.y));
    return sad + sm + zt;
}

var<workgroup> sh_cost: array<u32, 64>;
var<workgroup> sh_vx: array<i32, 64>;
var<workgroup> sh_vy: array<i32, 64>;

@compute @workgroup_size(64, 1, 1)
fn coarse_l3(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let bi = wid.x;
    if (bi >= p.bw * p.bh) { return; }
    let bx = (bi % p.bw) * 4u;
    let by = (bi / p.bw) * 4u;

    var best_cost: u32 = 0xffffffffu;
    var best_vx: i32 = 0;
    var best_vy: i32 = 0;

    if (lid == 0u) {
        best_cost = sad_dir_6x6(bx, by, 0, 0);
    }

    let r = p.range;
    let side = u32(r * 2 + 1);
    let total = side * side;
    for (var idx: u32 = lid; idx < total; idx = idx + 64u) {
        let vy = i32(idx / side) - r;
        let vx = i32(idx % side) - r;
        if (vx == 0 && vy == 0) { continue; }
        let s = sad_dir_6x6(bx, by, vx, vy);
        if (s != 0xffffffffu) {
            let pen = 2u * u32(abs(vx) + abs(vy));
            let c = s + pen;
            if (c < best_cost) {
                best_cost = c;
                best_vx = vx;
                best_vy = vy;
            }
        }
    }

    sh_cost[lid] = best_cost;
    sh_vx[lid] = best_vx;
    sh_vy[lid] = best_vy;
    workgroupBarrier();

    if (lid == 0u) {
        var fc = sh_cost[0];
        var fvx = sh_vx[0];
        var fvy = sh_vy[0];
        for (var t: u32 = 1u; t < 64u; t = t + 1u) {
            if (sh_cost[t] < fc) {
                fc = sh_cost[t];
                fvx = sh_vx[t];
                fvy = sh_vy[t];
            }
        }
        flow_out[bi] = vec2<i32>(fvx, fvy);
    }
}

@compute @workgroup_size(8, 8, 1)
fn refine_up(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bi = gid.x;
    let bj = gid.y;
    if (bi >= p.bw || bj >= p.bh) { return; }
    let out_i = bj * p.bw + bi;
    let bx = bi * 4u;
    let by = bj * 4u;

    let pi = min(bi / 2u, p.pbw - 1u);
    let pj = min(bj / 2u, p.pbh - 1u);
    let pim = select(0u, pi - 1u, pi > 0u);
    let pip = min(pi + 1u, p.pbw - 1u);
    let pjm = select(0u, pj - 1u, pj > 0u);
    let pjp = min(pj + 1u, p.pbh - 1u);

    let pc = prev_flow[pj * p.pbw + pi] * 2;
    let pw = prev_flow[pj * p.pbw + pim] * 2;
    let pe = prev_flow[pj * p.pbw + pip] * 2;
    let pn = prev_flow[pjm * p.pbw + pi] * 2;
    let ps = prev_flow[pjp * p.pbw + pi] * 2;
    let med = median4(pn, ps, pw, pe);

    var cands = array<vec2<i32>, 6>(vec2<i32>(0, 0), pc, pw, pe, pn, ps);
    var best = vec2<i32>(0, 0);
    var best_cost: u32 = 0xffffffffu;
    for (var k: u32 = 0u; k < 6u; k = k + 1u) {
        let cand = cands[k];
        var dup = false;
        for (var m: u32 = 0u; m < k; m = m + 1u) {
            if (all(cand == cands[m])) { dup = true; break; }
        }
        if (dup) { continue; }
        let c = reg_cost(sad_dir_6x6(bx, by, cand.x, cand.y), cand, med);
        if (c < best_cost) {
            best_cost = c;
            best = cand;
        }
    }

    // 4-pt cross at +-2 then 3x3 at +-1
    let seed = best;
    var cross2 = array<vec2<i32>, 4>(
        vec2<i32>(-2, 0), vec2<i32>(2, 0), vec2<i32>(0, -2), vec2<i32>(0, 2)
    );
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let v = seed + cross2[k];
        let c = reg_cost(sad_dir_6x6(bx, by, v.x, v.y), v, med);
        if (c < best_cost) {
            best_cost = c;
            best = v;
        }
    }
    let seed1 = best;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dy == 0) { continue; }
            let v = vec2<i32>(seed1.x + dx, seed1.y + dy);
            let c = reg_cost(sad_dir_6x6(bx, by, v.x, v.y), v, med);
            if (c < best_cost) {
                best_cost = c;
                best = v;
            }
        }
    }
    flow_out[out_i] = best;
}

@compute @workgroup_size(8, 8, 1)
fn refine_jacobi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bi = gid.x;
    let bj = gid.y;
    if (bi >= p.bw || bj >= p.bh) { return; }
    let idx = bj * p.bw + bi;
    let bx = bi * 4u;
    let by = bj * 4u;

    let im = select(0u, bi - 1u, bi > 0u);
    let ip = min(bi + 1u, p.bw - 1u);
    let jm = select(0u, bj - 1u, bj > 0u);
    let jp = min(bj + 1u, p.bh - 1u);

    let c0 = prev_flow[idx];
    let vn = prev_flow[jm * p.bw + bi];
    let vs = prev_flow[jp * p.bw + bi];
    let vw = prev_flow[bj * p.bw + im];
    let ve = prev_flow[bj * p.bw + ip];
    let med = median4(vn, vs, vw, ve);

    var best = c0;
    var best_cost = reg_cost(sad_dir_6x6(bx, by, c0.x, c0.y), c0, med);
    var cands = array<vec2<i32>, 5>(vn, vs, vw, ve, vec2<i32>(0, 0));
    for (var k: u32 = 0u; k < 5u; k = k + 1u) {
        let cand = cands[k];
        var dup = all(cand == c0);
        if (!dup) {
            for (var m: u32 = 0u; m < k; m = m + 1u) {
                if (all(cand == cands[m])) { dup = true; break; }
            }
        }
        if (dup) { continue; }
        let c = reg_cost(sad_dir_6x6(bx, by, cand.x, cand.y), cand, med);
        if (c < best_cost) {
            best_cost = c;
            best = cand;
        }
    }

    let seed = best;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            if (dx == 0 && dy == 0) { continue; }
            let v = vec2<i32>(seed.x + dx, seed.y + dy);
            let c = reg_cost(sad_dir_6x6(bx, by, v.x, v.y), v, med);
            if (c < best_cost) {
                best_cost = c;
                best = v;
            }
        }
    }
    flow_out[idx] = best;
}

@compute @workgroup_size(8, 8, 1)
fn calc_dir_err(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bi = gid.x;
    let bj = gid.y;
    if (bi >= p.bw || bj >= p.bh) { return; }
    let idx = bj * p.bw + bi;
    let bx = bi * 4u;
    let by = bj * 4u;
    let v = prev_flow[idx];
    let s = sad_dir_6x6(bx, by, v.x, v.y);
    err_out[idx] = select(min(s / 36u, 255u), 255u, s == 0xffffffffu);
}
"#;

const SHADER_MID: &str = r#"
struct MidParams {
    w: u32,
    h: u32,
    bw4: u32,
    bh4: u32,
    bw1: u32,
    bh1: u32,
    pass_idx: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> mp: MidParams;
@group(0) @binding(1) var tex_a: texture_2d<f32>;
@group(0) @binding(2) var tex_b: texture_2d<f32>;
@group(0) @binding(3) var samp_lin: sampler;
@group(0) @binding(4) var<storage, read> flow_f1: array<vec2<i32>>;
@group(0) @binding(5) var<storage, read> flow_b1: array<vec2<i32>>;
@group(0) @binding(6) var<storage, read> mid_in: array<vec2<i32>>;
@group(0) @binding(7) var<storage, read_write> mid_out: array<vec2<i32>>;
@group(0) @binding(8) var<storage, read_write> errs4: array<u32>;
@group(0) @binding(9) var<storage, read_write> cut_flag: array<u32>;

fn floor_div2(v: i32) -> i32 {
    return select(v / 2, (v - 1) / 2, (v < 0) && ((v & 1) != 0));
}

fn sad_sym_6x6_fp4(bx: u32, by: u32, vx: i32, vy: i32) -> u32 {
    let ax_fp4 = floor_div2(vx);
    let ay_fp4 = floor_div2(vy);
    let bx_fp4 = vx - ax_fp4;
    let by_fp4 = vy - ay_fp4;
    let wi4 = i32(mp.w) * 4;
    let hi4 = i32(mp.h) * 4;
    let cx0 = i32(bx) * 4;
    let cy0 = i32(by) * 4;
    let cx1 = min(i32(bx) + 4, i32(mp.w)) * 4;
    let cy1 = min(i32(by) + 4, i32(mp.h)) * 4;
    if (cx0 - ax_fp4 < 0 || cy0 - ay_fp4 < 0 || cx1 - ax_fp4 > wi4 || cy1 - ay_fp4 > hi4 ||
        cx0 + bx_fp4 < 0 || cy0 + by_fp4 < 0 || cx1 + bx_fp4 > wi4 || cy1 + by_fp4 > hi4) {
        return 0xffffffffu;
    }

    let inv_w = 1.0 / f32(mp.w);
    let inv_h = 1.0 / f32(mp.h);
    let ax_base = (f32(bx) - 0.5 - f32(ax_fp4) * 0.25) * inv_w;
    let ay_base = (f32(by) - 0.5 - f32(ay_fp4) * 0.25) * inv_h;
    let bx_base = (f32(bx) - 0.5 + f32(bx_fp4) * 0.25) * inv_w;
    let by_base = (f32(by) - 0.5 + f32(by_fp4) * 0.25) * inv_h;

    var err_f: f32 = 0.0;
    for (var r: i32 = 0; r < 6; r = r + 1) {
        let dy = f32(r) * inv_h;
        let va_y = ay_base + dy;
        let vb_y = by_base + dy;
        for (var c: i32 = 0; c < 6; c = c + 1) {
            let dx = f32(c) * inv_w;
            let pa = textureSampleLevel(tex_a, samp_lin, vec2<f32>(ax_base + dx, va_y), 0.0).r;
            let pb = textureSampleLevel(tex_b, samp_lin, vec2<f32>(bx_base + dx, vb_y), 0.0).r;
            err_f = err_f + abs(pa - pb);
        }
    }
    return u32(round(err_f * 255.0));
}

fn median4(a: vec2<i32>, b: vec2<i32>, c: vec2<i32>, d: vec2<i32>) -> vec2<i32> {
    var xs = array<i32, 4>(a.x, b.x, c.x, d.x);
    var ys = array<i32, 4>(a.y, b.y, c.y, d.y);
    for (var i: u32 = 0u; i < 3u; i = i + 1u) {
        for (var j: u32 = i + 1u; j < 4u; j = j + 1u) {
            if (xs[j] < xs[i]) { let t = xs[i]; xs[i] = xs[j]; xs[j] = t; }
            if (ys[j] < ys[i]) { let t = ys[i]; ys[i] = ys[j]; ys[j] = t; }
        }
    }
    return vec2<i32>((xs[1] + xs[2]) / 2, (ys[1] + ys[2]) / 2);
}

fn reg_cost_l0(sad: u32, v: vec2<i32>, med: vec2<i32>) -> u32 {
    if (sad == 0xffffffffu) { return 0xffffffffu; }
    let d = u32(abs(v.x - med.x) + abs(v.y - med.y));
    let sm = 2u * d + min((d * d) / 16u, 900u);
    let zt = u32(abs(v.x) + abs(v.y)) >> 2u;
    return sad + sm + zt;
}

@compute @workgroup_size(8, 8, 1)
fn mid_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bi = gid.x;
    let bj = gid.y;
    if (bi >= mp.bw4 || bj >= mp.bh4) { return; }
    let idx = bj * mp.bw4 + bi;
    let bx = bi * 4u;
    let by = bj * 4u;

    let i1 = min(bi / 2u, mp.bw1 - 1u);
    let j1 = min(bj / 2u, mp.bh1 - 1u);
    let im = select(0u, i1 - 1u, i1 > 0u);
    let ip = min(i1 + 1u, mp.bw1 - 1u);
    let jm = select(0u, j1 - 1u, j1 > 0u);
    let jp = min(j1 + 1u, mp.bh1 - 1u);

    let fc = flow_f1[j1 * mp.bw1 + i1];
    let bc = flow_b1[j1 * mp.bw1 + i1];
    let af_x = u32(clamp(i32(i1) - fc.x / 8, 0, i32(mp.bw1) - 1));
    let af_y = u32(clamp(i32(j1) - fc.y / 8, 0, i32(mp.bh1) - 1));
    let ab_x = u32(clamp(i32(i1) - bc.x / 8, 0, i32(mp.bw1) - 1));
    let ab_y = u32(clamp(i32(j1) - bc.y / 8, 0, i32(mp.bh1) - 1));

    var cands = array<vec2<i32>, 13>(
        vec2<i32>(0, 0),
        fc * 8,
        -bc * 8,
        flow_f1[af_y * mp.bw1 + af_x] * 8,
        -flow_b1[ab_y * mp.bw1 + ab_x] * 8,
        flow_f1[j1 * mp.bw1 + im] * 8,
        flow_f1[j1 * mp.bw1 + ip] * 8,
        flow_f1[jm * mp.bw1 + i1] * 8,
        flow_f1[jp * mp.bw1 + i1] * 8,
        -flow_b1[j1 * mp.bw1 + im] * 8,
        -flow_b1[j1 * mp.bw1 + ip] * 8,
        -flow_b1[jm * mp.bw1 + i1] * 8,
        -flow_b1[jp * mp.bw1 + i1] * 8,
    );

    let f8 = fc * 8;
    let b8 = -bc * 8;
    var best = vec2<i32>(0, 0);
    var best_cost: u32 = 0xffffffffu;
    for (var k: u32 = 0u; k < 13u; k = k + 1u) {
        let cand = cands[k];
        var dup = false;
        for (var m: u32 = 0u; m < k; m = m + 1u) {
            if (all(cand == cands[m])) { dup = true; break; }
        }
        if (dup) { continue; }
        let s = sad_sym_6x6_fp4(bx, by, cand.x, cand.y);
        if (s != 0xffffffffu) {
            let zt = u32(abs(cand.x) + abs(cand.y)) >> 2u;
            let df = u32(abs(cand.x - f8.x) + abs(cand.y - f8.y));
            let db = u32(abs(cand.x - b8.x) + abs(cand.y - b8.y));
            let dl1 = 2u * min(df, db);
            let c = s + zt + dl1;
            if (c < best_cost) {
                best_cost = c;
                best = cand;
            }
        }
    }
    mid_out[idx] = best;
}

@compute @workgroup_size(8, 8, 1)
fn mid_refine(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bi = gid.x;
    let bj = gid.y;
    if (bi >= mp.bw4 || bj >= mp.bh4) { return; }
    let idx = bj * mp.bw4 + bi;
    let bx = bi * 4u;
    let by = bj * 4u;

    let im = select(0u, bi - 1u, bi > 0u);
    let ip = min(bi + 1u, mp.bw4 - 1u);
    let jm = select(0u, bj - 1u, bj > 0u);
    let jp = min(bj + 1u, mp.bh4 - 1u);

    let c0 = mid_in[idx];
    let vn = mid_in[jm * mp.bw4 + bi];
    let vs = mid_in[jp * mp.bw4 + bi];
    let vw = mid_in[bj * mp.bw4 + im];
    let ve = mid_in[bj * mp.bw4 + ip];
    let med = median4(vn, vs, vw, ve);

    var best = c0;
    var best_cost = reg_cost_l0(sad_sym_6x6_fp4(bx, by, c0.x, c0.y), c0, med);
    var cands = array<vec2<i32>, 5>(vn, vs, vw, ve, vec2<i32>(0, 0));
    for (var k: u32 = 0u; k < 5u; k = k + 1u) {
        let cand = cands[k];
        var dup = all(cand == c0);
        if (!dup) {
            for (var m: u32 = 0u; m < k; m = m + 1u) {
                if (all(cand == cands[m])) { dup = true; break; }
            }
        }
        if (dup) { continue; }
        let c = reg_cost_l0(sad_sym_6x6_fp4(bx, by, cand.x, cand.y), cand, med);
        if (c < best_cost) {
            best_cost = c;
            best = cand;
        }
    }

    if (mp.pass_idx == 0u) {
        let seed = best;
        for (var dy: i32 = -4; dy <= 4; dy = dy + 4) {
            for (var dx: i32 = -4; dx <= 4; dx = dx + 4) {
                if (dx == 0 && dy == 0) { continue; }
                let v = vec2<i32>(seed.x + dx, seed.y + dy);
                let c = reg_cost_l0(sad_sym_6x6_fp4(bx, by, v.x, v.y), v, med);
                if (c < best_cost) {
                    best_cost = c;
                    best = v;
                }
            }
        }
    } else {
        let seed2 = best;
        var cross2 = array<vec2<i32>, 4>(
            vec2<i32>(-2, 0), vec2<i32>(2, 0), vec2<i32>(0, -2), vec2<i32>(0, 2)
        );
        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
            let v = seed2 + cross2[k];
            let c = reg_cost_l0(sad_sym_6x6_fp4(bx, by, v.x, v.y), v, med);
            if (c < best_cost) {
                best_cost = c;
                best = v;
            }
        }
        let seed1 = best;
        for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
            for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
                if (dx == 0 && dy == 0) { continue; }
                let v = vec2<i32>(seed1.x + dx, seed1.y + dy);
                let c = reg_cost_l0(sad_sym_6x6_fp4(bx, by, v.x, v.y), v, med);
                if (c < best_cost) {
                    best_cost = c;
                    best = v;
                }
            }
        }
    }
    mid_out[idx] = best;
}

fn sort9_median(a_in: array<i32, 9>) -> i32 {
    var a = a_in;
    for (var i: u32 = 0u; i < 5u; i = i + 1u) {
        var min_j = i;
        for (var j: u32 = i + 1u; j < 9u; j = j + 1u) {
            if (a[j] < a[min_j]) { min_j = j; }
        }
        let tmp = a[i];
        a[i] = a[min_j];
        a[min_j] = tmp;
    }
    return a[4];
}

@compute @workgroup_size(8, 8, 1)
fn mid_median_err(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bi = gid.x;
    let bj = gid.y;
    if (bi >= mp.bw4 || bj >= mp.bh4) { return; }
    let idx = bj * mp.bw4 + bi;
    let bx = bi * 4u;
    let by = bj * 4u;

    var xs: array<i32, 9>;
    var ys: array<i32, 9>;
    var n: u32 = 0u;
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        let y = u32(clamp(i32(bj) + dy, 0, i32(mp.bh4) - 1));
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let x = u32(clamp(i32(bi) + dx, 0, i32(mp.bw4) - 1));
            let v = mid_in[y * mp.bw4 + x];
            xs[n] = v.x;
            ys[n] = v.y;
            n = n + 1u;
        }
    }
    let med = vec2<i32>(sort9_median(xs), sort9_median(ys));
    let self_v = mid_in[idx];
    let s_self = sad_sym_6x6_fp4(bx, by, self_v.x, self_v.y);
    var chosen = self_v;
    var s_chosen = s_self;
    if (u32(abs(self_v.x - med.x) + abs(self_v.y - med.y)) > 4u) {
        let s_med = sad_sym_6x6_fp4(bx, by, med.x, med.y);
        if (s_med != 0xffffffffu && (s_self == 0xffffffffu || s_med <= s_self + 72u)) {
            chosen = med;
            s_chosen = s_med;
        }
    }
    mid_out[idx] = chosen;
    errs4[idx] = select(min(s_chosen / 36u, 255u), 255u, s_chosen == 0xffffffffu);
}

var<workgroup> sh_err: array<u32, 256>;
var<workgroup> sh_hi: array<u32, 256>;

@compute @workgroup_size(256, 1, 1)
fn reduce_cut(@builtin(local_invocation_index) lid: u32) {
    let total = mp.bw4 * mp.bh4;
    var sum_e: u32 = 0u;
    var sum_h: u32 = 0u;
    for (var i: u32 = lid; i < total; i = i + 256u) {
        let e = errs4[i];
        sum_e = sum_e + e;
        if (e > 36u) { sum_h = sum_h + 1u; }
    }
    sh_err[lid] = sum_e;
    sh_hi[lid] = sum_h;
    workgroupBarrier();

    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            sh_err[lid] = sh_err[lid] + sh_err[lid + s];
            sh_hi[lid] = sh_hi[lid] + sh_hi[lid + s];
        }
        workgroupBarrier();
    }
    if (lid == 0u) {
        let tot = max(total, 1u);
        let is_cut = (sh_hi[0] * 100u > tot * 60u) && (sh_err[0] > tot * 28u);
        cut_flag[0] = select(0u, 1u, is_cut);
    }
}
"#;

const SHADER_WARP: &str = r#"
struct WarpParams {
    w: u32,
    h: u32,
    bw_n: u32,
    bh_n: u32,
    bw1: u32,
    bh1: u32,
    blk: u32,
    occ_thresh: u32,
    wt_b: u32,
    total_u32: u32,
    is_chroma: u32,
    t_q8: u32,
    a_scale: f32,
    b_scale: f32,
    inv_w: f32,
    inv_h: f32,
};

@group(0) @binding(0) var<uniform> wp: WarpParams;
@group(0) @binding(1) var tex_a: texture_2d<f32>;
@group(0) @binding(2) var tex_b: texture_2d<f32>;
@group(0) @binding(3) var samp_lin: sampler;
@group(0) @binding(4) var<storage, read> vecs4: array<vec2<i32>>;
@group(0) @binding(5) var<storage, read> errs4: array<u32>;
@group(0) @binding(6) var<storage, read> flow_f1: array<vec2<i32>>;
@group(0) @binding(7) var<storage, read> err_f1: array<u32>;
@group(0) @binding(8) var<storage, read> flow_b1: array<vec2<i32>>;
@group(0) @binding(9) var<storage, read> err_b1: array<u32>;
@group(0) @binding(10) var<storage, read> cut_flag: array<u32>;
@group(0) @binding(11) var<storage, read_write> plane_out: array<u32>;

fn load_a_u32(px: i32, py: i32) -> u32 {
    let cx = clamp(px, 0, i32(wp.w) - 1);
    let cy = clamp(py, 0, i32(wp.h) - 1);
    return u32(round(textureLoad(tex_a, vec2<i32>(cx, cy), 0).r * 255.0));
}

fn load_b_u32(px: i32, py: i32) -> u32 {
    let cx = clamp(px, 0, i32(wp.w) - 1);
    let cy = clamp(py, 0, i32(wp.h) - 1);
    return u32(round(textureLoad(tex_b, vec2<i32>(cx, cy), 0).r * 255.0));
}

fn sample_pair(px: i32, py: i32, v: vec2<i32>) -> vec2<u32> {
    let cx = f32(px) + 0.5;
    let cy = f32(py) + 0.5;
    let uva = vec2<f32>(
        (cx - f32(v.x) * wp.a_scale) * wp.inv_w,
        (cy - f32(v.y) * wp.a_scale) * wp.inv_h
    );
    let uvb = vec2<f32>(
        (cx + f32(v.x) * wp.b_scale) * wp.inv_w,
        (cy + f32(v.y) * wp.b_scale) * wp.inv_h
    );
    let sa = textureSampleLevel(tex_a, samp_lin, uva, 0.0).r * 255.0;
    let sb = textureSampleLevel(tex_b, samp_lin, uvb, 0.0).r * 255.0;
    return vec2<u32>(u32(round(sa)), u32(round(sb)));
}

fn l1_occ_cost_f(cx: i32, cy: i32) -> u32 {
    let xi = u32(clamp(cx, 0, i32(wp.bw1) - 1));
    let yi = u32(clamp(cy, 0, i32(wp.bh1) - 1));
    let idx = yi * wp.bw1 + xi;
    let v = flow_f1[idx];
    let e = err_f1[idx];
    let ox = u32(clamp(cx + v.x / 4, 0, i32(wp.bw1) - 1));
    let oy = u32(clamp(cy + v.y / 4, 0, i32(wp.bh1) - 1));
    let vo = flow_b1[oy * wp.bw1 + ox];
    let cons = u32(abs(v.x + vo.x) + abs(v.y + vo.y));
    return e + 4u * cons;
}

fn l1_occ_cost_b(cx: i32, cy: i32) -> u32 {
    let xi = u32(clamp(cx, 0, i32(wp.bw1) - 1));
    let yi = u32(clamp(cy, 0, i32(wp.bh1) - 1));
    let idx = yi * wp.bw1 + xi;
    let v = flow_b1[idx];
    let e = err_b1[idx];
    let ox = u32(clamp(cx + v.x / 4, 0, i32(wp.bw1) - 1));
    let oy = u32(clamp(cy + v.y / 4, 0, i32(wp.bh1) - 1));
    let vo = flow_f1[oy * wp.bw1 + ox];
    let cons = u32(abs(v.x + vo.x) + abs(v.y + vo.y));
    return e + 4u * cons;
}

fn synth_pixel(x: u32, y: u32) -> u32 {
    let px = i32(x);
    let py = i32(y);
    if (cut_flag[0] != 0u) {
        return load_a_u32(px, py);
    }

    let half_blk = i32(wp.blk / 2u);
    let blk_i = i32(wp.blk);

    let ty = py - half_blk;
    var by0: u32 = 0u;
    var by1: u32 = 0u;
    var wy: u32 = 0u;
    if (ty >= 0) {
        let b0 = u32(ty / blk_i);
        if (b0 >= wp.bh_n - 1u) {
            by0 = wp.bh_n - 1u;
            by1 = wp.bh_n - 1u;
        } else {
            let rem = u32(ty % blk_i);
            by0 = b0;
            by1 = b0 + 1u;
            wy = (rem * 16u + (wp.blk / 2u)) / wp.blk;
        }
    }

    let tx = px - half_blk;
    var bx0: u32 = 0u;
    var bx1: u32 = 0u;
    var wx: u32 = 0u;
    if (tx >= 0) {
        let b0 = u32(tx / blk_i);
        if (b0 >= wp.bw_n - 1u) {
            bx0 = wp.bw_n - 1u;
            bx1 = wp.bw_n - 1u;
        } else {
            let rem = u32(tx % blk_i);
            bx0 = b0;
            bx1 = b0 + 1u;
            wx = (rem * 16u + (wp.blk / 2u)) / wp.blk;
        }
    }

    let i00 = by0 * wp.bw_n + bx0;
    let i10 = by0 * wp.bw_n + bx1;
    let i01 = by1 * wp.bw_n + bx0;
    let i11 = by1 * wp.bw_n + bx1;

    let v00 = vecs4[i00];
    let v10 = vecs4[i10];
    let v01 = vecs4[i01];
    let v11 = vecs4[i11];

    var pa: u32 = 0u;
    var pb: u32 = 0u;
    var dom_v = v00;

    if (all(v00 == v10) && all(v00 == v01) && all(v00 == v11)) {
        let p2 = sample_pair(px, py, v00);
        pa = p2.x;
        pb = p2.y;
    } else {
        let e00 = errs4[i00];
        let e10 = errs4[i10];
        let e01 = errs4[i01];
        let e11 = errs4[i11];

        let s00 = sample_pair(px, py, v00);
        let s10 = sample_pair(px, py, v10);
        let s01 = sample_pair(px, py, v01);
        let s11 = sample_pair(px, py, v11);

        let d00 = select(s00.y - s00.x, s00.x - s00.y, s00.x >= s00.y);
        let d10 = select(s10.y - s10.x, s10.x - s10.y, s10.x >= s10.y);
        let d01 = select(s01.y - s01.x, s01.x - s01.y, s01.x >= s01.y);
        let d11 = select(s11.y - s11.x, s11.x - s11.y, s11.x >= s11.y);

        let aw00 = (16u - wx) * (16u - wy) * max(4096u / (64u + e00 * e00), 1u) * max(2048u / (32u + d00 * d00), 1u);
        let aw10 = wx * (16u - wy) * max(4096u / (64u + e10 * e10), 1u) * max(2048u / (32u + d10 * d10), 1u);
        let aw01 = (16u - wx) * wy * max(4096u / (64u + e01 * e01), 1u) * max(2048u / (32u + d01 * d01), 1u);
        let aw11 = wx * wy * max(4096u / (64u + e11 * e11), 1u) * max(2048u / (32u + d11 * d11), 1u);
        let wsum = max(aw00 + aw10 + aw01 + aw11, 1u);

        pa = (aw00 * s00.x + aw10 * s10.x + aw01 * s01.x + aw11 * s11.x + wsum / 2u) / wsum;
        pb = (aw00 * s00.y + aw10 * s10.y + aw01 * s01.y + aw11 * s11.y + wsum / 2u) / wsum;
        var best_w = aw00;
        if (aw10 > best_w) { best_w = aw10; dom_v = v10; }
        if (aw01 > best_w) { best_w = aw01; dom_v = v01; }
        if (aw11 > best_w) { dom_v = v11; }
    }

    // Pixel-level Static HUD Lock: prevent moving background flow from smearing 1-2px HUD glyphs
    if (any(dom_v != vec2<i32>(0, 0))) {
        let a0 = load_a_u32(px, py);
        let b0 = load_b_u32(px, py);
        let d0 = select(b0 - a0, a0 - b0, a0 >= b0);
        let d_pa = select(pa - a0, a0 - pa, a0 >= pa);
        let hud_d_lim = select(2u, 1u, wp.is_chroma != 0u);
        let hud_diff_lim = select(12u, 7u, wp.is_chroma != 0u);
        if (d0 <= hud_d_lim && d_pa > hud_diff_lim) {
            let nbr_sum =
                abs(i32(load_a_u32(px - 1, py)) - i32(load_b_u32(px - 1, py))) +
                abs(i32(load_a_u32(px + 1, py)) - i32(load_b_u32(px + 1, py))) +
                abs(i32(load_a_u32(px, py - 1)) - i32(load_b_u32(px, py - 1))) +
                abs(i32(load_a_u32(px, py + 1)) - i32(load_b_u32(px, py + 1)));
            let hud_nbr_lim = select(10, 6, wp.is_chroma != 0u);
            if (nbr_sum <= hud_nbr_lim) {
                return (a0 * (256u - wp.wt_b) + b0 * wp.wt_b + 128u) >> 8u;
            }
        }
    }

    let diff = select(pb - pa, pa - pb, pa >= pb);
    if (diff <= wp.occ_thresh) {
        return (pa * (256u - wp.wt_b) + pb * wp.wt_b + 128u) >> 8u;
    }

    let c_scale = select(1.0, 0.5, wp.is_chroma != 0u);
    let t_f = f32(wp.t_q8) / 256.0;
    let shift = select(3u, 2u, wp.is_chroma != 0u);
    let ax_l1 = (px - i32(round(f32(dom_v.x) * (t_f * 0.25) * c_scale))) >> shift;
    let ay_l1 = (py - i32(round(f32(dom_v.y) * (t_f * 0.25) * c_scale))) >> shift;
    let bx_l1 = (px + i32(round(f32(dom_v.x) * ((1.0 - t_f) * 0.25) * c_scale))) >> shift;
    let by_l1 = (py + i32(round(f32(dom_v.y) * ((1.0 - t_f) * 0.25) * c_scale))) >> shift;

    let cost_a = l1_occ_cost_f(ax_l1, ay_l1);
    let cost_b = l1_occ_cost_b(bx_l1, by_l1);

    var wt_eff = wp.wt_b;
    if (cost_a + 18u < cost_b) {
        wt_eff = min(wp.wt_b / 4u, 64u);
    } else if (cost_b + 18u < cost_a) {
        wt_eff = 256u - min((256u - wp.wt_b) / 4u, 64u);
    }

    let mc = (pa * (256u - wt_eff) + pb * wt_eff + 128u) >> 8u;
    if (cost_a > 110u && cost_b > 110u) {
        let blend = (load_a_u32(px, py) * (256u - wp.wt_b) + load_b_u32(px, py) * wp.wt_b + 128u) >> 8u;
        let k = min(((diff - wp.occ_thresh) * 192u) / 64u, 192u);
        return (mc * (256u - k) + blend * k + 128u) >> 8u;
    }
    return mc;
}

@compute @workgroup_size(64, 1, 1)
fn warp_v3(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx4 = gid.x;
    if (idx4 >= wp.total_u32) { return; }
    let base = idx4 * 4u;
    let total_px = wp.w * wp.h;
    var y = base / wp.w;
    var x = base - y * wp.w;
    var packed: u32 = 0u;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        if (base + k < total_px) {
            packed = packed | ((synth_pixel(x, y) & 0xffu) << (k * 8u));
            x = x + 1u;
            if (x >= wp.w) {
                x = 0u;
                y = y + 1u;
            }
        }
    }
    plane_out[idx4] = packed;
}
"#;

pub struct GpuCtx {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
    pyr_tex_bgl: wgpu::BindGroupLayout,
    pyr_buf_bgl: wgpu::BindGroupLayout,
    dir_bgl: wgpu::BindGroupLayout,
    mid_bgl: wgpu::BindGroupLayout,
    warp_bgl: wgpu::BindGroupLayout,
    down2_tex_pipe: wgpu::ComputePipeline,
    down2_u32_pipe: wgpu::ComputePipeline,
    coarse_l3_pipe: wgpu::ComputePipeline,
    refine_up_pipe: wgpu::ComputePipeline,
    refine_jacobi_pipe: wgpu::ComputePipeline,
    calc_dir_err_pipe: wgpu::ComputePipeline,
    mid_init_pipe: wgpu::ComputePipeline,
    mid_refine_pipe: wgpu::ComputePipeline,
    mid_median_err_pipe: wgpu::ComputePipeline,
    reduce_cut_pipe: wgpu::ComputePipeline,
    warp_pipe: wgpu::ComputePipeline,
}

impl GpuCtx {
    pub fn init() -> Result<Arc<Self>, String> {
        let backends = if cfg!(target_os = "macos") {
            wgpu::Backends::METAL
        } else {
            wgpu::Backends::VULKAN
        };
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends,
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|e| format!("no GPU adapter found: {e:?}"))?;

        let info = adapter.get_info();
        if info.device_type == wgpu::DeviceType::Cpu {
            return Err(format!(
                "refusing CPU/software adapter ({})",
                info.name
            ));
        }

        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("vidboost-gpu-v3opt"),
            required_features: wgpu::Features::empty(),
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .map_err(|e| format!("request_device failed: {e:?}"))?;

        let pyr_tex_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pyr-tex-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_PYR_TEX.into()),
        });
        let pyr_buf_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pyr-buf-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_PYR_BUF.into()),
        });
        let dir_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dir-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_DIR.into()),
        });
        let mid_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("mid-shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER_MID.into()),
        });
        let warp_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("warp-shader-v3opt"),
            source: wgpu::ShaderSource::Wgsl(SHADER_WARP.into()),
        });

        let bgl_buf = |binding: u32, ty: wgpu::BufferBindingType| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let bgl_tex = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let bgl_samp = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };

        let make_pipe = |pl: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(pl),
                module,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };

        let pyr_tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pyr_tex_bgl"),
            entries: &[
                bgl_buf(0, wgpu::BufferBindingType::Uniform),
                bgl_tex(1),
                bgl_samp(2),
                bgl_buf(3, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let pyr_tex_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pyr_tex_pl"),
            bind_group_layouts: &[Some(&pyr_tex_bgl)],
            immediate_size: 0,
        });
        let down2_tex_pipe = make_pipe(&pyr_tex_pl, &pyr_tex_mod, "down2_tex");

        let pyr_buf_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("pyr_buf_bgl"),
            entries: &[
                bgl_buf(0, wgpu::BufferBindingType::Uniform),
                bgl_buf(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buf(2, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let pyr_buf_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("pyr_buf_pl"),
            bind_group_layouts: &[Some(&pyr_buf_bgl)],
            immediate_size: 0,
        });
        let down2_u32_pipe = make_pipe(&pyr_buf_pl, &pyr_buf_mod, "down2_u32");

        let dir_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dir_bgl"),
            entries: &[
                bgl_buf(0, wgpu::BufferBindingType::Uniform),
                bgl_buf(1, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buf(2, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buf(3, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buf(4, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_buf(5, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let dir_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dir_pl"),
            bind_group_layouts: &[Some(&dir_bgl)],
            immediate_size: 0,
        });
        let coarse_l3_pipe = make_pipe(&dir_pl, &dir_mod, "coarse_l3");
        let refine_up_pipe = make_pipe(&dir_pl, &dir_mod, "refine_up");
        let refine_jacobi_pipe = make_pipe(&dir_pl, &dir_mod, "refine_jacobi");
        let calc_dir_err_pipe = make_pipe(&dir_pl, &dir_mod, "calc_dir_err");

        let mid_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mid_bgl"),
            entries: &[
                bgl_buf(0, wgpu::BufferBindingType::Uniform),
                bgl_tex(1),
                bgl_tex(2),
                bgl_samp(3),
                bgl_buf(4, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buf(5, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buf(6, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buf(7, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_buf(8, wgpu::BufferBindingType::Storage { read_only: false }),
                bgl_buf(9, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let mid_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mid_pl"),
            bind_group_layouts: &[Some(&mid_bgl)],
            immediate_size: 0,
        });
        let mid_init_pipe = make_pipe(&mid_pl, &mid_mod, "mid_init");
        let mid_refine_pipe = make_pipe(&mid_pl, &mid_mod, "mid_refine");
        let mid_median_err_pipe = make_pipe(&mid_pl, &mid_mod, "mid_median_err");
        let reduce_cut_pipe = make_pipe(&mid_pl, &mid_mod, "reduce_cut");

        let warp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("warp_bgl"),
            entries: &[
                bgl_buf(0, wgpu::BufferBindingType::Uniform),
                bgl_tex(1),
                bgl_tex(2),
                bgl_samp(3),
                bgl_buf(4, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buf(5, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buf(6, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buf(7, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buf(8, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buf(9, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buf(10, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_buf(11, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let warp_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("warp_pl"),
            bind_group_layouts: &[Some(&warp_bgl)],
            immediate_size: 0,
        });
        let warp_pipe = make_pipe(&warp_pl, &warp_mod, "warp_v3");

        Ok(Arc::new(Self {
            device,
            queue,
            adapter_name: info.name,
            pyr_tex_bgl,
            pyr_buf_bgl,
            dir_bgl,
            mid_bgl,
            warp_bgl,
            down2_tex_pipe,
            down2_u32_pipe,
            coarse_l3_pipe,
            refine_up_pipe,
            refine_jacobi_pipe,
            calc_dir_err_pipe,
            mid_init_pipe,
            mid_refine_pipe,
            mid_median_err_pipe,
            reduce_cut_pipe,
            warp_pipe,
        }))
    }
}

struct DirFlowChain {
    bg_l3: wgpu::BindGroup,
    bg_l2_up: wgpu::BindGroup,
    bg_l2_j1: wgpu::BindGroup,
    bg_l1_up: wgpu::BindGroup,
    bg_l1_j1: wgpu::BindGroup,
    bg_l1_j2: wgpu::BindGroup,
    bg_l1_err: wgpu::BindGroup,
}

#[allow(dead_code)]
pub struct GpuSession {
    ctx: Arc<GpuCtx>,
    w: usize,
    h: usize,
    y_bytes: usize,
    uv_bytes: usize,
    w1: u32,
    h1: u32,
    w2: u32,
    h2: u32,
    w3: u32,
    h3: u32,
    bw1: u32,
    bh1: u32,
    bw2: u32,
    bh2: u32,
    bw3: u32,
    bh3: u32,
    bw4: u32,
    bh4: u32,
    slots_y: [wgpu::Texture; 2],
    slots_u: [wgpu::Texture; 2],
    slots_v: [wgpu::Texture; 2],
    pyr_l1_bgs: [[wgpu::BindGroup; 2]; 2],
    pyr_rest_bgs: [wgpu::BindGroup; 4],
    dir_chains_f: [DirFlowChain; 2],
    dir_chains_b: [DirFlowChain; 2],
    mid_bgs_init: [wgpu::BindGroup; 2],
    mid_bgs_ref0: [wgpu::BindGroup; 2],
    mid_bgs_ref1: [wgpu::BindGroup; 2],
    mid_bgs_med: [wgpu::BindGroup; 2],
    out_y: wgpu::Buffer,
    out_u: wgpu::Buffer,
    out_v: wgpu::Buffer,
    stg_y: wgpu::Buffer,
    stg_u: wgpu::Buffer,
    stg_v: wgpu::Buffer,
    wp_y_buf: wgpu::Buffer,
    wp_u_buf: wgpu::Buffer,
    wp_v_buf: wgpu::Buffer,
    warp_bgs_y: [wgpu::BindGroup; 2],
    warp_bgs_u: [wgpu::BindGroup; 2],
    warp_bgs_v: [wgpu::BindGroup; 2],
    prev_slot: usize,
    _keep_sampler: wgpu::Sampler,
    _keep_buffers: Vec<wgpu::Buffer>,
}

fn aligned_size(bytes: usize) -> u64 {
    bytes.div_ceil(4).max(1) as u64 * 4
}

impl GpuSession {
    pub fn new(ctx: Arc<GpuCtx>, w: usize, h: usize) -> Self {
        let dev = &ctx.device;
        let y_bytes = w * h;
        let uv_bytes = (w / 2) * (h / 2);

        let w1 = (w / 2).max(1) as u32;
        let h1 = (h / 2).max(1) as u32;
        let w2 = (w1 / 2).max(1);
        let h2 = (h1 / 2).max(1);
        let w3 = (w2 / 2).max(1);
        let h3 = (h2 / 2).max(1);

        let bw4 = w.div_ceil(4) as u32;
        let bh4 = h.div_ceil(4) as u32;
        let bw1 = w1.div_ceil(4);
        let bh1 = h1.div_ceil(4);
        let bw2 = w2.div_ceil(4);
        let bh2 = h2.div_ceil(4);
        let bw3 = w3.div_ceil(4);
        let bh3 = h3.div_ceil(4);

        let samp_lin = dev.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear_clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let mk_tex = |lbl: &str, tw: u32, th: u32| {
            dev.create_texture(&wgpu::TextureDescriptor {
                label: Some(lbl),
                size: wgpu::Extent3d {
                    width: tw,
                    height: th,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::R8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let mk_storage = |lbl: &str, size: u64| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some(lbl),
                size: size.max(8),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        };
        let mk_uniform = |lbl: &str, bytes: &[u8]| {
            dev.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some(lbl),
                contents: bytes,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            })
        };
        let mk_out = |lbl: &str, bytes: usize| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some(lbl),
                size: aligned_size(bytes),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            })
        };
        let mk_stg = |lbl: &str, bytes: usize| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some(lbl),
                size: aligned_size(bytes),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        };

        let slots_y = [
            mk_tex("y0", w as u32, h as u32),
            mk_tex("y1", w as u32, h as u32),
        ];
        let slots_u = [mk_tex("u0", w1, h1), mk_tex("u1", w1, h1)];
        let slots_v = [mk_tex("v0", w1, h1), mk_tex("v1", w1, h1)];
        let y_views = [
            slots_y[0].create_view(&Default::default()),
            slots_y[1].create_view(&Default::default()),
        ];
        let u_views = [
            slots_u[0].create_view(&Default::default()),
            slots_u[1].create_view(&Default::default()),
        ];
        let v_views = [
            slots_v[0].create_view(&Default::default()),
            slots_v[1].create_view(&Default::default()),
        ];

        // Pyramid buffers for frame slots 0 (A) and 1 (B)
        let l1_0 = mk_storage("l1_0", (w1 * h1 * 4) as u64);
        let l1_1 = mk_storage("l1_1", (w1 * h1 * 4) as u64);
        let l2_0 = mk_storage("l2_0", (w2 * h2 * 4) as u64);
        let l2_1 = mk_storage("l2_1", (w2 * h2 * 4) as u64);
        let l3_0 = mk_storage("l3_0", (w3 * h3 * 4) as u64);
        let l3_1 = mk_storage("l3_1", (w3 * h3 * 4) as u64);

        let dp1 = mk_uniform(
            "dp1",
            bytemuck::bytes_of(&DownParams {
                sw: w as u32,
                sh: h as u32,
                dw: w1,
                dh: h1,
            }),
        );
        let dp2 = mk_uniform(
            "dp2",
            bytemuck::bytes_of(&DownParams {
                sw: w1,
                sh: h1,
                dw: w2,
                dh: h2,
            }),
        );
        let dp3 = mk_uniform(
            "dp3",
            bytemuck::bytes_of(&DownParams {
                sw: w2,
                sh: h2,
                dw: w3,
                dh: h3,
            }),
        );

        let mk_pyr_tex_bg = |u: &wgpu::Buffer, tv: &wgpu::TextureView, d: &wgpu::Buffer| {
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pyr_tex_bg"),
                layout: &ctx.pyr_tex_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(tv),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&samp_lin),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: d.as_entire_binding(),
                    },
                ],
            })
        };
        let mk_pyr_buf_bg = |u: &wgpu::Buffer, s: &wgpu::Buffer, d: &wgpu::Buffer| {
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("pyr_buf_bg"),
                layout: &ctx.pyr_buf_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: s.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: d.as_entire_binding(),
                    },
                ],
            })
        };

        let pyr_l1_bgs = [
            [
                mk_pyr_tex_bg(&dp1, &y_views[0], &l1_0),
                mk_pyr_tex_bg(&dp1, &y_views[1], &l1_1),
            ],
            [
                mk_pyr_tex_bg(&dp1, &y_views[1], &l1_0),
                mk_pyr_tex_bg(&dp1, &y_views[0], &l1_1),
            ],
        ];
        let pyr_rest_bgs = [
            mk_pyr_buf_bg(&dp2, &l1_0, &l2_0),
            mk_pyr_buf_bg(&dp2, &l1_1, &l2_1),
            mk_pyr_buf_bg(&dp3, &l2_0, &l3_0),
            mk_pyr_buf_bg(&dp3, &l2_1, &l3_1),
        ];

        // Directional flow scratch & L1 outputs
        let flow_l3 = mk_storage("flow_l3", (bw3 * bh3 * 8) as u64);
        let flow_l2_a = mk_storage("flow_l2_a", (bw2 * bh2 * 8) as u64);
        let flow_l2_b = mk_storage("flow_l2_b", (bw2 * bh2 * 8) as u64);
        let flow_l1_tmp = mk_storage("flow_l1_tmp", (bw1 * bh1 * 8) as u64);

        let flow_f1 = mk_storage("flow_f1", (bw1 * bh1 * 8) as u64);
        let flow_b1 = mk_storage("flow_b1", (bw1 * bh1 * 8) as u64);
        let err_f1 = mk_storage("err_f1", (bw1 * bh1 * 4) as u64);
        let err_b1 = mk_storage("err_b1", (bw1 * bh1 * 4) as u64);
        let dummy_err = mk_storage("dummy_err", 16);
        let cut_flag = mk_storage("cut_flag", 16);

        let dp_l3 = mk_uniform(
            "dir_l3",
            bytemuck::bytes_of(&DirParams {
                w: w3,
                h: h3,
                bw: bw3,
                bh: bh3,
                pbw: bw3,
                pbh: bh3,
                range: 6,
                lambda: 6,
            }),
        );
        let dp_l2 = mk_uniform(
            "dir_l2",
            bytemuck::bytes_of(&DirParams {
                w: w2,
                h: h2,
                bw: bw2,
                bh: bh2,
                pbw: bw3,
                pbh: bh3,
                range: 2,
                lambda: 6,
            }),
        );
        let dp_l1 = mk_uniform(
            "dir_l1",
            bytemuck::bytes_of(&DirParams {
                w: w1,
                h: h1,
                bw: bw1,
                bh: bh1,
                pbw: bw2,
                pbh: bh2,
                range: 2,
                lambda: 6,
            }),
        );

        let mk_dir_bg = |u: &wgpu::Buffer,
                         pa: &wgpu::Buffer,
                         pb: &wgpu::Buffer,
                         pin: &wgpu::Buffer,
                         pout: &wgpu::Buffer,
                         eout: &wgpu::Buffer| {
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("dir_bg"),
                layout: &ctx.dir_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: pa.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: pb.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: pin.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: pout.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: eout.as_entire_binding(),
                    },
                ],
            })
        };

        let mk_dir_chain = |pa1: &wgpu::Buffer,
                            pb1: &wgpu::Buffer,
                            pa2: &wgpu::Buffer,
                            pb2: &wgpu::Buffer,
                            pa3: &wgpu::Buffer,
                            pb3: &wgpu::Buffer,
                            out_flow: &wgpu::Buffer,
                            out_err: &wgpu::Buffer| DirFlowChain {
            bg_l3: mk_dir_bg(&dp_l3, pa3, pb3, &flow_l2_a, &flow_l3, &dummy_err),
            bg_l2_up: mk_dir_bg(&dp_l2, pa2, pb2, &flow_l3, &flow_l2_a, &dummy_err),
            bg_l2_j1: mk_dir_bg(&dp_l2, pa2, pb2, &flow_l2_a, &flow_l2_b, &dummy_err),
            bg_l1_up: mk_dir_bg(&dp_l1, pa1, pb1, &flow_l2_b, out_flow, &dummy_err),
            bg_l1_j1: mk_dir_bg(&dp_l1, pa1, pb1, out_flow, &flow_l1_tmp, &dummy_err),
            bg_l1_j2: mk_dir_bg(&dp_l1, pa1, pb1, &flow_l1_tmp, out_flow, &dummy_err),
            bg_l1_err: mk_dir_bg(&dp_l1, pa1, pb1, out_flow, &flow_l1_tmp, out_err),
        };

        let dir_chains_f = [
            mk_dir_chain(&l1_0, &l1_1, &l2_0, &l2_1, &l3_0, &l3_1, &flow_f1, &err_f1),
            mk_dir_chain(&l1_0, &l1_1, &l2_0, &l2_1, &l3_0, &l3_1, &flow_f1, &err_f1),
        ];
        let dir_chains_b = [
            mk_dir_chain(&l1_1, &l1_0, &l2_1, &l2_0, &l3_1, &l3_0, &flow_b1, &err_b1),
            mk_dir_chain(&l1_1, &l1_0, &l2_1, &l2_0, &l3_1, &l3_0, &flow_b1, &err_b1),
        ];

        // Midpoint L0 buffers
        let mid_a = mk_storage("mid_a", (bw4 * bh4 * 8) as u64);
        let mid_b = mk_storage("mid_b", (bw4 * bh4 * 8) as u64);
        let errs4 = mk_storage("errs4", (bw4 * bh4 * 4) as u64);

        let mp_0 = mk_uniform(
            "mp_0",
            bytemuck::bytes_of(&MidParams {
                w: w as u32,
                h: h as u32,
                bw4,
                bh4,
                bw1,
                bh1,
                pass_idx: 0,
                _pad: 0,
            }),
        );
        let mp_1 = mk_uniform(
            "mp_1",
            bytemuck::bytes_of(&MidParams {
                w: w as u32,
                h: h as u32,
                bw4,
                bh4,
                bw1,
                bh1,
                pass_idx: 1,
                _pad: 0,
            }),
        );

        let mk_mid_bg = |u: &wgpu::Buffer,
                         ta: &wgpu::TextureView,
                         tb: &wgpu::TextureView,
                         min: &wgpu::Buffer,
                         mout: &wgpu::Buffer| {
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mid_bg"),
                layout: &ctx.mid_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(ta),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(tb),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&samp_lin),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: flow_f1.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: flow_b1.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: min.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: mout.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: errs4.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: cut_flag.as_entire_binding(),
                    },
                ],
            })
        };

        let mid_bgs_init = [
            mk_mid_bg(&mp_0, &y_views[0], &y_views[1], &mid_b, &mid_a),
            mk_mid_bg(&mp_0, &y_views[1], &y_views[0], &mid_b, &mid_a),
        ];
        let mid_bgs_ref0 = [
            mk_mid_bg(&mp_0, &y_views[0], &y_views[1], &mid_a, &mid_b),
            mk_mid_bg(&mp_0, &y_views[1], &y_views[0], &mid_a, &mid_b),
        ];
        let mid_bgs_ref1 = [
            mk_mid_bg(&mp_1, &y_views[0], &y_views[1], &mid_b, &mid_a),
            mk_mid_bg(&mp_1, &y_views[1], &y_views[0], &mid_b, &mid_a),
        ];
        let mid_bgs_med = [
            mk_mid_bg(&mp_1, &y_views[0], &y_views[1], &mid_a, &mid_b),
            mk_mid_bg(&mp_1, &y_views[1], &y_views[0], &mid_a, &mid_b),
        ];

        let out_y = mk_out("out_y", y_bytes);
        let out_u = mk_out("out_u", uv_bytes);
        let out_v = mk_out("out_v", uv_bytes);
        let stg_y = mk_stg("stg_y", y_bytes);
        let stg_u = mk_stg("stg_u", uv_bytes);
        let stg_v = mk_stg("stg_v", uv_bytes);

        let zero_wp = WarpParams::zeroed();
        let mk_wp = |lbl: &str| mk_uniform(lbl, bytemuck::bytes_of(&zero_wp));
        let wp_y_buf = mk_wp("wp_y");
        let wp_u_buf = mk_wp("wp_u");
        let wp_v_buf = mk_wp("wp_v");

        let mk_warp_bg = |wp: &wgpu::Buffer,
                          pa: &wgpu::TextureView,
                          pb: &wgpu::TextureView,
                          po: &wgpu::Buffer| {
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("warp_bg"),
                layout: &ctx.warp_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wp.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(pa),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(pb),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::Sampler(&samp_lin),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: mid_b.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: errs4.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: flow_f1.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: err_f1.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: flow_b1.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: err_b1.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: cut_flag.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: po.as_entire_binding(),
                    },
                ],
            })
        };

        let warp_bgs_y = [
            mk_warp_bg(&wp_y_buf, &y_views[0], &y_views[1], &out_y),
            mk_warp_bg(&wp_y_buf, &y_views[1], &y_views[0], &out_y),
        ];
        let warp_bgs_u = [
            mk_warp_bg(&wp_u_buf, &u_views[0], &u_views[1], &out_u),
            mk_warp_bg(&wp_u_buf, &u_views[1], &u_views[0], &out_u),
        ];
        let warp_bgs_v = [
            mk_warp_bg(&wp_v_buf, &v_views[0], &v_views[1], &out_v),
            mk_warp_bg(&wp_v_buf, &v_views[1], &v_views[0], &out_v),
        ];

        let keep = vec![
            l1_0,
            l1_1,
            l2_0,
            l2_1,
            l3_0,
            l3_1,
            dp1,
            dp2,
            dp3,
            flow_l3,
            flow_l2_a,
            flow_l2_b,
            flow_l1_tmp,
            flow_f1,
            flow_b1,
            err_f1,
            err_b1,
            dummy_err,
            cut_flag,
            dp_l3,
            dp_l2,
            dp_l1,
            mid_a,
            mid_b,
            errs4,
            mp_0,
            mp_1,
        ];

        Self {
            ctx,
            w,
            h,
            y_bytes,
            uv_bytes,
            w1,
            h1,
            w2,
            h2,
            w3,
            h3,
            bw1,
            bh1,
            bw2,
            bh2,
            bw3,
            bh3,
            bw4,
            bh4,
            slots_y,
            slots_u,
            slots_v,
            pyr_l1_bgs,
            pyr_rest_bgs,
            dir_chains_f,
            dir_chains_b,
            mid_bgs_init,
            mid_bgs_ref0,
            mid_bgs_ref1,
            mid_bgs_med,
            out_y,
            out_u,
            out_v,
            stg_y,
            stg_u,
            stg_v,
            wp_y_buf,
            wp_u_buf,
            wp_v_buf,
            warp_bgs_y,
            warp_bgs_u,
            warp_bgs_v,
            prev_slot: 0,
            _keep_sampler: samp_lin,
            _keep_buffers: keep,
        }
    }

    fn write_tex(&self, tex: &wgpu::Texture, data: &[u8], tw: u32, th: u32) {
        self.ctx.queue.write_texture(
            tex.as_image_copy(),
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(tw),
                rows_per_image: Some(th),
            },
            wgpu::Extent3d {
                width: tw,
                height: th,
                depth_or_array_layers: 1,
            },
        );
    }

    pub fn upload_prev(&mut self, f: &Frame) {
        self.prev_slot = 0;
        self.write_tex(&self.slots_y[0], &f.y, self.w as u32, self.h as u32);
        self.write_tex(&self.slots_u[0], &f.u, self.w1, self.h1);
        self.write_tex(&self.slots_v[0], &f.v, self.w1, self.h1);
    }

    pub fn upload_next(&mut self, f: &Frame) {
        let next_slot = 1 - self.prev_slot;
        self.write_tex(&self.slots_y[next_slot], &f.y, self.w as u32, self.h as u32);
        self.write_tex(&self.slots_u[next_slot], &f.u, self.w1, self.h1);
        self.write_tex(&self.slots_v[next_slot], &f.v, self.w1, self.h1);
    }

    pub fn advance(&mut self) {
        self.prev_slot = 1 - self.prev_slot;
    }

    fn dispatch_dir(&self, pass: &mut wgpu::ComputePass<'_>, c: &DirFlowChain) {
        pass.set_pipeline(&self.ctx.coarse_l3_pipe);
        pass.set_bind_group(0, &c.bg_l3, &[]);
        pass.dispatch_workgroups(self.bw3 * self.bh3, 1, 1);

        pass.set_pipeline(&self.ctx.refine_up_pipe);
        pass.set_bind_group(0, &c.bg_l2_up, &[]);
        pass.dispatch_workgroups(self.bw2.div_ceil(8), self.bh2.div_ceil(8), 1);

        pass.set_pipeline(&self.ctx.refine_jacobi_pipe);
        pass.set_bind_group(0, &c.bg_l2_j1, &[]);
        pass.dispatch_workgroups(self.bw2.div_ceil(8), self.bh2.div_ceil(8), 1);

        pass.set_pipeline(&self.ctx.refine_up_pipe);
        pass.set_bind_group(0, &c.bg_l1_up, &[]);
        pass.dispatch_workgroups(self.bw1.div_ceil(8), self.bh1.div_ceil(8), 1);

        pass.set_pipeline(&self.ctx.refine_jacobi_pipe);
        pass.set_bind_group(0, &c.bg_l1_j1, &[]);
        pass.dispatch_workgroups(self.bw1.div_ceil(8), self.bh1.div_ceil(8), 1);

        pass.set_bind_group(0, &c.bg_l1_j2, &[]);
        pass.dispatch_workgroups(self.bw1.div_ceil(8), self.bh1.div_ceil(8), 1);

        pass.set_pipeline(&self.ctx.calc_dir_err_pipe);
        pass.set_bind_group(0, &c.bg_l1_err, &[]);
        pass.dispatch_workgroups(self.bw1.div_ceil(8), self.bh1.div_ceil(8), 1);
    }

    pub fn estimate(&self) {
        let s = self.prev_slot;
        let l1_bgs = &self.pyr_l1_bgs[s];
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("me_enc_v3opt"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("me_pass_v3opt"),
                timestamp_writes: None,
            });

            // 1. Hardware texture 2x2 downsample L0 -> L1, then buffer L1 -> L2 -> L3
            pass.set_pipeline(&self.ctx.down2_tex_pipe);
            pass.set_bind_group(0, &l1_bgs[0], &[]);
            pass.dispatch_workgroups(self.w1.div_ceil(8), self.h1.div_ceil(8), 1);
            pass.set_bind_group(0, &l1_bgs[1], &[]);
            pass.dispatch_workgroups(self.w1.div_ceil(8), self.h1.div_ceil(8), 1);

            pass.set_pipeline(&self.ctx.down2_u32_pipe);
            pass.set_bind_group(0, &self.pyr_rest_bgs[0], &[]);
            pass.dispatch_workgroups(self.w2.div_ceil(8), self.h2.div_ceil(8), 1);
            pass.set_bind_group(0, &self.pyr_rest_bgs[1], &[]);
            pass.dispatch_workgroups(self.w2.div_ceil(8), self.h2.div_ceil(8), 1);
            pass.set_bind_group(0, &self.pyr_rest_bgs[2], &[]);
            pass.dispatch_workgroups(self.w3.div_ceil(8), self.h3.div_ceil(8), 1);
            pass.set_bind_group(0, &self.pyr_rest_bgs[3], &[]);
            pass.dispatch_workgroups(self.w3.div_ceil(8), self.h3.div_ceil(8), 1);

            // 2. Bidirectional L3 -> L2 -> L1 flow
            self.dispatch_dir(&mut pass, &self.dir_chains_f[s]);
            self.dispatch_dir(&mut pass, &self.dir_chains_b[s]);

            // 3. L0 4x4 Midpoint Flow init + 2 Jacobi/sub-px refinement passes + outlier median + cut check
            let wg4x = self.bw4.div_ceil(8);
            let wg4y = self.bh4.div_ceil(8);
            pass.set_pipeline(&self.ctx.mid_init_pipe);
            pass.set_bind_group(0, &self.mid_bgs_init[s], &[]);
            pass.dispatch_workgroups(wg4x, wg4y, 1);

            pass.set_pipeline(&self.ctx.mid_refine_pipe);
            pass.set_bind_group(0, &self.mid_bgs_ref0[s], &[]);
            pass.dispatch_workgroups(wg4x, wg4y, 1);

            pass.set_bind_group(0, &self.mid_bgs_ref1[s], &[]);
            pass.dispatch_workgroups(wg4x, wg4y, 1);

            pass.set_pipeline(&self.ctx.mid_median_err_pipe);
            pass.set_bind_group(0, &self.mid_bgs_med[s], &[]);
            pass.dispatch_workgroups(wg4x, wg4y, 1);

            pass.set_pipeline(&self.ctx.reduce_cut_pipe);
            pass.set_bind_group(0, &self.mid_bgs_med[s], &[]);
            pass.dispatch_workgroups(1, 1, 1);
        }
        self.ctx.queue.submit(Some(enc.finish()));
    }

    pub fn interpolate_at(&self, t: f32) -> Frame {
        let wt_b = (t * 256.0).round().clamp(0.0, 256.0) as u32;
        let wp_y = WarpParams {
            w: self.w as u32,
            h: self.h as u32,
            bw_n: self.bw4,
            bh_n: self.bh4,
            bw1: self.bw1,
            bh1: self.bh1,
            blk: 4,
            occ_thresh: 24,
            wt_b,
            total_u32: self.y_bytes.div_ceil(4) as u32,
            is_chroma: 0,
            t_q8: wt_b,
            a_scale: t * 0.25,
            b_scale: (1.0 - t) * 0.25,
            inv_w: 1.0 / self.w as f32,
            inv_h: 1.0 / self.h as f32,
        };
        let cw = (self.w / 2) as u32;
        let ch = (self.h / 2) as u32;
        let wp_uv = WarpParams {
            w: cw,
            h: ch,
            bw_n: self.bw4,
            bh_n: self.bh4,
            bw1: self.bw1,
            bh1: self.bh1,
            blk: 2,
            occ_thresh: 18,
            wt_b,
            total_u32: self.uv_bytes.div_ceil(4) as u32,
            is_chroma: 1,
            t_q8: wt_b,
            a_scale: t * 0.125,
            b_scale: (1.0 - t) * 0.125,
            inv_w: 1.0 / cw as f32,
            inv_h: 1.0 / ch as f32,
        };
        self.ctx
            .queue
            .write_buffer(&self.wp_y_buf, 0, bytemuck::bytes_of(&wp_y));
        self.ctx
            .queue
            .write_buffer(&self.wp_u_buf, 0, bytemuck::bytes_of(&wp_uv));
        self.ctx
            .queue
            .write_buffer(&self.wp_v_buf, 0, bytemuck::bytes_of(&wp_uv));

        let slot = self.prev_slot;
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("warp_enc_v3opt"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("warp_pass_v3opt"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.ctx.warp_pipe);

            pass.set_bind_group(0, &self.warp_bgs_y[slot], &[]);
            pass.dispatch_workgroups(wp_y.total_u32.div_ceil(64), 1, 1);

            pass.set_bind_group(0, &self.warp_bgs_u[slot], &[]);
            pass.dispatch_workgroups(wp_uv.total_u32.div_ceil(64), 1, 1);

            pass.set_bind_group(0, &self.warp_bgs_v[slot], &[]);
            pass.dispatch_workgroups(wp_uv.total_u32.div_ceil(64), 1, 1);
        }

        enc.copy_buffer_to_buffer(&self.out_y, 0, &self.stg_y, 0, aligned_size(self.y_bytes));
        enc.copy_buffer_to_buffer(&self.out_u, 0, &self.stg_u, 0, aligned_size(self.uv_bytes));
        enc.copy_buffer_to_buffer(&self.out_v, 0, &self.stg_v, 0, aligned_size(self.uv_bytes));
        let idx = self.ctx.queue.submit(Some(enc.finish()));

        let sy = self.stg_y.slice(..);
        let su = self.stg_u.slice(..);
        let sv = self.stg_v.slice(..);
        sy.map_async(wgpu::MapMode::Read, |_| {});
        su.map_async(wgpu::MapMode::Read, |_| {});
        sv.map_async(wgpu::MapMode::Read, |_| {});

        let _ = self.ctx.device.poll(wgpu::PollType::Wait {
            submission_index: Some(idx),
            timeout: None,
        });

        let y = sy.get_mapped_range().unwrap()[..self.y_bytes].to_vec();
        let u = su.get_mapped_range().unwrap()[..self.uv_bytes].to_vec();
        let v = sv.get_mapped_range().unwrap()[..self.uv_bytes].to_vec();
        self.stg_y.unmap();
        self.stg_u.unmap();
        self.stg_v.unmap();

        Frame {
            y,
            u,
            v,
            w: self.w,
            h: self.h,
        }
    }
}
