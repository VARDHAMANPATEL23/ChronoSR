//! Vulkan/Metal GPU compute optical flow, framegen, and super-resolution engine (v2.5):
//!   1. Core rule: Ingest, 4-level Luma pyramid, and bidirectional flow ALWAYS run at input resolution (`in_w x in_h`)
//!   2. 4x-packed 3x3 Census (`R32Uint`) + L3->L1 bidirectional & midpoint flow (`Rg16Float`, `f16` enabled)
//!   3. Dual-resolution GPU layout: low-res input ring + high-res output (`out_w x out_h`) + TSR ping-pong history
//!   4. Unified Pass A (t < 1.0) & Pass B (original frame) supporting 4 upscale modes:
//!      - `none`: standard framegen / bilinear fallback
//!      - `sgsr`: Qualcomm SGSR v1 single-pass 12-tap edge-directed spatial upscaling + contrast sharpen
//!      - `fsr1`: AMD FSR 1.0 EASU 12-tap elliptical Lanczos-2 + 5-tap RCAS sharpening pass
//!      - `tsr`: Flow-guided Temporal Super-Resolution (5-tap Catmull-Rom + 3x3 YCoCg clamping + occlusion/HUD/cut guards)
//!   5. Split command submissions + optional hardware `TIMESTAMP_QUERY` per-pass GPU timings

use crate::interp::{nv12_size, Frame};
use crate::upscale::UpscaleMode;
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
    inv_dw: f32,
    inv_dh: f32,
    _pad0: u32,
    _pad1: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CutParams {
    w3: u32,
    h3: u32,
    total_px: u32,
    _pad: u32,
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
struct WarpParams {
    sw: u32,
    sh: u32,
    ow: u32,
    oh: u32,
    bw1: u32,
    bh1: u32,
    t_val: f32,
    dt_hist: f32,
    mode: u32,
    is_pass_b: u32,
    hist_valid: u32,
    sharpness: f32,
    scale_x: f32,
    scale_y: f32,
    inv_sw: f32,
    inv_sh: f32,
    inv_scw: f32,
    inv_sch: f32,
    inv_ow: f32,
    inv_oh: f32,
    uv_byte_off: u32,
    total_nv12_u32: u32,
    write_hi_y: u32,
    _pad0: u32,
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct RcasParams {
    ow: u32,
    oh: u32,
    total_y_u32: u32,
    sharpness: f32,
}

#[derive(Default, Clone, Copy, Debug)]
pub struct GpuPassTimings {
    pub prep_ms: f64,
    pub flow_fwd_ms: f64,
    pub flow_bwd_ms: f64,
    pub warp_a_ms: f64,
    pub warp_b_ms: f64,
    pub rcas_ms: f64,
    pub max_single_pass_ms: f64,
    pub prep_samples: u64,
    pub warp_a_samples: u64,
    pub warp_b_samples: u64,
    pub samples: u64,
}

fn build_shader_source(
    body: &str,
    use_f16: bool,
    pyr_fmt: &str,
    flow_fmt: &str,
    hist_y_fmt: &str,
    hist_uv_fmt: &str,
) -> String {
    let mut s = String::with_capacity(body.len() + 256);
    if use_f16 {
        s.push_str("enable f16;\nalias flt = f16;\nalias vec2f = vec2<f16>;\nalias vec3f = vec3<f16>;\nalias vec4f = vec4<f16>;\n");
    } else {
        s.push_str("alias flt = f32;\nalias vec2f = vec2<f32>;\nalias vec3f = vec3<f32>;\nalias vec4f = vec4<f32>;\n");
    }
    let replaced = body
        .replace("__PYR_FMT__", pyr_fmt)
        .replace("__FLOW_FMT__", flow_fmt)
        .replace("__HIST_Y_FMT__", hist_y_fmt)
        .replace("__HIST_UV_FMT__", hist_uv_fmt);
    s.push_str(&replaced);
    s
}

const SHADER_DOWN_BODY: &str = r#"
struct DownParams {
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    inv_dw: f32,
    inv_dh: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> dp: DownParams;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var samp_lin: sampler;
@group(0) @binding(3) var dst_pyr: texture_storage_2d<__PYR_FMT__, write>;

@compute @workgroup_size(8, 8, 1)
fn down2_pyr(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    if (x >= dp.dw || y >= dp.dh) { return; }
    let u = (f32(x) + 0.5) * dp.inv_dw;
    let v = (f32(y) + 0.5) * dp.inv_dh;
    let val = textureSampleLevel(src_tex, samp_lin, vec2<f32>(u, v), 0.0).r;
    textureStore(dst_pyr, vec2<i32>(i32(x), i32(y)), vec4<f32>(val, 0.0, 0.0, 1.0));
}
"#;

const SHADER_CENSUS_BODY: &str = r#"
struct DownParams {
    sw: u32,
    sh: u32,
    dw: u32,
    dh: u32,
    inv_dw: f32,
    inv_dh: f32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> dp: DownParams;
@group(0) @binding(1) var src_tex: texture_2d<f32>;
@group(0) @binding(2) var dst_cen: texture_storage_2d<r32uint, write>;

var<workgroup> sh_y: array<f32, 340>;

// Packs 4 horizontal 3x3 (8-bit) Census codes into a single R32Uint texel (32x8 pixels per workgroup)
@compute @workgroup_size(8, 8, 1)
fn census_3x3_packed(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid2: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let base_x = i32(wid.x * 32u);
    let base_y = i32(wid.y * 8u);
    let wi = i32(dp.dw);
    let hi = i32(dp.dh);

    for (var k: u32 = lid; k < 340u; k = k + 64u) {
        let sx = i32(k % 34u);
        let sy = i32(k / 34u);
        let gx = clamp(base_x - 1 + sx, 0, wi - 1);
        let gy = clamp(base_y - 1 + sy, 0, hi - 1);
        sh_y[k] = textureLoad(src_tex, vec2<i32>(gx, gy), 0).r;
    }
    workgroupBarrier();

    let gx4 = wid.x * 8u + lid2.x;
    let y = wid.y * 8u + lid2.y;
    let pw = (dp.dw + 3u) >> 2u;
    if (gx4 >= pw || y >= dp.dh) { return; }

    let cy = lid2.y + 1u;
    let r_m = (cy - 1u) * 34u;
    let r_0 = cy * 34u;
    let r_p = (cy + 1u) * 34u;
    let dz = 2.0 / 255.0;

    var packed: u32 = 0u;
    for (var p: u32 = 0u; p < 4u; p = p + 1u) {
        let cx = lid2.x * 4u + p + 1u;
        let c = sh_y[r_0 + cx] + dz;
        var bits: u32 = 0u;
        if (sh_y[r_m + cx - 1u] > c) { bits = bits | 1u; }
        if (sh_y[r_m + cx]      > c) { bits = bits | 2u; }
        if (sh_y[r_m + cx + 1u] > c) { bits = bits | 4u; }
        if (sh_y[r_0 + cx - 1u] > c) { bits = bits | 8u; }
        if (sh_y[r_0 + cx + 1u] > c) { bits = bits | 16u; }
        if (sh_y[r_p + cx - 1u] > c) { bits = bits | 32u; }
        if (sh_y[r_p + cx]      > c) { bits = bits | 64u; }
        if (sh_y[r_p + cx + 1u] > c) { bits = bits | 128u; }
        packed = packed | (bits << (p * 8u));
    }
    textureStore(dst_cen, vec2<i32>(i32(gx4), i32(y)), vec4<u32>(packed, 0u, 0u, 0u));
}
"#;

const SHADER_CUT_BODY: &str = r#"
struct CutParams {
    w3: u32,
    h3: u32,
    total_px: u32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> cp: CutParams;
@group(0) @binding(1) var l3_a: texture_2d<f32>;
@group(0) @binding(2) var l3_b: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> cut_flag: array<u32>;

var<workgroup> sh_mad: array<u32, 256>;
var<workgroup> sh_ha: array<atomic<u32>, 16>;
var<workgroup> sh_hb: array<atomic<u32>, 16>;

@compute @workgroup_size(256, 1, 1)
fn scene_cut_l3(@builtin(local_invocation_index) lid: u32) {
    if (lid < 16u) {
        atomicStore(&sh_ha[lid], 0u);
        atomicStore(&sh_hb[lid], 0u);
    }
    workgroupBarrier();

    var local_sum: u32 = 0u;
    var la: array<u32, 16>;
    var lb: array<u32, 16>;
    for (var b: u32 = 0u; b < 16u; b = b + 1u) {
        la[b] = 0u;
        lb[b] = 0u;
    }

    let tot = cp.total_px;
    for (var idx: u32 = lid; idx < tot; idx = idx + 256u) {
        let x = i32(idx % cp.w3);
        let y = i32(idx / cp.w3);
        let ya = u32(round(clamp(textureLoad(l3_a, vec2<i32>(x, y), 0).r, 0.0, 1.0) * 255.0));
        let yb = u32(round(clamp(textureLoad(l3_b, vec2<i32>(x, y), 0).r, 0.0, 1.0) * 255.0));
        local_sum = local_sum + select(yb - ya, ya - yb, ya >= yb);
        let ba = min(ya >> 4u, 15u);
        let bb = min(yb >> 4u, 15u);
        la[ba] = la[ba] + 1u;
        lb[bb] = lb[bb] + 1u;
    }

    sh_mad[lid] = local_sum;
    for (var b: u32 = 0u; b < 16u; b = b + 1u) {
        if (la[b] != 0u) { atomicAdd(&sh_ha[b], la[b]); }
        if (lb[b] != 0u) { atomicAdd(&sh_hb[b], lb[b]); }
    }
    workgroupBarrier();

    for (var s: u32 = 128u; s > 0u; s = s >> 1u) {
        if (lid < s) {
            sh_mad[lid] = sh_mad[lid] + sh_mad[lid + s];
        }
        workgroupBarrier();
    }

    if (lid == 0u) {
        var hist_l1: u32 = 0u;
        for (var b: u32 = 0u; b < 16u; b = b + 1u) {
            let ca = atomicLoad(&sh_ha[b]);
            let cb = atomicLoad(&sh_hb[b]);
            hist_l1 = hist_l1 + select(cb - ca, ca - cb, ca >= cb);
        }
        let n_f = f32(max(tot, 1u));
        let mad = f32(sh_mad[0]) / n_f;
        let hist_diff = f32(hist_l1) / (2.0 * n_f);
        let is_cut = (hist_diff > 0.30 && mad > 18.0) || (mad > 28.0 && hist_diff > 0.14) || (mad > 40.0);
        cut_flag[0] = select(0u, 1u, is_cut);
    }
}
"#;

const SHADER_FLOW_BODY: &str = r#"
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
@group(0) @binding(1) var cen_a: texture_2d<u32>;
@group(0) @binding(2) var cen_b: texture_2d<u32>;
@group(0) @binding(3) var prev_flow: texture_2d<f32>;
@group(0) @binding(4) var flow_out: texture_storage_2d<__FLOW_FMT__, write>;
@group(0) @binding(5) var<storage, read> cut_flag: array<u32>;
@group(0) @binding(6) var pyr_a: texture_2d<f32>;
@group(0) @binding(7) var pyr_b: texture_2d<f32>;
@group(0) @binding(8) var samp_lin: sampler;

fn load_pyr_quad_a(bx: i32, by: i32) -> vec4<f32> {
    let inv_w = 1.0 / f32(p.w);
    let inv_h = 1.0 / f32(p.h);
    let x0 = (f32(bx) + 1.0) * inv_w;
    let x1 = (f32(bx) + 3.0) * inv_w;
    let y0 = (f32(by) + 1.0) * inv_h;
    let y1 = (f32(by) + 3.0) * inv_h;
    return vec4<f32>(
        textureSampleLevel(pyr_a, samp_lin, vec2<f32>(x0, y0), 0.0).r,
        textureSampleLevel(pyr_a, samp_lin, vec2<f32>(x1, y0), 0.0).r,
        textureSampleLevel(pyr_a, samp_lin, vec2<f32>(x0, y1), 0.0).r,
        textureSampleLevel(pyr_a, samp_lin, vec2<f32>(x1, y1), 0.0).r,
    );
}

fn luma_sad_cost(qa: vec4<f32>, b0x: i32, b0y: i32) -> u32 {
    let inv_w = 1.0 / f32(p.w);
    let inv_h = 1.0 / f32(p.h);
    let x0 = (f32(b0x) + 1.0) * inv_w;
    let x1 = (f32(b0x) + 3.0) * inv_w;
    let y0 = (f32(b0y) + 1.0) * inv_h;
    let y1 = (f32(b0y) + 3.0) * inv_h;
    let qb = vec4<f32>(
        textureSampleLevel(pyr_b, samp_lin, vec2<f32>(x0, y0), 0.0).r,
        textureSampleLevel(pyr_b, samp_lin, vec2<f32>(x1, y0), 0.0).r,
        textureSampleLevel(pyr_b, samp_lin, vec2<f32>(x0, y1), 0.0).r,
        textureSampleLevel(pyr_b, samp_lin, vec2<f32>(x1, y1), 0.0).r,
    );
    let d = abs(qa - qb);
    return u32((d.x + d.y + d.z + d.w) * 96.0);
}

fn load_cen_a_4x4(bx: i32, by: i32) -> array<u32, 4> {
    var a: array<u32, 4>;
    let wx = bx >> 2;
    let max_y = i32(p.h) - 1;
    let cw = min(bx + 4, i32(p.w)) - bx;
    let mask = select(0xffffffffu, (1u << (u32(cw) * 8u)) - 1u, cw < 4);
    for (var r: i32 = 0; r < 4; r = r + 1) {
        let yy = min(by + r, max_y);
        a[r] = textureLoad(cen_a, vec2<i32>(wx, yy), 0).x & mask;
    }
    return a;
}

fn hamming_4x4(a: ptr<function, array<u32, 4>>, bx: i32, by: i32, vx: i32, vy: i32) -> u32 {
    let wi = i32(p.w);
    let hi = i32(p.h);
    let cw = min(bx + 4, wi) - bx;
    let ch = min(by + 4, hi) - by;
    let b0x = bx + vx;
    let b0y = by + vy;
    if (b0x < 0 || b0y < 0 || b0x + cw > wi || b0y + ch > hi) {
        return 0xffffffffu;
    }
    let pw = (wi + 3) >> 2;
    let wx = b0x >> 2;
    let rem = u32(b0x) & 3u;
    let mask = select(0xffffffffu, (1u << (u32(cw) * 8u)) - 1u, cw < 4);
    let max_y = hi - 1;
    var s: u32 = 0u;
    if (rem == 0u) {
        for (var r: i32 = 0; r < ch; r = r + 1) {
            let yy = min(b0y + r, max_y);
            let cb = textureLoad(cen_b, vec2<i32>(wx, yy), 0).x & mask;
            s = s + countOneBits((*a)[r] ^ cb);
        }
    } else {
        let wx1 = min(wx + 1, pw - 1);
        let sh_r = rem * 8u;
        let sh_l = (4u - rem) * 8u;
        for (var r: i32 = 0; r < ch; r = r + 1) {
            let yy = min(b0y + r, max_y);
            let w0 = textureLoad(cen_b, vec2<i32>(wx, yy), 0).x;
            let w1 = textureLoad(cen_b, vec2<i32>(wx1, yy), 0).x;
            let cb = ((w0 >> sh_r) | (w1 << sh_l)) & mask;
            s = s + countOneBits((*a)[r] ^ cb);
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

fn reg_cost(ham: u32, sad: u32, v: vec2<i32>, med: vec2<i32>) -> u32 {
    if (ham == 0xffffffffu) { return 0xffffffffu; }
    let sm = p.lambda * u32(abs(v.x - med.x) + abs(v.y - med.y));
    return ham + sad + sm;
}

fn load_flow_i(x: i32, y: i32) -> vec2<i32> {
    let f = textureLoad(prev_flow, vec2<i32>(x, y), 0).xy;
    return vec2<i32>(i32(round(f.x)), i32(round(f.y)));
}

var<workgroup> sh_cost: array<u32, 64>;
var<workgroup> sh_vx: array<i32, 64>;
var<workgroup> sh_vy: array<i32, 64>;

@compute @workgroup_size(64, 1, 1)
fn coarse_l3(@builtin(workgroup_id) wid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let bi = wid.x;
    if (bi >= p.bw * p.bh) { return; }
    let bxi = i32(bi % p.bw);
    let byi = i32(bi / p.bw);
    if (cut_flag[0] != 0u) {
        if (lid == 0u) {
            textureStore(flow_out, vec2<i32>(bxi, byi), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        }
        return;
    }

    let bx = bxi * 4;
    let by = byi * 4;
    var a_blk = load_cen_a_4x4(bx, by);
    let qa = load_pyr_quad_a(bx, by);

    var best_cost: u32 = 0xffffffffu;
    var best_vx: i32 = 0;
    var best_vy: i32 = 0;

    if (lid == 0u) {
        let h0 = hamming_4x4(&a_blk, bx, by, 0, 0);
        if (h0 != 0xffffffffu) {
            best_cost = h0 + luma_sad_cost(qa, bx, by);
        }
    }

    let r = p.range;
    let side = u32(r * 2 + 1);
    let total = side * side;
    for (var idx: u32 = lid; idx < total; idx = idx + 64u) {
        let vy = i32(idx / side) - r;
        let vx = i32(idx % side) - r;
        if (vx == 0 && vy == 0) { continue; }
        let s = hamming_4x4(&a_blk, bx, by, vx, vy);
        if (s != 0xffffffffu) {
            let sad = luma_sad_cost(qa, bx + vx, by + vy);
            let pen = 2u * u32(abs(vx) + abs(vy));
            let c = s + sad + pen;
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
        textureStore(flow_out, vec2<i32>(bxi, byi), vec4<f32>(f32(fvx), f32(fvy), 0.0, 1.0));
    }
}

@compute @workgroup_size(8, 8, 1)
fn refine_up(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bi = gid.x;
    let bj = gid.y;
    if (bi >= p.bw || bj >= p.bh) { return; }
    if (cut_flag[0] != 0u) {
        textureStore(flow_out, vec2<i32>(i32(bi), i32(bj)), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let bx = i32(bi * 4u);
    let by = i32(bj * 4u);
    var a_blk = load_cen_a_4x4(bx, by);
    let qa = load_pyr_quad_a(bx, by);

    let pi = min(i32(bi / 2u), i32(p.pbw) - 1);
    let pj = min(i32(bj / 2u), i32(p.pbh) - 1);
    let pim = max(pi - 1, 0);
    let pip = min(pi + 1, i32(p.pbw) - 1);
    let pjm = max(pj - 1, 0);
    let pjp = min(pj + 1, i32(p.pbh) - 1);

    let pc = load_flow_i(pi, pj) * 2;
    let pw = load_flow_i(pim, pj) * 2;
    let pe = load_flow_i(pip, pj) * 2;
    let pn = load_flow_i(pi, pjm) * 2;
    let ps = load_flow_i(pi, pjp) * 2;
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
        let h = hamming_4x4(&a_blk, bx, by, cand.x, cand.y);
        let c = reg_cost(h, select(0u, luma_sad_cost(qa, bx + cand.x, by + cand.y), h != 0xffffffffu), cand, med);
        if (c < best_cost) {
            best_cost = c;
            best = cand;
        }
    }

    let seed = best;
    var cross2 = array<vec2<i32>, 4>(
        vec2<i32>(-2, 0), vec2<i32>(2, 0), vec2<i32>(0, -2), vec2<i32>(0, 2)
    );
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let v = seed + cross2[k];
        let h = hamming_4x4(&a_blk, bx, by, v.x, v.y);
        let c = reg_cost(h, select(0u, luma_sad_cost(qa, bx + v.x, by + v.y), h != 0xffffffffu), v, med);
        if (c < best_cost) {
            best_cost = c;
            best = v;
        }
    }
    let seed1 = best;
    var cross1 = array<vec2<i32>, 4>(
        vec2<i32>(-1, 0), vec2<i32>(1, 0), vec2<i32>(0, -1), vec2<i32>(0, 1)
    );
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let v = seed1 + cross1[k];
        let h = hamming_4x4(&a_blk, bx, by, v.x, v.y);
        let c = reg_cost(h, select(0u, luma_sad_cost(qa, bx + v.x, by + v.y), h != 0xffffffffu), v, med);
        if (c < best_cost) {
            best_cost = c;
            best = v;
        }
    }
    textureStore(flow_out, vec2<i32>(i32(bi), i32(bj)), vec4<f32>(f32(best.x), f32(best.y), 0.0, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn refine_jacobi(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bi = gid.x;
    let bj = gid.y;
    if (bi >= p.bw || bj >= p.bh) { return; }
    if (cut_flag[0] != 0u) {
        textureStore(flow_out, vec2<i32>(i32(bi), i32(bj)), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let bxi = i32(bi);
    let byi = i32(bj);
    let bx = bxi * 4;
    let by = byi * 4;
    var a_blk = load_cen_a_4x4(bx, by);
    let qa = load_pyr_quad_a(bx, by);

    let im = max(bxi - 1, 0);
    let ip = min(bxi + 1, i32(p.bw) - 1);
    let jm = max(byi - 1, 0);
    let jp = min(byi + 1, i32(p.bh) - 1);

    let c0 = load_flow_i(bxi, byi);
    let vn = load_flow_i(bxi, jm);
    let vs = load_flow_i(bxi, jp);
    let vw = load_flow_i(im, byi);
    let ve = load_flow_i(ip, byi);
    let med = median4(vn, vs, vw, ve);

    var best = c0;
    let h_c0 = hamming_4x4(&a_blk, bx, by, c0.x, c0.y);
    var best_cost = reg_cost(h_c0, select(0u, luma_sad_cost(qa, bx + c0.x, by + c0.y), h_c0 != 0xffffffffu), c0, med);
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
        let h = hamming_4x4(&a_blk, bx, by, cand.x, cand.y);
        let c = reg_cost(h, select(0u, luma_sad_cost(qa, bx + cand.x, by + cand.y), h != 0xffffffffu), cand, med);
        if (c < best_cost) {
            best_cost = c;
            best = cand;
        }
    }

    let seed = best;
    var cross1 = array<vec2<i32>, 4>(
        vec2<i32>(-1, 0), vec2<i32>(1, 0), vec2<i32>(0, -1), vec2<i32>(0, 1)
    );
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let v = seed + cross1[k];
        let h = hamming_4x4(&a_blk, bx, by, v.x, v.y);
        let c = reg_cost(h, select(0u, luma_sad_cost(qa, bx + v.x, by + v.y), h != 0xffffffffu), v, med);
        if (c < best_cost) {
            best_cost = c;
            best = v;
        }
    }
    textureStore(flow_out, vec2<i32>(bxi, byi), vec4<f32>(f32(best.x), f32(best.y), 0.0, 1.0));
}
"#;

const SHADER_MID_BODY: &str = r#"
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
@group(0) @binding(1) var cen_a: texture_2d<u32>;
@group(0) @binding(2) var cen_b: texture_2d<u32>;
@group(0) @binding(3) var flow_f1: texture_2d<f32>;
@group(0) @binding(4) var flow_b1: texture_2d<f32>;
@group(0) @binding(5) var mid_in: texture_2d<f32>;
@group(0) @binding(6) var mid_out: texture_storage_2d<__FLOW_FMT__, write>;
@group(0) @binding(7) var<storage, read> cut_flag: array<u32>;
@group(0) @binding(8) var pyr_a: texture_2d<f32>;
@group(0) @binding(9) var pyr_b: texture_2d<f32>;
@group(0) @binding(10) var samp_lin: sampler;

fn floor_div2(v: i32) -> i32 {
    return select(v / 2, (v - 1) / 2, (v < 0) && ((v & 1) != 0));
}

fn load_packed_4px(tex: texture_2d<u32>, x: i32, y: i32, pw: i32, mask: u32) -> u32 {
    let wx = x >> 2;
    let rem = u32(x) & 3u;
    let w0 = textureLoad(tex, vec2<i32>(wx, y), 0).x;
    if (rem == 0u) {
        return w0 & mask;
    }
    let w1 = textureLoad(tex, vec2<i32>(min(wx + 1, pw - 1), y), 0).x;
    return ((w0 >> (rem * 8u)) | (w1 << ((4u - rem) * 8u))) & mask;
}

fn sym_luma_sad(a0x: i32, a0y: i32, b0x: i32, b0y: i32) -> u32 {
    let inv_w = 1.0 / f32(p.w);
    let inv_h = 1.0 / f32(p.h);
    let ax0 = (f32(a0x) + 1.0) * inv_w;
    let ax1 = (f32(a0x) + 3.0) * inv_w;
    let ay0 = (f32(a0y) + 1.0) * inv_h;
    let ay1 = (f32(a0y) + 3.0) * inv_h;
    let bx0 = (f32(b0x) + 1.0) * inv_w;
    let bx1 = (f32(b0x) + 3.0) * inv_w;
    let by0 = (f32(b0y) + 1.0) * inv_h;
    let by1 = (f32(b0y) + 3.0) * inv_h;
    let qa = vec4<f32>(
        textureSampleLevel(pyr_a, samp_lin, vec2<f32>(ax0, ay0), 0.0).r,
        textureSampleLevel(pyr_a, samp_lin, vec2<f32>(ax1, ay0), 0.0).r,
        textureSampleLevel(pyr_a, samp_lin, vec2<f32>(ax0, ay1), 0.0).r,
        textureSampleLevel(pyr_a, samp_lin, vec2<f32>(ax1, ay1), 0.0).r,
    );
    let qb = vec4<f32>(
        textureSampleLevel(pyr_b, samp_lin, vec2<f32>(bx0, by0), 0.0).r,
        textureSampleLevel(pyr_b, samp_lin, vec2<f32>(bx1, by0), 0.0).r,
        textureSampleLevel(pyr_b, samp_lin, vec2<f32>(bx0, by1), 0.0).r,
        textureSampleLevel(pyr_b, samp_lin, vec2<f32>(bx1, by1), 0.0).r,
    );
    let d = abs(qa - qb);
    return u32((d.x + d.y + d.z + d.w) * 96.0);
}

fn sym_hamming_4x4(bx: i32, by: i32, vx: i32, vy: i32) -> u32 {
    let ax = floor_div2(vx);
    let ay = floor_div2(vy);
    let bx_off = vx - ax;
    let by_off = vy - ay;
    let wi = i32(p.w);
    let hi = i32(p.h);
    let cw = min(bx + 4, wi) - bx;
    let ch = min(by + 4, hi) - by;
    let a0x = bx - ax;
    let a0y = by - ay;
    let b0x = bx + bx_off;
    let b0y = by + by_off;
    if (a0x < 0 || a0y < 0 || a0x + cw > wi || a0y + ch > hi ||
        b0x < 0 || b0y < 0 || b0x + cw > wi || b0y + ch > hi) {
        return 0xffffffffu;
    }
    let pw = (wi + 3) >> 2;
    let mask = select(0xffffffffu, (1u << (u32(cw) * 8u)) - 1u, cw < 4);
    let max_y = hi - 1;
    var s: u32 = 0u;
    for (var r: i32 = 0; r < ch; r = r + 1) {
        let ya = min(a0y + r, max_y);
        let yb = min(b0y + r, max_y);
        let ca = load_packed_4px(cen_a, a0x, ya, pw, mask);
        let cb = load_packed_4px(cen_b, b0x, yb, pw, mask);
        s = s + countOneBits(ca ^ cb);
    }
    return s + sym_luma_sad(a0x, a0y, b0x, b0y);
}

fn load_f(x: i32, y: i32) -> vec2<i32> {
    let f = textureLoad(flow_f1, vec2<i32>(x, y), 0).xy;
    return vec2<i32>(i32(round(f.x)), i32(round(f.y)));
}

fn load_b(x: i32, y: i32) -> vec2<i32> {
    let f = textureLoad(flow_b1, vec2<i32>(x, y), 0).xy;
    return vec2<i32>(i32(round(f.x)), i32(round(f.y)));
}

fn load_m(x: i32, y: i32) -> vec2<i32> {
    let f = textureLoad(mid_in, vec2<i32>(x, y), 0).xy;
    return vec2<i32>(i32(round(f.x)), i32(round(f.y)));
}

fn median4_m(a: vec2<i32>, b: vec2<i32>, c: vec2<i32>, d: vec2<i32>) -> vec2<i32> {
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

fn reg_cost_m(ham: u32, v: vec2<i32>, med: vec2<i32>) -> u32 {
    if (ham == 0xffffffffu) { return 0xffffffffu; }
    return ham + p.lambda * u32(abs(v.x - med.x) + abs(v.y - med.y));
}

@compute @workgroup_size(8, 8, 1)
fn mid_init_l1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bi = gid.x;
    let bj = gid.y;
    if (bi >= p.bw || bj >= p.bh) { return; }
    let bxi = i32(bi);
    let byi = i32(bj);
    if (cut_flag[0] != 0u) {
        textureStore(mid_out, vec2<i32>(bxi, byi), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let bx = bxi * 4;
    let by = byi * 4;
    let fc = load_f(bxi, byi);
    let bc = load_b(bxi, byi);
    let afx = clamp(bxi - fc.x / 8, 0, i32(p.bw) - 1);
    let afy = clamp(byi - fc.y / 8, 0, i32(p.bh) - 1);
    let abx = clamp(bxi - bc.x / 8, 0, i32(p.bw) - 1);
    let aby = clamp(byi - bc.y / 8, 0, i32(p.bh) - 1);
    let im = max(bxi - 1, 0);
    let ip = min(bxi + 1, i32(p.bw) - 1);
    let jm = max(byi - 1, 0);
    let jp = min(byi + 1, i32(p.bh) - 1);
    let im2 = max(bxi - 2, 0);
    let ip2 = min(bxi + 2, i32(p.bw) - 1);
    let jm2 = max(byi - 2, 0);
    let jp2 = min(byi + 2, i32(p.bh) - 1);

    let med_f = median4_m(load_f(bxi, jm), load_f(bxi, jp), load_f(im, byi), load_f(ip, byi));
    let med_b = -median4_m(load_b(bxi, jm), load_b(bxi, jp), load_b(im, byi), load_b(ip, byi));
    var cands = array<vec2<i32>, 15>(
        vec2<i32>(0, 0),
        fc,
        -bc,
        load_f(afx, afy),
        -load_b(abx, aby),
        load_f(im, byi),
        load_f(ip, byi),
        load_f(bxi, jm),
        load_f(bxi, jp),
        -load_b(im2, byi),
        -load_b(ip2, byi),
        load_f(bxi, jm2),
        load_f(bxi, jp2),
        med_f,
        med_b,
    );
    var best = vec2<i32>(0, 0);
    var best_cost: u32 = 0xffffffffu;
    for (var k: u32 = 0u; k < 15u; k = k + 1u) {
        let cand = cands[k];
        var dup = false;
        for (var m: u32 = 0u; m < k; m = m + 1u) {
            if (all(cand == cands[m])) { dup = true; break; }
        }
        if (dup) { continue; }
        var s = sym_hamming_4x4(bx, by, cand.x, cand.y);
        if (s != 0xffffffffu) {
            s += 2u * min(u32(abs(cand.x - med_f.x) + abs(cand.y - med_f.y)),
                          u32(abs(cand.x - med_b.x) + abs(cand.y - med_b.y)));
        }
        if (s < best_cost) {
            best_cost = s;
            best = cand;
        }
    }
    textureStore(mid_out, vec2<i32>(bxi, byi), vec4<f32>(f32(best.x), f32(best.y), 0.0, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn mid_refine_l1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bi = gid.x;
    let bj = gid.y;
    if (bi >= p.bw || bj >= p.bh) { return; }
    let bxi = i32(bi);
    let byi = i32(bj);
    if (cut_flag[0] != 0u) {
        textureStore(mid_out, vec2<i32>(bxi, byi), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let bx = bxi * 4;
    let by = byi * 4;
    let im = max(bxi - 1, 0);
    let ip = min(bxi + 1, i32(p.bw) - 1);
    let jm = max(byi - 1, 0);
    let jp = min(byi + 1, i32(p.bh) - 1);

    let c0 = load_m(bxi, byi);
    let vn = load_m(bxi, jm);
    let vs = load_m(bxi, jp);
    let vw = load_m(im, byi);
    let ve = load_m(ip, byi);
    let med = median4_m(vn, vs, vw, ve);

    var best = c0;
    var best_cost = reg_cost_m(sym_hamming_4x4(bx, by, c0.x, c0.y), c0, med);
    var cands = array<vec2<i32>, 6>(vn, vs, vw, ve, med, vec2<i32>(0, 0));
    for (var k: u32 = 0u; k < 6u; k = k + 1u) {
        let cand = cands[k];
        var dup = all(cand == c0);
        if (!dup) {
            for (var m: u32 = 0u; m < k; m = m + 1u) {
                if (all(cand == cands[m])) { dup = true; break; }
            }
        }
        if (dup) { continue; }
        let c = reg_cost_m(sym_hamming_4x4(bx, by, cand.x, cand.y), cand, med);
        if (c < best_cost) {
            best_cost = c;
            best = cand;
        }
    }

    let seed = best;
    var cross = array<vec2<i32>, 4>(vec2<i32>(-1, 0), vec2<i32>(1, 0), vec2<i32>(0, -1), vec2<i32>(0, 1));
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let v = seed + cross[k];
        let c = reg_cost_m(sym_hamming_4x4(bx, by, v.x, v.y), v, med);
        if (c < best_cost) {
            best_cost = c;
            best = v;
        }
    }
    textureStore(mid_out, vec2<i32>(bxi, byi), vec4<f32>(f32(best.x), f32(best.y), 0.0, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn subpixel_mid_l1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bi = gid.x;
    let bj = gid.y;
    if (bi >= p.bw || bj >= p.bh) { return; }
    let bxi = i32(bi);
    let byi = i32(bj);
    if (cut_flag[0] != 0u) {
        textureStore(mid_out, vec2<i32>(bxi, byi), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let v = load_m(bxi, byi);
    if (v.x == 0 && v.y == 0) {
        textureStore(mid_out, vec2<i32>(bxi, byi), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let bx = bxi * 4;
    let by = byi * 4;
    let c0 = sym_hamming_4x4(bx, by, v.x, v.y);
    if (c0 == 0xffffffffu) {
        textureStore(mid_out, vec2<i32>(bxi, byi), vec4<f32>(f32(v.x), f32(v.y), 0.0, 1.0));
        return;
    }
    let cl = sym_hamming_4x4(bx, by, v.x - 1, v.y);
    let cr = sym_hamming_4x4(bx, by, v.x + 1, v.y);
    let cu = sym_hamming_4x4(bx, by, v.x, v.y - 1);
    let cd = sym_hamming_4x4(bx, by, v.x, v.y + 1);
    var dx: f32 = 0.0;
    if (cl != 0xffffffffu && cr != 0xffffffffu && cl >= c0 && cr >= c0) {
        let denom = f32(cl + cr) - 2.0 * f32(c0);
        if (denom > 1.0) {
            dx = clamp(0.5 * f32(i32(cl) - i32(cr)) / denom, -0.5, 0.5);
        }
    }
    var dy: f32 = 0.0;
    if (cu != 0xffffffffu && cd != 0xffffffffu && cu >= c0 && cd >= c0) {
        let denom = f32(cu + cd) - 2.0 * f32(c0);
        if (denom > 1.0) {
            dy = clamp(0.5 * f32(i32(cu) - i32(cd)) / denom, -0.5, 0.5);
        }
    }
    textureStore(mid_out, vec2<i32>(bxi, byi), vec4<f32>(f32(v.x) + dx, f32(v.y) + dy, 0.0, 1.0));
}
"#;

const SHADER_WARP_BODY: &str = r#"
struct WarpParams {
    sw: u32,
    sh: u32,
    ow: u32,
    oh: u32,
    bw1: u32,
    bh1: u32,
    t_val: f32,
    dt_hist: f32,
    mode: u32,
    is_pass_b: u32,
    hist_valid: u32,
    sharpness: f32,
    scale_x: f32,
    scale_y: f32,
    inv_sw: f32,
    inv_sh: f32,
    inv_scw: f32,
    inv_sch: f32,
    inv_ow: f32,
    inv_oh: f32,
    uv_byte_off: u32,
    total_nv12_u32: u32,
    write_hi_y: u32,
    _pad0: u32,
};

@group(0) @binding(0) var<uniform> wp: WarpParams;
@group(0) @binding(1) var y0_tex: texture_2d<f32>;
@group(0) @binding(2) var y1_tex: texture_2d<f32>;
@group(0) @binding(3) var uv0_tex: texture_2d<f32>;
@group(0) @binding(4) var uv1_tex: texture_2d<f32>;
@group(0) @binding(5) var samp_lin: sampler;
@group(0) @binding(6) var flow_f1: texture_2d<f32>;
@group(0) @binding(7) var flow_b1: texture_2d<f32>;
@group(0) @binding(8) var flow_m1: texture_2d<f32>;
@group(0) @binding(9) var<storage, read> cut_flag: array<u32>;
@group(0) @binding(10) var hist_y_prev: texture_2d<f32>;
@group(0) @binding(11) var hist_uv_prev: texture_2d<f32>;
@group(0) @binding(12) var hist_y_curr: texture_storage_2d<__HIST_Y_FMT__, write>;
@group(0) @binding(13) var hist_uv_curr: texture_storage_2d<__HIST_UV_FMT__, write>;
@group(0) @binding(14) var hi_y_out: texture_storage_2d<__HIST_Y_FMT__, write>;
@group(0) @binding(15) var<storage, read_write> out_nv12: array<u32>;

fn sample_y0(px: f32, py: f32) -> flt {
    let uv = vec2<f32>((px + 0.5) * wp.inv_sw, (py + 0.5) * wp.inv_sh);
    return flt(textureSampleLevel(y0_tex, samp_lin, uv, 0.0).r);
}

fn sample_y1(px: f32, py: f32) -> flt {
    let uv = vec2<f32>((px + 0.5) * wp.inv_sw, (py + 0.5) * wp.inv_sh);
    return flt(textureSampleLevel(y1_tex, samp_lin, uv, 0.0).r);
}

fn sample_uv0(sx: f32, sy: f32) -> vec2f {
    let uv = vec2<f32>((sx + 0.5) * wp.inv_scw, (sy + 0.5) * wp.inv_sch);
    return vec2f(textureSampleLevel(uv0_tex, samp_lin, uv, 0.0).xy);
}

fn sample_uv1(sx: f32, sy: f32) -> vec2f {
    let uv = vec2<f32>((sx + 0.5) * wp.inv_scw, (sy + 0.5) * wp.inv_sch);
    return vec2f(textureSampleLevel(uv1_tex, samp_lin, uv, 0.0).xy);
}

fn load_y0_i(x: i32, y: i32) -> flt {
    let cx = clamp(x, 0, i32(wp.sw) - 1);
    let cy = clamp(y, 0, i32(wp.sh) - 1);
    return flt(textureLoad(y0_tex, vec2<i32>(cx, cy), 0).r);
}

fn load_y1_i(x: i32, y: i32) -> flt {
    let cx = clamp(x, 0, i32(wp.sw) - 1);
    let cy = clamp(y, 0, i32(wp.sh) - 1);
    return flt(textureLoad(y1_tex, vec2<i32>(cx, cy), 0).r);
}

fn sample_flow_f_l0(px: f32, py: f32) -> vec2f {
    let uv = vec2<f32>(
        (px + 0.5) / (f32(wp.bw1) * 8.0),
        (py + 0.5) / (f32(wp.bh1) * 8.0)
    );
    return vec2f(textureSampleLevel(flow_f1, samp_lin, uv, 0.0).xy) * flt(2.0);
}

fn sample_flow_b_l0(px: f32, py: f32) -> vec2f {
    let uv = vec2<f32>(
        (px + 0.5) / (f32(wp.bw1) * 8.0),
        (py + 0.5) / (f32(wp.bh1) * 8.0)
    );
    return vec2f(textureSampleLevel(flow_b1, samp_lin, uv, 0.0).xy) * flt(2.0);
}

fn is_static_4x4(px: f32, py: f32) -> bool {
    let xi = clamp(i32(round(px)), 0, i32(wp.sw) - 1);
    let yi = clamp(i32(round(py)), 0, i32(wp.sh) - 1);
    let eps = flt(4.0 / 255.0);
    let a00 = load_y0_i(xi, yi);
    if (abs(a00 - load_y1_i(xi, yi)) >= eps) { return false; }
    let a10 = load_y0_i(xi + 1, yi);
    if (abs(a10 - load_y1_i(xi + 1, yi)) >= eps) { return false; }
    let a01 = load_y0_i(xi, yi + 1);
    if (abs(a01 - load_y1_i(xi, yi + 1)) >= eps) { return false; }
    let a11 = load_y0_i(xi + 1, yi + 1);
    if (abs(a11 - load_y1_i(xi + 1, yi + 1)) >= eps) { return false; }

    var min_y = min(min(a00, a10), min(a01, a11));
    var max_y = max(max(a00, a10), max(a01, a11));
    for (var dy: i32 = -1; dy <= 2; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 2; dx = dx + 1) {
            if (dx >= 0 && dx <= 1 && dy >= 0 && dy <= 1) { continue; }
            let va = load_y0_i(xi + dx, yi + dy);
            if (abs(va - load_y1_i(xi + dx, yi + dy)) >= eps) {
                return false;
            }
            min_y = min(min_y, va);
            max_y = max(max_y, va);
        }
    }
    return (max_y - min_y) > eps;
}

struct QuadFlow {
    vm00: vec2f, vm10: vec2f, vm01: vec2f, vm11: vec2f,
    w00: flt, w10: flt, w01: flt, w11: flt,
    occ_wt_b: flt,
    occ_factor: flt,
    flow_spread: flt,
    hud_lock: bool,
    uniform_flow: bool,
};

fn gather_quad_flow(px: f32, py: f32) -> QuadFlow {
    var q: QuadFlow;
    let t = flt(wp.t_val);
    if (wp.is_pass_b != 0u) {
        q.hud_lock = is_static_4x4(px, py);
        q.uniform_flow = true;
        q.occ_wt_b = t;
        q.occ_factor = flt(0.0);
        q.flow_spread = flt(0.0);
        if (!q.hud_lock && wp.mode == 3u && wp.t_val > 0.5) {
            q.vm00 = sample_flow_b_l0(px, py);
        } else {
            q.vm00 = vec2f(flt(0.0), flt(0.0));
        }
        return q;
    }

    if (is_static_4x4(px, py)) {
        q.hud_lock = true;
        q.uniform_flow = true;
        q.occ_wt_b = t;
        q.occ_factor = flt(0.0);
        q.flow_spread = flt(0.0);
        return q;
    }
    q.hud_lock = false;

    let gx = clamp((px + 0.5) * 0.125 - 0.5, 0.0, f32(wp.bw1 - 1u));
    let gy = clamp((py + 0.5) * 0.125 - 0.5, 0.0, f32(wp.bh1 - 1u));
    let bx0 = i32(floor(gx));
    let by0 = i32(floor(gy));
    let bx1 = min(bx0 + 1, i32(wp.bw1) - 1);
    let by1 = min(by0 + 1, i32(wp.bh1) - 1);
    let fx = flt(gx - f32(bx0));
    let fy = flt(gy - f32(by0));
    let one = flt(1.0);

    q.w00 = (one - fx) * (one - fy);
    q.w10 = fx * (one - fy);
    q.w01 = (one - fx) * fy;
    q.w11 = fx * fy;

    q.vm00 = vec2f(textureLoad(flow_m1, vec2<i32>(bx0, by0), 0).xy) * flt(2.0);
    q.vm10 = vec2f(textureLoad(flow_m1, vec2<i32>(bx1, by0), 0).xy) * flt(2.0);
    q.vm01 = vec2f(textureLoad(flow_m1, vec2<i32>(bx0, by1), 0).xy) * flt(2.0);
    q.vm11 = vec2f(textureLoad(flow_m1, vec2<i32>(bx1, by1), 0).xy) * flt(2.0);

    let d_max = max(
        max(abs(q.vm10.x - q.vm00.x) + abs(q.vm10.y - q.vm00.y),
            abs(q.vm01.x - q.vm00.x) + abs(q.vm01.y - q.vm00.y)),
        abs(q.vm11.x - q.vm00.x) + abs(q.vm11.y - q.vm00.y)
    );
    q.uniform_flow = d_max < flt(0.5);
    q.flow_spread = d_max;
    q.occ_wt_b = t;
    q.occ_factor = flt(0.0);
    return q;
}

struct FlowEval {
    v: vec2f,
    wt_b: flt,
    occ_factor: flt,
    fb: flt,
    hud: bool,
};

fn eval_pixel_flow(q: QuadFlow, px: f32, py: f32) -> FlowEval {
    var out: FlowEval;
    let t = flt(wp.t_val);
    let omt = flt(1.0) - t;
    let one = flt(1.0);
    if (wp.is_pass_b != 0u) {
        out.v = q.vm00;
        out.wt_b = t;
        out.occ_factor = flt(0.0);
        out.fb = flt(0.0);
        out.hud = q.hud_lock;
        return out;
    }
    if (q.hud_lock) {
        out.v = vec2f(flt(0.0), flt(0.0));
        out.wt_b = t;
        out.occ_factor = flt(0.0);
        out.fb = flt(0.0);
        out.hud = true;
        return out;
    }

    var v: vec2f;
    if (q.uniform_flow) {
        v = q.vm00;
    } else {
        var best_w = flt(-1.0);
        var best_v = q.vm00;
        var cand_wts = array<flt, 4>(flt(0.0), flt(0.0), flt(0.0), flt(0.0));
        var cands_v = array<vec2f, 4>(q.vm00, q.vm10, q.vm01, q.vm11);
        var cands_w = array<flt, 4>(q.w00, q.w10, q.w01, q.w11);
        let reg = flt(0.012);
        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
            let cv = cands_v[k];
            let p0x = px - f32(t * cv.x);
            let p0y = py - f32(t * cv.y);
            let p1x = px + f32(omt * cv.x);
            let p1y = py + f32(omt * cv.y);
            let d0 = sample_y0(p0x, p0y) - sample_y1(p1x, p1y);
            let d1 = sample_y0(p0x - 1.25, p0y + 1.25) - sample_y1(p1x - 1.25, p1y + 1.25);
            let d2 = sample_y0(p0x + 1.25, p0y - 1.25) - sample_y1(p1x + 1.25, p1y - 1.25);
            let err2 = (d0 * d0 + d1 * d1 + d2 * d2) * flt(1.0 / 3.0);
            let w = cands_w[k] * (reg / (reg + err2));
            cand_wts[k] = w;
            if (w > best_w) {
                best_w = w;
                best_v = cv;
            }
        }
        var vacc = vec2f(flt(0.0), flt(0.0));
        var wsum = flt(0.0);
        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
            let cv = cands_v[k];
            if (abs(cv.x - best_v.x) + abs(cv.y - best_v.y) <= flt(2.5)) {
                vacc = vacc + cv * cand_wts[k];
                wsum = wsum + cand_wts[k];
            }
        }
        v = select(best_v, vacc / wsum, wsum > flt(1e-4));
    }

    if (abs(v.x) + abs(v.y) > flt(0.25)) {
        let xi = clamp(i32(round(px)), 0, i32(wp.sw) - 1);
        let yi = clamp(i32(round(py)), 0, i32(wp.sh) - 1);
        let a0 = load_y0_i(xi, yi);
        let b0 = load_y1_i(xi, yi);
        let ya = sample_y0(px - f32(t * v.x), py - f32(t * v.y));
        if (abs(a0 - b0) <= flt(2.0 / 255.0) && abs(a0 - ya) > flt(12.0 / 255.0)) {
            let axm = load_y0_i(xi - 1, yi);
            let axp = load_y0_i(xi + 1, yi);
            let aym = load_y0_i(xi, yi - 1);
            let ayp = load_y0_i(xi, yi + 1);
            let spatial_grad = max(max(abs(a0 - axm), abs(a0 - axp)), max(abs(a0 - aym), abs(a0 - ayp)));
            if (spatial_grad > flt(6.0 / 255.0)) {
                let nbr = abs(axm - load_y1_i(xi - 1, yi))
                    + abs(axp - load_y1_i(xi + 1, yi))
                    + abs(aym - load_y1_i(xi, yi - 1))
                    + abs(ayp - load_y1_i(xi, yi + 1));
                if (nbr <= flt(10.0 / 255.0)) {
                    out.v = vec2f(flt(0.0), flt(0.0));
                    out.wt_b = t;
                    out.occ_factor = flt(0.0);
                    out.fb = flt(0.0);
                    out.hud = true;
                    return out;
                }
            }
        }
    }

    var wt_b = t;
    var occ_factor = flt(0.0);
    var fb = flt(0.0);
    let ya_c = sample_y0(px, py);
    let yb_c = sample_y1(px, py);
    if (abs(v.x) + abs(v.y) > flt(0.25) || !q.uniform_flow || abs(ya_c - yb_c) > flt(0.04)) {
        let p0x = px - f32(t * v.x);
        let p0y = py - f32(t * v.y);
        let p1x = px + f32(omt * v.x);
        let p1y = py + f32(omt * v.y);

        let f_at_0 = sample_flow_f_l0(p0x, p0y);
        let b_at_f = sample_flow_b_l0(p0x + f32(f_at_0.x), p0y + f32(f_at_0.y));
        let y0_m = sample_y0(p0x, p0y);
        let perr_0 = abs(f32(y0_m) - f32(sample_y1(p0x + f32(f_at_0.x), p0y + f32(f_at_0.y))));
        let perr_th0 = select(0.12, 0.06, length(vec2<f32>(f_at_0)) < 1.5);
        let err_0 = max(length(vec2<f32>(f_at_0 + b_at_f)), length(vec2<f32>(v - f_at_0))) + max(perr_0 - perr_th0, 0.0) * 32.0;

        let b_at_1 = sample_flow_b_l0(p1x, p1y);
        let f_at_b = sample_flow_f_l0(p1x + f32(b_at_1.x), p1y + f32(b_at_1.y));
        let y1_m = sample_y1(p1x, p1y);
        let perr_1 = abs(f32(y1_m) - f32(sample_y0(p1x + f32(b_at_1.x), p1y + f32(b_at_1.y))));
        let perr_th1 = select(0.12, 0.06, length(vec2<f32>(b_at_1)) < 1.5);
        let err_1 = max(length(vec2<f32>(b_at_1 + f_at_b)), length(vec2<f32>(v + b_at_1))) + max(perr_1 - perr_th1, 0.0) * 32.0;

        let v_len = length(vec2<f32>(v));
        let mid_perr = abs(f32(y0_m) - f32(y1_m));
        let occ_thresh = min(2.5 + 0.08 * v_len, 6.0);
        let min_err = min(err_0, err_1);
        let max_err = max(err_0, err_1);
        let fb_lo = max(occ_thresh * 0.80, 2.8);
        let fb_span = max(occ_thresh * 0.45, 1.5);
        let fb_cycle = flt(clamp((min_err - fb_lo) / fb_span, 0.0, 1.0));
        fb = fb_cycle;
        if (v_len > 2.5 && max_err > occ_thresh) {
            let fb_fg = flt(clamp((max_err - occ_thresh) / max(occ_thresh * 0.5, 2.0), 0.0, 1.0));
            fb = max(fb, fb_fg);
        }
        let spread = f32(q.flow_spread);
        if (spread > 4.0) {
            let spread_w = clamp((spread - 4.0) / 8.0, 0.0, 1.0);
            if (mid_perr > 0.045) {
                fb = max(fb, flt(clamp((mid_perr - 0.045) / 0.06, 0.0, 1.0) * spread_w));
            }
            if (spread > 10.0 && min_err > 1.8) {
                fb = max(fb, flt(clamp((min_err - 1.8) / 2.2, 0.0, 1.0) * spread_w));
            }
        }
        if (v_len > 2.0 && mid_perr > 0.08 && (spread > 2.0 || min_err > 1.5)) {
            fb = max(fb, flt(clamp((mid_perr - 0.08) / 0.10, 0.0, 1.0)));
        }
        if (max_err > occ_thresh) {
            occ_factor = flt(clamp((max_err - occ_thresh) * 0.5, 0.0, 1.0));
        }
        occ_factor = max(occ_factor, fb);
        let rel = one - fb;
        if (err_0 > occ_thresh && err_1 <= occ_thresh) {
            let alpha = flt(clamp((err_0 - occ_thresh) * 0.35, 0.0, 1.0)) * rel;
            wt_b = t * (one - alpha);
        } else if (err_1 > occ_thresh && err_0 <= occ_thresh) {
            let alpha = flt(clamp((err_1 - occ_thresh) * 0.35, 0.0, 1.0)) * rel;
            wt_b = t + (one - t) * alpha;
        }
    }

    out.v = v;
    out.wt_b = wt_b;
    out.occ_factor = occ_factor;
    out.fb = fb;
    out.hud = false;
    return out;
}

// Motion-compensated Luma fetch at arbitrary low-res coordinates `(sx, sy)`
fn fetch_mc_y(ev: FlowEval, sx: f32, sy: f32) -> flt {
    if (wp.is_pass_b != 0u) {
        return select(sample_y0(sx, sy), sample_y1(sx, sy), wp.t_val > 0.5);
    }
    if (cut_flag[0] != 0u) {
        return select(sample_y0(sx, sy), sample_y1(sx, sy), wp.t_val > 0.5);
    }
    let t = flt(wp.t_val);
    let omt = flt(1.0) - t;
    if (ev.hud) {
        return sample_y0(sx, sy) * omt + sample_y1(sx, sy) * t;
    }
    let ya = sample_y0(sx - f32(t * ev.v.x), sy - f32(t * ev.v.y));
    let yb = sample_y1(sx + f32(omt * ev.v.x), sy + f32(omt * ev.v.y));
    let mc = ya * (flt(1.0) - ev.wt_b) + yb * ev.wt_b;
    var fb_eff = ev.fb;
    let d_mc = abs(ya - yb);
    let d_lo = select(flt(0.10), flt(0.16), abs(ev.wt_b - t) >= flt(0.20));
    let d_sp = select(flt(0.10), flt(0.14), abs(ev.wt_b - t) >= flt(0.20));
    if (d_mc > d_lo) {
        fb_eff = max(fb_eff, clamp((d_mc - d_lo) / d_sp, flt(0.0), flt(1.0)));
    }
    if (fb_eff <= flt(0.001)) {
        return mc;
    }
    let coloc = sample_y0(sx, sy) * omt + sample_y1(sx, sy) * t;
    return mc * (flt(1.0) - fb_eff) + coloc * fb_eff;
}

fn fetch_mc_y_int(ev: FlowEval, ix: i32, iy: i32) -> flt {
    if (wp.is_pass_b != 0u) {
        return select(load_y0_i(ix, iy), load_y1_i(ix, iy), wp.t_val > 0.5);
    }
    return fetch_mc_y(ev, f32(ix), f32(iy));
}

fn fetch_mc_uv(ev: FlowEval, sx: f32, sy: f32) -> vec2f {
    if (wp.is_pass_b != 0u) {
        return select(sample_uv0(sx, sy), sample_uv1(sx, sy), wp.t_val > 0.5);
    }
    if (cut_flag[0] != 0u) {
        return select(sample_uv0(sx, sy), sample_uv1(sx, sy), wp.t_val > 0.5);
    }
    let t = flt(wp.t_val);
    let omt = flt(1.0) - t;
    if (ev.hud) {
        return sample_uv0(sx, sy) * omt + sample_uv1(sx, sy) * t;
    }
    let ua = sample_uv0(sx - f32(t * ev.v.x) * 0.5, sy - f32(t * ev.v.y) * 0.5);
    let ub = sample_uv1(sx + f32(omt * ev.v.x) * 0.5, sy + f32(omt * ev.v.y) * 0.5);
    let mc = ua * (flt(1.0) - ev.wt_b) + ub * ev.wt_b;
    var fb_eff = ev.fb;
    let d_uv = flt(length(vec2<f32>(ua - ub)));
    let du_lo = select(flt(0.05), flt(0.09), abs(ev.wt_b - t) >= flt(0.20));
    let du_sp = select(flt(0.05), flt(0.08), abs(ev.wt_b - t) >= flt(0.20));
    if (d_uv > du_lo) {
        fb_eff = max(fb_eff, clamp((d_uv - du_lo) / du_sp, flt(0.0), flt(1.0)));
    }
    if (fb_eff <= flt(0.001)) {
        return mc;
    }
    let coloc = sample_uv0(sx, sy) * omt + sample_uv1(sx, sy) * t;
    return mc * (flt(1.0) - fb_eff) + coloc * fb_eff;
}

fn easu_tap(off_x: f32, off_y: f32, dir: vec2f, stretch: flt, lob: flt, clp: flt) -> flt {
    let ox = flt(off_x);
    let oy = flt(off_y);
    let rotx = ox * dir.x + oy * dir.y;
    let roty = -ox * dir.y + oy * dir.x;
    let sx = rotx * stretch;
    let d2 = min(sx * sx + roty * roty, clp);
    let wb = flt(0.4) * d2 - flt(1.0);
    let wa = lob * d2 - flt(1.0);
    return (flt(25.0 / 16.0) * wb * wb - flt(9.0 / 16.0)) * wa * wa;
}

fn eval_12tap_from_samples(
    pp: vec2<f32>,
    b: flt, c: flt, e: flt, f: flt, g: flt, h: flt,
    i: flt, j: flt, k: flt, l: flt, n: flt, o: flt,
    do_sgsr_sharpen: bool,
) -> flt {
    let fx = flt(pp.x);
    let fy = flt(pp.y);
    let one = flt(1.0);
    let gx = ((g - e) * (one - fx) + (h - f) * fx) * (one - fy)
           + ((k - i) * (one - fx) + (l - j) * fx) * fy;
    let gy = ((j - b) * (one - fx) + (k - c) * fx) * (one - fy)
           + ((n - f) * (one - fx) + (o - g) * fx) * fy;

    let d_len2 = gx * gx + gy * gy;
    var dir = vec2f(one, flt(0.0));
    var aniso = flt(0.0);
    if (d_len2 > flt(1e-5)) {
        let inv_l = flt(inverseSqrt(f32(d_len2)));
        dir = vec2f(gx * inv_l, gy * inv_l);
        let grad_max = max(abs(gx), abs(gy));
        let grad_sum = abs(gx) + abs(gy) + flt(1e-4);
        aniso = clamp((grad_max / grad_sum - flt(0.5)) * flt(2.0), flt(0.0), one);
    }
    let stretch = one / max(one + aniso * flt(0.75), one);
    let lob = flt(0.5) - flt(0.29) * aniso;
    let clp = one / lob;

    let ox = pp.x;
    let oy = pp.y;
    var acc = flt(0.0);
    var wsum = flt(0.0);

    let wb = easu_tap(0.0 - ox, -1.0 - oy, dir, stretch, lob, clp); acc += b * wb; wsum += wb;
    let wc = easu_tap(1.0 - ox, -1.0 - oy, dir, stretch, lob, clp); acc += c * wc; wsum += wc;
    let we = easu_tap(-1.0 - ox, 0.0 - oy, dir, stretch, lob, clp); acc += e * we; wsum += we;
    let wf = easu_tap(0.0 - ox,  0.0 - oy, dir, stretch, lob, clp); acc += f * wf; wsum += wf;
    let wg = easu_tap(1.0 - ox,  0.0 - oy, dir, stretch, lob, clp); acc += g * wg; wsum += wg;
    let wh = easu_tap(2.0 - ox,  0.0 - oy, dir, stretch, lob, clp); acc += h * wh; wsum += wh;
    let wi = easu_tap(-1.0 - ox, 1.0 - oy, dir, stretch, lob, clp); acc += i * wi; wsum += wi;
    let wj = easu_tap(0.0 - ox,  1.0 - oy, dir, stretch, lob, clp); acc += j * wj; wsum += wj;
    let wk = easu_tap(1.0 - ox,  1.0 - oy, dir, stretch, lob, clp); acc += k * wk; wsum += wk;
    let wl = easu_tap(2.0 - ox,  1.0 - oy, dir, stretch, lob, clp); acc += l * wl; wsum += wl;
    let wn = easu_tap(0.0 - ox,  2.0 - oy, dir, stretch, lob, clp); acc += n * wn; wsum += wn;
    let wo = easu_tap(1.0 - ox,  2.0 - oy, dir, stretch, lob, clp); acc += o * wo; wsum += wo;

    let min4 = min(min(f, g), min(j, k));
    let max4 = max(max(f, g), max(j, k));
    let base = clamp(acc / max(wsum, flt(1e-4)), min4, max4);

    if (do_sgsr_sharpen && wp.sharpness > 0.0) {
        let ring_avg = (f + g + j + k) * flt(0.25);
        let sh = flt(wp.sharpness * 0.65);
        return clamp(base + sh * (base - ring_avg), min4, max4);
    }
    return base;
}

fn spatial_upscale_12tap(ev: FlowEval, px: f32, py: f32, do_sgsr_sharpen: bool) -> flt {
    let fp = floor(vec2<f32>(px, py));
    let pp = vec2<f32>(px, py) - fp;
    let ix = i32(fp.x);
    let iy = i32(fp.y);

    let b = fetch_mc_y_int(ev, ix, iy - 1);
    let c = fetch_mc_y_int(ev, ix + 1, iy - 1);
    let e = fetch_mc_y_int(ev, ix - 1, iy);
    let f = fetch_mc_y_int(ev, ix, iy);
    let g = fetch_mc_y_int(ev, ix + 1, iy);
    let h = fetch_mc_y_int(ev, ix + 2, iy);
    let i = fetch_mc_y_int(ev, ix - 1, iy + 1);
    let j = fetch_mc_y_int(ev, ix, iy + 1);
    let k = fetch_mc_y_int(ev, ix + 1, iy + 1);
    let l = fetch_mc_y_int(ev, ix + 2, iy + 1);
    let n = fetch_mc_y_int(ev, ix, iy + 2);
    let o = fetch_mc_y_int(ev, ix + 1, iy + 2);
    return eval_12tap_from_samples(pp, b, c, e, f, g, h, i, j, k, l, n, o, do_sgsr_sharpen);
}

var<workgroup> sh_tile: array<flt, 361>;
var<workgroup> sh_flow: array<vec4f, 64>;
var<workgroup> sh_fb: array<flt, 64>;

fn flow_eval_from_packed(fv: vec4f, fb: flt) -> FlowEval {
    var ev: FlowEval;
    ev.v = vec2f(fv.x, fv.y);
    ev.wt_b = fv.z;
    ev.hud = fv.w < flt(0.0);
    ev.occ_factor = select(fv.w, flt(0.0), ev.hud);
    ev.fb = select(fb, flt(0.0), ev.hud);
    return ev;
}

fn tile_fill_y(
    wid: vec3<u32>,
    lid: u32,
    base_ix: i32,
    base_iy: i32,
    tile_w: i32,
    tile_cnt: u32,
) {
    let inv_tw = 1.0 / f32(tile_w) + 1e-4;
    if (wp.is_pass_b != 0u || cut_flag[0] != 0u) {
        let use_y1 = wp.t_val > 0.5;
        for (var k: u32 = lid; k < tile_cnt; k = k + 64u) {
            let ty = i32(f32(k) * inv_tw);
            let tx = i32(k) - ty * tile_w;
            let ix = base_ix + tx;
            let iy = base_iy + ty;
            sh_tile[k] = select(load_y0_i(ix, iy), load_y1_i(ix, iy), use_y1);
        }
    } else {
        let inv_2sx = 0.5 / wp.scale_x;
        let inv_2sy = 0.5 / wp.scale_y;
        let wqx = i32(wid.x * 8u);
        let wqy = i32(wid.y * 8u);
        let t = flt(wp.t_val);
        let omt = flt(1.0) - t;
        for (var k: u32 = lid; k < tile_cnt; k = k + 64u) {
            let ty = i32(f32(k) * inv_tw);
            let tx = i32(k) - ty * tile_w;
            let ix = base_ix + tx;
            let iy = base_iy + ty;
            let qfx = clamp((f32(ix) + 0.5) * inv_2sx - 0.75 - f32(wqx), 0.0, 7.0);
            let qfy = clamp((f32(iy) + 0.5) * inv_2sy - 0.75 - f32(wqy), 0.0, 7.0);
            let x0 = i32(floor(qfx));
            let y0 = i32(floor(qfy));
            let x1 = min(x0 + 1, 7);
            let y1 = min(y0 + 1, 7);
            let fx = flt(qfx - f32(x0));
            let fy = flt(qfy - f32(y0));
            let nn_x = clamp(i32(round(qfx)), 0, 7);
            let nn_y = clamp(i32(round(qfy)), 0, 7);
            let f_nn = sh_flow[nn_y * 8 + nn_x];
            if (f_nn.w < flt(0.0)) {
                sh_tile[k] = load_y0_i(ix, iy) * omt + load_y1_i(ix, iy) * t;
            } else {
                let one = flt(1.0);
                let f00 = sh_flow[y0 * 8 + x0];
                let f10 = sh_flow[y0 * 8 + x1];
                let f01 = sh_flow[y1 * 8 + x0];
                let f11 = sh_flow[y1 * 8 + x1];
                let b00 = sh_fb[y0 * 8 + x0];
                let b10 = sh_fb[y0 * 8 + x1];
                let b01 = sh_fb[y1 * 8 + x0];
                let b11 = sh_fb[y1 * 8 + x1];
                let any_hud = (f00.w < flt(0.0)) || (f10.w < flt(0.0)) ||
                              (f01.w < flt(0.0)) || (f11.w < flt(0.0));
                let v_spread = max(
                    max(abs(f10.x - f00.x) + abs(f10.y - f00.y),
                        abs(f01.x - f00.x) + abs(f01.y - f00.y)),
                    abs(f11.x - f00.x) + abs(f11.y - f00.y)
                );
                var ya: flt;
                var yb: flt;
                var wt_b: flt;
                var fb_eff: flt;
                var d_lo = flt(0.045);
                var d_sp = flt(0.065);
                if (!any_hud && v_spread <= flt(2.5)) {
                    let w00 = (one - fx) * (one - fy);
                    let w10 = fx * (one - fy);
                    let w01 = (one - fx) * fy;
                    let w11 = fx * fy;
                    let fv = f00.xyz * w00 + f10.xyz * w10 + f01.xyz * w01 + f11.xyz * w11;
                    wt_b = fv.z;
                    fb_eff = b00 * w00 + b10 * w10 + b01 * w01 + b11 * w11;
                    ya = sample_y0(f32(ix) - f32(t * fv.x), f32(iy) - f32(t * fv.y));
                    yb = sample_y1(f32(ix) + f32(omt * fv.x), f32(iy) + f32(omt * fv.y));
                    d_lo = select(flt(0.10), flt(0.16), abs(wt_b - t) >= flt(0.20));
                    d_sp = select(flt(0.10), flt(0.14), abs(wt_b - t) >= flt(0.20));
                } else {
                    // Register-light boundary selector (avoids VGPR spills in warp_a/warp_b):
                    // compare nearest flow against the single most reliable (lowest sh_fb) valid neighbor.
                    let b_nn = sh_fb[nn_y * 8 + nn_x];
                    var alt = f_nn;
                    var b_alt = b_nn;
                    var found_alt = false;
                    if (f00.w >= flt(0.0) && (!found_alt || b00 < b_alt)) { alt = f00; b_alt = b00; found_alt = true; }
                    if (f10.w >= flt(0.0) && (!found_alt || b10 < b_alt)) { alt = f10; b_alt = b10; found_alt = true; }
                    if (f01.w >= flt(0.0) && (!found_alt || b01 < b_alt)) { alt = f01; b_alt = b01; found_alt = true; }
                    if (f11.w >= flt(0.0) && (!found_alt || b11 < b_alt)) { alt = f11; b_alt = b11; found_alt = true; }

                    let px_f = f32(ix);
                    let py_f = f32(iy);
                    ya = sample_y0(px_f - f32(t * f_nn.x), py_f - f32(t * f_nn.y));
                    yb = sample_y1(px_f + f32(omt * f_nn.x), py_f + f32(omt * f_nn.y));
                    wt_b = f_nn.z;
                    fb_eff = b_nn;
                    let best_score = abs(ya - yb) + b_nn * flt(0.15);

                    let d_alt = abs(alt.x - f_nn.x) + abs(alt.y - f_nn.y);
                    if (found_alt && d_alt > flt(0.25)) {
                        let a2 = sample_y0(px_f - f32(t * alt.x), py_f - f32(t * alt.y));
                        let b2 = sample_y1(px_f + f32(omt * alt.x), py_f + f32(omt * alt.y));
                        let score2 = abs(a2 - b2) + b_alt * flt(0.15) + flt(0.03);
                        if (score2 < best_score) {
                            ya = a2;
                            yb = b2;
                            wt_b = alt.z;
                            fb_eff = b_alt;
                        }
                    }
                }
                let mc = ya * (one - wt_b) + yb * wt_b;
                let d_mc = abs(ya - yb);
                if (d_mc > d_lo) {
                    fb_eff = max(fb_eff, clamp((d_mc - d_lo) / d_sp, flt(0.0), flt(1.0)));
                }
                if (fb_eff <= flt(0.001)) {
                    sh_tile[k] = mc;
                } else {
                    let coloc = load_y0_i(ix, iy) * omt + load_y1_i(ix, iy) * t;
                    sh_tile[k] = mc * (flt(1.0) - fb_eff) + coloc * fb_eff;
                }
            }
        }
    }
}

fn tile_at(lx: i32, ly: i32, tile_w: i32) -> flt {
    return sh_tile[ly * tile_w + lx];
}

fn tile_12tap(
    px: f32,
    py: f32,
    base_ix: i32,
    base_iy: i32,
    tile_w: i32,
    do_sgsr_sharpen: bool,
) -> flt {
    let fp = floor(vec2<f32>(px, py));
    let pp = vec2<f32>(px, py) - fp;
    let lx = i32(fp.x) - base_ix;
    let ly = i32(fp.y) - base_iy;

    let b = tile_at(lx,     ly - 1, tile_w);
    let c = tile_at(lx + 1, ly - 1, tile_w);
    let e = tile_at(lx - 1, ly,     tile_w);
    let f = tile_at(lx,     ly,     tile_w);
    let g = tile_at(lx + 1, ly,     tile_w);
    let h = tile_at(lx + 2, ly,     tile_w);
    let i = tile_at(lx - 1, ly + 1, tile_w);
    let j = tile_at(lx,     ly + 1, tile_w);
    let k = tile_at(lx + 1, ly + 1, tile_w);
    let l = tile_at(lx + 2, ly + 1, tile_w);
    let n = tile_at(lx,     ly + 2, tile_w);
    let o = tile_at(lx + 1, ly + 2, tile_w);
    return eval_12tap_from_samples(pp, b, c, e, f, g, h, i, j, k, l, n, o, do_sgsr_sharpen);
}

// Shared-weight 5-tap Catmull-Rom bicubic reprojection across all 4 pixels of a 2x2 quad
fn sample_catmull_rom_quad_y(hist_uv_00: vec2<f32>) -> vec4f {
    let dims = vec2<f32>(f32(wp.ow), f32(wp.oh));
    let pos = hist_uv_00 * dims;
    let tc = floor(pos - 0.5) + 0.5;
    let f = pos - tc;
    let f2 = f * f;
    let f3 = f2 * f;

    let w0 = f2 - 0.5 * (f3 + f);
    let w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    let w3 = 0.5 * (f3 - f2);
    let w2 = 1.0 - w0 - w1 - w3;

    let w12 = w1 + w2;
    let tc12 = tc + w2 / max(w12, vec2<f32>(1e-4));
    let tc0 = tc - 1.0;
    let tc3 = tc + 2.0;

    let wt0 = w12.x * w0.y;
    let wt1 = w0.x * w12.y;
    let wt2 = w12.x * w12.y;
    let wt3 = w3.x * w12.y;
    let wt4 = w12.x * w3.y;
    let inv_wsum = 1.0 / max(wt0 + wt1 + wt2 + wt3 + wt4, 1e-4);

    let inv = vec2<f32>(wp.inv_ow, wp.inv_oh);
    let dx = vec2<f32>(wp.inv_ow, 0.0);
    let dy = vec2<f32>(0.0, wp.inv_oh);

    let uv0 = vec2<f32>(tc12.x, tc0.y) * inv;
    let uv1 = vec2<f32>(tc0.x, tc12.y) * inv;
    let uv2 = vec2<f32>(tc12.x, tc12.y) * inv;
    let uv3 = vec2<f32>(tc3.x, tc12.y) * inv;
    let uv4 = vec2<f32>(tc12.x, tc3.y) * inv;

    let a00 = textureSampleLevel(hist_y_prev, samp_lin, uv0, 0.0).r * wt0
            + textureSampleLevel(hist_y_prev, samp_lin, uv1, 0.0).r * wt1
            + textureSampleLevel(hist_y_prev, samp_lin, uv2, 0.0).r * wt2
            + textureSampleLevel(hist_y_prev, samp_lin, uv3, 0.0).r * wt3
            + textureSampleLevel(hist_y_prev, samp_lin, uv4, 0.0).r * wt4;

    let a10 = textureSampleLevel(hist_y_prev, samp_lin, uv0 + dx, 0.0).r * wt0
            + textureSampleLevel(hist_y_prev, samp_lin, uv1 + dx, 0.0).r * wt1
            + textureSampleLevel(hist_y_prev, samp_lin, uv2 + dx, 0.0).r * wt2
            + textureSampleLevel(hist_y_prev, samp_lin, uv3 + dx, 0.0).r * wt3
            + textureSampleLevel(hist_y_prev, samp_lin, uv4 + dx, 0.0).r * wt4;

    let a01 = textureSampleLevel(hist_y_prev, samp_lin, uv0 + dy, 0.0).r * wt0
            + textureSampleLevel(hist_y_prev, samp_lin, uv1 + dy, 0.0).r * wt1
            + textureSampleLevel(hist_y_prev, samp_lin, uv2 + dy, 0.0).r * wt2
            + textureSampleLevel(hist_y_prev, samp_lin, uv3 + dy, 0.0).r * wt3
            + textureSampleLevel(hist_y_prev, samp_lin, uv4 + dy, 0.0).r * wt4;

    let dxy = dx + dy;
    let a11 = textureSampleLevel(hist_y_prev, samp_lin, uv0 + dxy, 0.0).r * wt0
            + textureSampleLevel(hist_y_prev, samp_lin, uv1 + dxy, 0.0).r * wt1
            + textureSampleLevel(hist_y_prev, samp_lin, uv2 + dxy, 0.0).r * wt2
            + textureSampleLevel(hist_y_prev, samp_lin, uv3 + dxy, 0.0).r * wt3
            + textureSampleLevel(hist_y_prev, samp_lin, uv4 + dxy, 0.0).r * wt4;

    return vec4f(clamp(vec4<f32>(a00, a10, a01, a11) * inv_wsum, vec4<f32>(0.0), vec4<f32>(1.0)));
}
fn sample_catmull_rom_y(uv: vec2<f32>) -> flt {
    let dims = vec2<f32>(f32(wp.ow), f32(wp.oh));
    let pos = uv * dims;
    let tc = floor(pos - 0.5) + 0.5;
    let f = pos - tc;
    let f2 = f * f;
    let f3 = f2 * f;

    let w0 = f2 - 0.5 * (f3 + f);
    let w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    let w3 = 0.5 * (f3 - f2);
    let w2 = 1.0 - w0 - w1 - w3;

    let w12 = w1 + w2;
    let tc12 = tc + w2 / max(w12, vec2<f32>(1e-4));
    let tc0 = tc - 1.0;
    let tc3 = tc + 2.0;

    let inv = vec2<f32>(wp.inv_ow, wp.inv_oh);
    let uv0 = vec2<f32>(tc12.x, tc0.y) * inv;
    let uv1 = vec2<f32>(tc0.x, tc12.y) * inv;
    let uv2 = vec2<f32>(tc12.x, tc12.y) * inv;
    let uv3 = vec2<f32>(tc3.x, tc12.y) * inv;
    let uv4 = vec2<f32>(tc12.x, tc3.y) * inv;

    let wt0 = w12.x * w0.y;
    let wt1 = w0.x * w12.y;
    let wt2 = w12.x * w12.y;
    let wt3 = w3.x * w12.y;
    let wt4 = w12.x * w3.y;
    let wsum = wt0 + wt1 + wt2 + wt3 + wt4;

    let acc = textureSampleLevel(hist_y_prev, samp_lin, uv0, 0.0).r * wt0
            + textureSampleLevel(hist_y_prev, samp_lin, uv1, 0.0).r * wt1
            + textureSampleLevel(hist_y_prev, samp_lin, uv2, 0.0).r * wt2
            + textureSampleLevel(hist_y_prev, samp_lin, uv3, 0.0).r * wt3
            + textureSampleLevel(hist_y_prev, samp_lin, uv4, 0.0).r * wt4;
    return flt(clamp(acc / max(wsum, 1e-4), 0.0, 1.0));
}

fn yuv_to_ycocg(y: flt, u: flt, v: flt) -> vec3f {
    let cb = u - flt(0.5);
    let cr = v - flt(0.5);
    let r = y + flt(1.402) * cr;
    let g = y - flt(0.344136) * cb - flt(0.714136) * cr;
    let b = y + flt(1.772) * cb;
    let co = r - b;
    let tmp = b + co * flt(0.5);
    let cg = g - tmp;
    let yy = tmp + cg * flt(0.5);
    return vec3f(yy, co, cg);
}

fn ycocg_to_yuv(yc: vec3f) -> vec3f {
    let tmp = yc.x - yc.z * flt(0.5);
    let g = yc.z + tmp;
    let b = tmp - yc.y * flt(0.5);
    let r = b + yc.y;
    let y = flt(0.299) * r + flt(0.587) * g + flt(0.114) * b;
    let u = -flt(0.168736) * r - flt(0.331264) * g + flt(0.5) * b + flt(0.5);
    let v = flt(0.5) * r - flt(0.418688) * g - flt(0.081312) * b + flt(0.5);
    return clamp(vec3f(y, u, v), vec3f(flt(0.0)), vec3f(flt(1.0)));
}

struct YCoCgBox {
    bmin: vec3f,
    bmax: vec3f,
};

fn clamp_tsr_uv_nbr(ev: FlowEval, huv: vec2f, uv_c: vec2f, sx: f32, sy: f32) -> vec2f {
    let un = fetch_mc_uv(ev, sx, sy - 1.0);
    let us = fetch_mc_uv(ev, sx, sy + 1.0);
    let uw = fetch_mc_uv(ev, sx - 1.0, sy);
    let ue = fetch_mc_uv(ev, sx + 1.0, sy);
    let uv_min = min(uv_c, min(min(un, us), min(uw, ue)));
    let uv_max = max(uv_c, max(max(un, us), max(uw, ue)));
    return clamp(huv, uv_min, uv_max);
}

fn ycocg_to_y_unclamped(yc_x: flt, co: flt, cg: flt) -> flt {
    return yc_x + flt(0.0925) * co + flt(0.087) * cg;
}

fn compute_ycocg_box(ev: FlowEval, px: f32, py: f32, sx: f32, sy: f32) -> YCoCgBox {
    let ix = i32(round(px));
    let iy = i32(round(py));
    let uv_c = fetch_mc_uv(ev, sx, sy);
    var m1 = vec3f(flt(0.0));
    var m2 = vec3f(flt(0.0));
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
            let yn = fetch_mc_y_int(ev, ix + dx, iy + dy);
            let yc = yuv_to_ycocg(yn, uv_c.x, uv_c.y);
            m1 = m1 + yc;
            m2 = m2 + yc * yc;
        }
    }
    let inv9 = flt(1.0 / 9.0);
    m1 = m1 * inv9;
    m2 = m2 * inv9;
    let variance = max(vec3<f32>(m2 - m1 * m1), vec3<f32>(0.0));
    let sd = vec3f(sqrt(variance));
    let gamma = flt(1.25);
    var box_out: YCoCgBox;
    box_out.bmin = m1 - gamma * sd;
    box_out.bmax = m1 + gamma * sd;
    return box_out;
}

fn compute_ycocg_box_tile(
    px: f32,
    py: f32,
    uv_c: vec2f,
    base_ix: i32,
    base_iy: i32,
    tile_w: i32,
) -> YCoCgBox {
    let lx = i32(round(px)) - base_ix;
    let ly = i32(round(py)) - base_iy;
    var m1_y = flt(0.0);
    var m2_y = flt(0.0);
    for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
        let row = (ly + dy) * tile_w + lx;
        let y0 = sh_tile[row - 1];
        let y1 = sh_tile[row];
        let y2 = sh_tile[row + 1];
        m1_y = m1_y + y0 + y1 + y2;
        m2_y = m2_y + y0 * y0 + y1 * y1 + y2 * y2;
    }
    let inv9 = flt(1.0 / 9.0);
    m1_y = m1_y * inv9;
    m2_y = m2_y * inv9;
    let sd_y = flt(sqrt(max(f32(m2_y - m1_y * m1_y), 0.0)));
    let center_yc = yuv_to_ycocg(m1_y, uv_c.x, uv_c.y);
    let span = flt(1.25) * sd_y;
    var box_out: YCoCgBox;
    box_out.bmin = vec3f(center_yc.x - span, center_yc.y, center_yc.z);
    box_out.bmax = vec3f(center_yc.x + span, center_yc.y, center_yc.z);
    return box_out;
}

fn synth_luma_pixel(ev: FlowEval, px: f32, py: f32) -> flt {
    if (wp.mode == 0u) {
        return fetch_mc_y(ev, px, py);
    }
    if (wp.mode == 1u || wp.mode == 3u) {
        return spatial_upscale_12tap(ev, px, py, true);
    }
    return spatial_upscale_12tap(ev, px, py, false);
}

fn apply_tsr_y_with_huv(ev: FlowEval, box_y: YCoCgBox, c_curr: flt, huv_raw: vec2f, ox: u32, oy: u32) -> flt {
    if (wp.hist_valid == 0u || cut_flag[0] != 0u || ev.hud) {
        return c_curr;
    }
    let p_uv = vec2<f32>((f32(ox) + 0.5) * wp.inv_ow, (f32(oy) + 0.5) * wp.inv_oh);
    var mv_px: vec2<f32>;
    if (wp.is_pass_b != 0u) {
        mv_px = vec2<f32>(ev.v) * wp.dt_hist;
    } else {
        mv_px = -vec2<f32>(ev.v) * wp.dt_hist;
    }
    let hist_uv = p_uv + mv_px * vec2<f32>(wp.inv_sw, wp.inv_sh);
    if (hist_uv.x < 0.0 || hist_uv.y < 0.0 || hist_uv.x > 1.0 || hist_uv.y > 1.0) {
        return c_curr;
    }

    let w_hist = flt(0.85) * (flt(1.0) - ev.occ_factor);
    if (w_hist <= flt(0.01)) {
        return c_curr;
    }

    let hy_raw = sample_catmull_rom_y(hist_uv);
    let hc_yc = yuv_to_ycocg(hy_raw, huv_raw.x, huv_raw.y);
    let clamped_yc = clamp(hc_yc, box_y.bmin, box_y.bmax);
    let clamped_yuv = ycocg_to_yuv(clamped_yc);
    return c_curr * (flt(1.0) - w_hist) + clamped_yuv.x * w_hist;
}

fn apply_tsr_y(ev: FlowEval, box_y: YCoCgBox, c_curr: flt, uv_curr: vec2f, ox: u32, oy: u32) -> flt {
    if (wp.hist_valid == 0u || cut_flag[0] != 0u || ev.hud) {
        return c_curr;
    }
    let p_uv = vec2<f32>((f32(ox) + 0.5) * wp.inv_ow, (f32(oy) + 0.5) * wp.inv_oh);
    var mv_px: vec2<f32>;
    if (wp.is_pass_b != 0u) {
        mv_px = vec2<f32>(ev.v) * wp.dt_hist;
    } else {
        mv_px = -vec2<f32>(ev.v) * wp.dt_hist;
    }
    let hist_uv = p_uv + mv_px * vec2<f32>(wp.inv_sw, wp.inv_sh);
    if (hist_uv.x < 0.0 || hist_uv.y < 0.0 || hist_uv.x > 1.0 || hist_uv.y > 1.0) {
        return c_curr;
    }
    let huv_raw = vec2f(textureSampleLevel(hist_uv_prev, samp_lin, hist_uv, 0.0).xy);
    let _unused = uv_curr;
    return apply_tsr_y_with_huv(ev, box_y, c_curr, huv_raw, ox, oy);
}

fn apply_tsr_uv(ev: FlowEval, c_uv: vec2f, qx: u32, qy: u32) -> vec2f {
    if (wp.hist_valid == 0u || cut_flag[0] != 0u || ev.hud) {
        return c_uv;
    }
    let p_uv = vec2<f32>((f32(qx * 2u) + 1.0) * wp.inv_ow, (f32(qy * 2u) + 1.0) * wp.inv_oh);
    var mv_px: vec2<f32>;
    if (wp.is_pass_b != 0u) {
        mv_px = vec2<f32>(ev.v) * wp.dt_hist;
    } else {
        mv_px = -vec2<f32>(ev.v) * wp.dt_hist;
    }
    let hist_uv = p_uv + mv_px * vec2<f32>(wp.inv_sw, wp.inv_sh);
    if (hist_uv.x < 0.0 || hist_uv.y < 0.0 || hist_uv.x > 1.0 || hist_uv.y > 1.0) {
        return c_uv;
    }
    let w_hist = flt(0.75) * (flt(1.0) - ev.occ_factor);
    let huv = vec2f(textureSampleLevel(hist_uv_prev, samp_lin, hist_uv, 0.0).xy);
    return c_uv * (flt(1.0) - w_hist) + huv * w_hist;
}

fn f_to_u8(v: flt) -> u32 {
    return u32(round(clamp(f32(v), 0.0, 1.0) * 255.0));
}

var<workgroup> sh_y0: array<u32, 64>;
var<workgroup> sh_y1: array<u32, 64>;
var<workgroup> sh_uv: array<u32, 64>;

fn pack_and_store_nv12(
    lid: u32,
    in_bounds: bool,
    qx: u32,
    qy: u32,
    p_y0: u32,
    p_y1: u32,
    p_uv: u32,
    write_y: bool,
) {
    sh_y0[lid] = p_y0;
    sh_y1[lid] = p_y1;
    sh_uv[lid] = p_uv;
    workgroupBarrier();

    if (in_bounds && ((qx & 1u) == 0u)) {
        let oy0 = qy * 2u;
        let y_u32_stride = wp.ow >> 2u;
        let x_u32 = qx >> 1u;
        let uv_base_u32 = wp.uv_byte_off >> 2u;

        if (write_y) {
            out_nv12[oy0 * y_u32_stride + x_u32] = p_y0 | (sh_y0[lid + 1u] << 16u);
            out_nv12[(oy0 + 1u) * y_u32_stride + x_u32] = p_y1 | (sh_y1[lid + 1u] << 16u);
        }
        out_nv12[uv_base_u32 + qy * y_u32_stride + x_u32] = p_uv | (sh_uv[lid + 1u] << 16u);
    }
}

@compute @workgroup_size(8, 8, 1)
fn warp_aligned_none(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let qx = gid.x;
    let qy = gid.y;
    let in_bounds = (qx < (wp.ow >> 1u)) && (qy < (wp.oh >> 1u));

    var p_y0: u32 = 0u;
    var p_y1: u32 = 0u;
    var p_uv: u32 = 0u;

    if (in_bounds) {
        let ox0 = qx * 2u;
        let oy0 = qy * 2u;
        let px0 = (f32(ox0) + 0.5) * wp.scale_x - 0.5;
        let px1 = (f32(ox0 + 1u) + 0.5) * wp.scale_x - 0.5;
        let py0 = (f32(oy0) + 0.5) * wp.scale_y - 0.5;
        let py1 = (f32(oy0 + 1u) + 0.5) * wp.scale_y - 0.5;
        let px_mid = 0.5 * (px0 + px1);
        let py_mid = 0.5 * (py0 + py1);

        let qf = gather_quad_flow(px_mid, py_mid);
        let ev00 = eval_pixel_flow(qf, px0, py0);
        let ev10 = eval_pixel_flow(qf, px1, py0);
        let ev01 = eval_pixel_flow(qf, px0, py1);
        let ev11 = eval_pixel_flow(qf, px1, py1);

        let sx = (f32(qx) + 0.5) * wp.scale_x - 0.5;
        let sy = (f32(qy) + 0.5) * wp.scale_y - 0.5;
        let uv_f = fetch_mc_uv(ev00, sx, sy);

        p_y0 = f_to_u8(fetch_mc_y(ev00, px0, py0)) | (f_to_u8(fetch_mc_y(ev10, px1, py0)) << 8u);
        p_y1 = f_to_u8(fetch_mc_y(ev01, px0, py1)) | (f_to_u8(fetch_mc_y(ev11, px1, py1)) << 8u);
        p_uv = f_to_u8(uv_f.x) | (f_to_u8(uv_f.y) << 8u);
    }

    pack_and_store_nv12(lid, in_bounds, qx, qy, p_y0, p_y1, p_uv, true);
}

@compute @workgroup_size(8, 8, 1)
fn warp_aligned_sgsr(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let qx = gid.x;
    let qy = gid.y;
    let ox0 = qx * 2u;
    let oy0 = qy * 2u;
    let px0 = (f32(ox0) + 0.5) * wp.scale_x - 0.5;
    let px1 = (f32(ox0 + 1u) + 0.5) * wp.scale_x - 0.5;
    let py0 = (f32(oy0) + 0.5) * wp.scale_y - 0.5;
    let py1 = (f32(oy0 + 1u) + 0.5) * wp.scale_y - 0.5;
    let px_mid = 0.5 * (px0 + px1);
    let py_mid = 0.5 * (py0 + py1);

    if (wp.is_pass_b == 0u && cut_flag[0] == 0u) {
        let qf = gather_quad_flow(px_mid, py_mid);
        let ev = eval_pixel_flow(qf, px_mid, py_mid);
        sh_flow[lid] = vec4f(ev.v.x, ev.v.y, ev.wt_b, select(ev.occ_factor, flt(-1.0), ev.hud));
        sh_fb[lid] = ev.fb;
    }
    workgroupBarrier();

    let ox_min = wid.x * 16u;
    let oy_min = wid.y * 16u;
    let fx_min = i32(floor((f32(ox_min) + 0.5) * wp.scale_x - 0.5));
    let fx_max = i32(floor((f32(ox_min + 15u) + 0.5) * wp.scale_x - 0.5));
    let fy_min = i32(floor((f32(oy_min) + 0.5) * wp.scale_y - 0.5));
    let fy_max = i32(floor((f32(oy_min + 15u) + 0.5) * wp.scale_y - 0.5));
    let base_ix = fx_min - 1;
    let base_iy = fy_min - 1;
    let tile_w = fx_max - fx_min + 4;
    let tile_h = fy_max - fy_min + 4;
    let tile_cnt = u32(min(tile_w * tile_h, 361));

    tile_fill_y(wid, lid, base_ix, base_iy, tile_w, tile_cnt);
    workgroupBarrier();

    let in_bounds = (qx < (wp.ow >> 1u)) && (qy < (wp.oh >> 1u));

    var p_y0: u32 = 0u;
    var p_y1: u32 = 0u;
    var p_uv: u32 = 0u;

    if (in_bounds) {
        let y00_f = tile_12tap(px0, py0, base_ix, base_iy, tile_w, true);
        let y10_f = tile_12tap(px1, py0, base_ix, base_iy, tile_w, true);
        let y01_f = tile_12tap(px0, py1, base_ix, base_iy, tile_w, true);
        let y11_f = tile_12tap(px1, py1, base_ix, base_iy, tile_w, true);

        let sx = (f32(qx) + 0.5) * wp.scale_x - 0.5;
        let sy = (f32(qy) + 0.5) * wp.scale_y - 0.5;
        var uv_f: vec2f;
        if (wp.is_pass_b != 0u || cut_flag[0] != 0u) {
            uv_f = select(sample_uv0(sx, sy), sample_uv1(sx, sy), wp.t_val > 0.5);
        } else {
            let ev = flow_eval_from_packed(sh_flow[lid], sh_fb[lid]);
            uv_f = fetch_mc_uv(ev, sx, sy);
        }

        p_y0 = f_to_u8(y00_f) | (f_to_u8(y10_f) << 8u);
        p_y1 = f_to_u8(y01_f) | (f_to_u8(y11_f) << 8u);
        p_uv = f_to_u8(uv_f.x) | (f_to_u8(uv_f.y) << 8u);
    }

    pack_and_store_nv12(lid, in_bounds, qx, qy, p_y0, p_y1, p_uv, true);
}

@compute @workgroup_size(8, 8, 1)
fn warp_aligned_fsr1(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let qx = gid.x;
    let qy = gid.y;
    let ox0 = qx * 2u;
    let oy0 = qy * 2u;
    let px0 = (f32(ox0) + 0.5) * wp.scale_x - 0.5;
    let px1 = (f32(ox0 + 1u) + 0.5) * wp.scale_x - 0.5;
    let py0 = (f32(oy0) + 0.5) * wp.scale_y - 0.5;
    let py1 = (f32(oy0 + 1u) + 0.5) * wp.scale_y - 0.5;
    let px_mid = 0.5 * (px0 + px1);
    let py_mid = 0.5 * (py0 + py1);

    if (wp.is_pass_b == 0u && cut_flag[0] == 0u) {
        let qf = gather_quad_flow(px_mid, py_mid);
        let ev = eval_pixel_flow(qf, px_mid, py_mid);
        sh_flow[lid] = vec4f(ev.v.x, ev.v.y, ev.wt_b, select(ev.occ_factor, flt(-1.0), ev.hud));
        sh_fb[lid] = ev.fb;
    }
    workgroupBarrier();

    let ox_min = wid.x * 16u;
    let oy_min = wid.y * 16u;
    let fx_min = i32(floor((f32(ox_min) + 0.5) * wp.scale_x - 0.5));
    let fx_max = i32(floor((f32(ox_min + 15u) + 0.5) * wp.scale_x - 0.5));
    let fy_min = i32(floor((f32(oy_min) + 0.5) * wp.scale_y - 0.5));
    let fy_max = i32(floor((f32(oy_min + 15u) + 0.5) * wp.scale_y - 0.5));
    let base_ix = fx_min - 1;
    let base_iy = fy_min - 1;
    let tile_w = fx_max - fx_min + 4;
    let tile_h = fy_max - fy_min + 4;
    let tile_cnt = u32(min(tile_w * tile_h, 361));

    tile_fill_y(wid, lid, base_ix, base_iy, tile_w, tile_cnt);
    workgroupBarrier();

    let in_bounds = (qx < (wp.ow >> 1u)) && (qy < (wp.oh >> 1u));

    var p_y0: u32 = 0u;
    var p_y1: u32 = 0u;
    var p_uv: u32 = 0u;

    if (in_bounds) {
        let y00_f = tile_12tap(px0, py0, base_ix, base_iy, tile_w, false);
        let y10_f = tile_12tap(px1, py0, base_ix, base_iy, tile_w, false);
        let y01_f = tile_12tap(px0, py1, base_ix, base_iy, tile_w, false);
        let y11_f = tile_12tap(px1, py1, base_ix, base_iy, tile_w, false);

        let sx = (f32(qx) + 0.5) * wp.scale_x - 0.5;
        let sy = (f32(qy) + 0.5) * wp.scale_y - 0.5;
        var uv_f: vec2f;
        if (wp.is_pass_b != 0u || cut_flag[0] != 0u) {
            uv_f = select(sample_uv0(sx, sy), sample_uv1(sx, sy), wp.t_val > 0.5);
        } else {
            let ev = flow_eval_from_packed(sh_flow[lid], sh_fb[lid]);
            uv_f = fetch_mc_uv(ev, sx, sy);
        }

        if (wp.write_hi_y != 0u) {
            textureStore(hi_y_out, vec2<i32>(i32(ox0), i32(oy0)), vec4<f32>(f32(y00_f), 0.0, 0.0, 1.0));
            textureStore(hi_y_out, vec2<i32>(i32(ox0 + 1u), i32(oy0)), vec4<f32>(f32(y10_f), 0.0, 0.0, 1.0));
            textureStore(hi_y_out, vec2<i32>(i32(ox0), i32(oy0 + 1u)), vec4<f32>(f32(y01_f), 0.0, 0.0, 1.0));
            textureStore(hi_y_out, vec2<i32>(i32(ox0 + 1u), i32(oy0 + 1u)), vec4<f32>(f32(y11_f), 0.0, 0.0, 1.0));
        } else {
            p_y0 = f_to_u8(y00_f) | (f_to_u8(y10_f) << 8u);
            p_y1 = f_to_u8(y01_f) | (f_to_u8(y11_f) << 8u);
        }
        p_uv = f_to_u8(uv_f.x) | (f_to_u8(uv_f.y) << 8u);
    }

    pack_and_store_nv12(lid, in_bounds, qx, qy, p_y0, p_y1, p_uv, wp.write_hi_y == 0u);
}

@compute @workgroup_size(8, 8, 1)
fn warp_aligned_tsr(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let qx = gid.x;
    let qy = gid.y;
    let ox0 = qx * 2u;
    let oy0 = qy * 2u;
    let px0 = (f32(ox0) + 0.5) * wp.scale_x - 0.5;
    let px1 = (f32(ox0 + 1u) + 0.5) * wp.scale_x - 0.5;
    let py0 = (f32(oy0) + 0.5) * wp.scale_y - 0.5;
    let py1 = (f32(oy0 + 1u) + 0.5) * wp.scale_y - 0.5;
    let px_mid = 0.5 * (px0 + px1);
    let py_mid = 0.5 * (py0 + py1);

    if (wp.is_pass_b == 0u && cut_flag[0] == 0u) {
        let qf = gather_quad_flow(px_mid, py_mid);
        let ev_load = eval_pixel_flow(qf, px_mid, py_mid);
        sh_flow[lid] = vec4f(ev_load.v.x, ev_load.v.y, ev_load.wt_b, select(ev_load.occ_factor, flt(-1.0), ev_load.hud));
        sh_fb[lid] = ev_load.fb;
    }
    workgroupBarrier();

    let ox_min = wid.x * 16u;
    let oy_min = wid.y * 16u;
    let fx_min = i32(floor((f32(ox_min) + 0.5) * wp.scale_x - 0.5));
    let fx_max = i32(floor((f32(ox_min + 15u) + 0.5) * wp.scale_x - 0.5));
    let fy_min = i32(floor((f32(oy_min) + 0.5) * wp.scale_y - 0.5));
    let fy_max = i32(floor((f32(oy_min + 15u) + 0.5) * wp.scale_y - 0.5));
    let base_ix = fx_min - 1;
    let base_iy = fy_min - 1;
    let tile_w = fx_max - fx_min + 4;
    let tile_h = fy_max - fy_min + 4;
    let tile_cnt = u32(min(tile_w * tile_h, 361));

    tile_fill_y(wid, lid, base_ix, base_iy, tile_w, tile_cnt);
    workgroupBarrier();

    let in_bounds = (qx < (wp.ow >> 1u)) && (qy < (wp.oh >> 1u));

    var p_y0: u32 = 0u;
    var p_y1: u32 = 0u;
    var p_uv: u32 = 0u;

    if (in_bounds) {
        var ev: FlowEval;
        if (wp.is_pass_b == 0u && cut_flag[0] == 0u) {
            ev = flow_eval_from_packed(sh_flow[lid], sh_fb[lid]);
        } else {
            let qf = gather_quad_flow(px_mid, py_mid);
            ev = eval_pixel_flow(qf, px_mid, py_mid);
        }

        let sx = (f32(qx) + 0.5) * wp.scale_x - 0.5;
        let sy = (f32(qy) + 0.5) * wp.scale_y - 0.5;
        var uv_f = fetch_mc_uv(ev, sx, sy);

        var y00_f = tile_12tap(px0, py0, base_ix, base_iy, tile_w, true);
        var y10_f = tile_12tap(px1, py0, base_ix, base_iy, tile_w, true);
        var y01_f = tile_12tap(px0, py1, base_ix, base_iy, tile_w, true);
        var y11_f = tile_12tap(px1, py1, base_ix, base_iy, tile_w, true);

        if (wp.hist_valid != 0u && cut_flag[0] == 0u && !ev.hud) {
            let p_uv_q = vec2<f32>((f32(qx * 2u) + 1.0) * wp.inv_ow, (f32(qy * 2u) + 1.0) * wp.inv_oh);
            var mv_px_q: vec2<f32>;
            if (wp.is_pass_b != 0u) {
                mv_px_q = vec2<f32>(ev.v) * wp.dt_hist;
            } else {
                mv_px_q = -vec2<f32>(ev.v) * wp.dt_hist;
            }
            let mv_uv = mv_px_q * vec2<f32>(wp.inv_sw, wp.inv_sh);
            let hist_uv_q = p_uv_q + mv_uv;
            if (hist_uv_q.x >= 0.0 && hist_uv_q.y >= 0.0 && hist_uv_q.x <= 1.0 && hist_uv_q.y <= 1.0) {
                let w_hist = flt(0.85) * (flt(1.0) - ev.occ_factor);
                let huv_quad = vec2f(textureSampleLevel(hist_uv_prev, samp_lin, hist_uv_q, 0.0).xy);
                let huv_clamped = clamp_tsr_uv_nbr(ev, huv_quad, uv_f, sx, sy);
                if (w_hist > flt(0.01)) {
                    let p_uv_00 = vec2<f32>((f32(ox0) + 0.5) * wp.inv_ow, (f32(oy0) + 0.5) * wp.inv_oh);
                    let hy4 = sample_catmull_rom_quad_y(p_uv_00 + mv_uv);
                    let box_yc = compute_ycocg_box_tile(px_mid, py_mid, uv_f, base_ix, base_iy, tile_w);
                    let shift_in = yuv_to_ycocg(flt(0.0), huv_clamped.x, huv_clamped.y).x;
                    let shift_out = ycocg_to_y_unclamped(flt(0.0), box_yc.bmin.y, box_yc.bmin.z);
                    let hy_c = clamp(
                        clamp(hy4 + vec4f(shift_in), vec4f(box_yc.bmin.x), vec4f(box_yc.bmax.x)) + vec4f(shift_out),
                        vec4f(flt(0.0)),
                        vec4f(flt(1.0))
                    );
                    let omt_h = flt(1.0) - w_hist;
                    y00_f = y00_f * omt_h + hy_c.x * w_hist;
                    y10_f = y10_f * omt_h + hy_c.y * w_hist;
                    y01_f = y01_f * omt_h + hy_c.z * w_hist;
                    y11_f = y11_f * omt_h + hy_c.w * w_hist;
                }
                let w_uv = flt(0.75) * (flt(1.0) - ev.occ_factor);
                uv_f = uv_f * (flt(1.0) - w_uv) + huv_clamped * w_uv;
            }
        }

        textureStore(hist_y_curr, vec2<i32>(i32(ox0), i32(oy0)), vec4<f32>(f32(y00_f), 0.0, 0.0, 1.0));
        textureStore(hist_y_curr, vec2<i32>(i32(ox0 + 1u), i32(oy0)), vec4<f32>(f32(y10_f), 0.0, 0.0, 1.0));
        textureStore(hist_y_curr, vec2<i32>(i32(ox0), i32(oy0 + 1u)), vec4<f32>(f32(y01_f), 0.0, 0.0, 1.0));
        textureStore(hist_y_curr, vec2<i32>(i32(ox0 + 1u), i32(oy0 + 1u)), vec4<f32>(f32(y11_f), 0.0, 0.0, 1.0));
        textureStore(hist_uv_curr, vec2<i32>(i32(qx), i32(qy)), vec4<f32>(f32(uv_f.x), f32(uv_f.y), 0.0, 1.0));

        p_y0 = f_to_u8(y00_f) | (f_to_u8(y10_f) << 8u);
        p_y1 = f_to_u8(y01_f) | (f_to_u8(y11_f) << 8u);
        p_uv = f_to_u8(uv_f.x) | (f_to_u8(uv_f.y) << 8u);
    }

    pack_and_store_nv12(lid, in_bounds, qx, qy, p_y0, p_y1, p_uv, true);
}

fn byte_at(byte_idx: u32) -> u32 {
    if (byte_idx < wp.uv_byte_off) {
        let y = byte_idx / wp.ow;
        let x = byte_idx - y * wp.ow;
        let px = (f32(x) + 0.5) * wp.scale_x - 0.5;
        let py = (f32(y) + 0.5) * wp.scale_y - 0.5;
        let qf = gather_quad_flow(px, py);
        let ev = eval_pixel_flow(qf, px, py);
        var yf = synth_luma_pixel(ev, px, py);
        if (wp.mode == 3u) {
            let sx = (f32(x >> 1u) + 0.5) * wp.scale_x - 0.5;
            let sy = (f32(y >> 1u) + 0.5) * wp.scale_y - 0.5;
            let uv_f = fetch_mc_uv(ev, sx, sy);
            let box_yc = compute_ycocg_box(ev, px, py, sx, sy);
            yf = apply_tsr_y(ev, box_yc, yf, uv_f, x, y);
            textureStore(hist_y_curr, vec2<i32>(i32(x), i32(y)), vec4<f32>(f32(yf), 0.0, 0.0, 1.0));
        }
        if (wp.write_hi_y != 0u) {
            textureStore(hi_y_out, vec2<i32>(i32(x), i32(y)), vec4<f32>(f32(yf), 0.0, 0.0, 1.0));
            return 0u;
        }
        return f_to_u8(yf);
    } else {
        let uvo = byte_idx - wp.uv_byte_off;
        let row_bytes = wp.ow;
        let cy = uvo / row_bytes;
        let rx = uvo - cy * row_bytes;
        let cx = rx >> 1u;
        let is_v = (rx & 1u) != 0u;
        let px = (f32(cx * 2u) + 1.0) * wp.scale_x - 0.5;
        let py = (f32(cy * 2u) + 1.0) * wp.scale_y - 0.5;
        let sx = (f32(cx) + 0.5) * wp.scale_x - 0.5;
        let sy = (f32(cy) + 0.5) * wp.scale_y - 0.5;
        let qf = gather_quad_flow(px, py);
        let ev = eval_pixel_flow(qf, px, py);
        var uv_f = fetch_mc_uv(ev, sx, sy);
        if (wp.mode == 3u) {
            uv_f = apply_tsr_uv(ev, uv_f, cx, cy);
            if (!is_v) {
                textureStore(hist_uv_curr, vec2<i32>(i32(cx), i32(cy)), vec4<f32>(f32(uv_f.x), f32(uv_f.y), 0.0, 1.0));
            }
        }
        return f_to_u8(select(uv_f.x, uv_f.y, is_v));
    }
}

@compute @workgroup_size(64, 1, 1)
fn warp_fused_linear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx4 = gid.x;
    if (idx4 >= wp.total_nv12_u32) { return; }
    let base = idx4 * 4u;
    let total_bytes = wp.uv_byte_off + (wp.ow >> 1u) * (wp.oh >> 1u) * 2u;
    var packed: u32 = 0u;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        if (base + k < total_bytes) {
            packed = packed | ((byte_at(base + k) & 0xffu) << (k * 8u));
        }
    }
    if (wp.write_hi_y == 0u || base >= wp.uv_byte_off) {
        out_nv12[idx4] = packed;
    }
}
"#;

const SHADER_RCAS_BODY: &str = r#"
struct RcasParams {
    ow: u32,
    oh: u32,
    total_y_u32: u32,
    sharpness: f32,
};

@group(0) @binding(0) var<uniform> rp: RcasParams;
@group(0) @binding(1) var hi_y_in: texture_2d<f32>;
@group(0) @binding(2) var<storage, read_write> out_nv12: array<u32>;

fn rcas_eval(c: flt, n: flt, s: flt, w: flt, e: flt) -> u32 {
    let mx4 = max(max(n, s), max(w, e));
    let mn4 = min(min(n, s), min(w, e));
    let hit_min = min(mn4, c) / max(flt(4.0) * mx4, flt(1e-4));
    let hit_max = (flt(1.0) - max(mx4, c)) / min(flt(4.0) * mn4 - flt(4.0), flt(-1e-4));
    let lobe = clamp(min(hit_min, hit_max), flt(-0.1875), flt(0.0)) * flt(rp.sharpness);
    let out_f = clamp((c + lobe * (n + s + w + e)) / (flt(1.0) + flt(4.0) * lobe), flt(0.0), flt(1.0));
    return u32(round(f32(out_f) * 255.0));
}

var<workgroup> sh_rcas: array<flt, 340>;

@compute @workgroup_size(8, 8, 1)
fn rcas_aligned(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid2: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let bx = i32(wid.x * 32u);
    let by = i32(wid.y * 8u);
    let wi = i32(rp.ow);
    let hi = i32(rp.oh);

    for (var k: u32 = lid; k < 340u; k = k + 64u) {
        let sy = i32(k / 34u);
        let sx = i32(k) - sy * 34;
        let gx = clamp(bx - 1 + sx, 0, wi - 1);
        let gy = clamp(by - 1 + sy, 0, hi - 1);
        sh_rcas[k] = flt(textureLoad(hi_y_in, vec2<i32>(gx, gy), 0).r);
    }
    workgroupBarrier();

    let x0 = wid.x * 32u + lid2.x * 4u;
    let y = wid.y * 8u + lid2.y;
    if (x0 < rp.ow && y < rp.oh) {
        let cx = lid2.x * 4u + 1u;
        let row = (lid2.y + 1u) * 34u;
        let row_n = lid2.y * 34u;
        let row_s = (lid2.y + 2u) * 34u;

        let p0 = rcas_eval(sh_rcas[row + cx],      sh_rcas[row_n + cx],      sh_rcas[row_s + cx],      sh_rcas[row + cx - 1u], sh_rcas[row + cx + 1u]);
        let p1 = rcas_eval(sh_rcas[row + cx + 1u], sh_rcas[row_n + cx + 1u], sh_rcas[row_s + cx + 1u], sh_rcas[row + cx],      sh_rcas[row + cx + 2u]);
        let p2 = rcas_eval(sh_rcas[row + cx + 2u], sh_rcas[row_n + cx + 2u], sh_rcas[row_s + cx + 2u], sh_rcas[row + cx + 1u], sh_rcas[row + cx + 3u]);
        let p3 = rcas_eval(sh_rcas[row + cx + 3u], sh_rcas[row_n + cx + 3u], sh_rcas[row_s + cx + 3u], sh_rcas[row + cx + 2u], sh_rcas[row + cx + 4u]);

        let packed = p0 | (p1 << 8u) | (p2 << 16u) | (p3 << 24u);
        let stride = rp.ow >> 2u;
        out_nv12[y * stride + (x0 >> 2u)] = packed;
    }
}

fn rcas_at(x: i32, y: i32) -> u32 {
    let wi = i32(rp.ow) - 1;
    let hi = i32(rp.oh) - 1;
    let c = flt(textureLoad(hi_y_in, vec2<i32>(x, y), 0).r);
    let n = flt(textureLoad(hi_y_in, vec2<i32>(x, max(y - 1, 0)), 0).r);
    let s = flt(textureLoad(hi_y_in, vec2<i32>(x, min(y + 1, hi)), 0).r);
    let w = flt(textureLoad(hi_y_in, vec2<i32>(max(x - 1, 0), y), 0).r);
    let e = flt(textureLoad(hi_y_in, vec2<i32>(min(x + 1, wi), y), 0).r);
    return rcas_eval(c, n, s, w, e);
}

@compute @workgroup_size(64, 1, 1)
fn rcas_linear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx4 = gid.x;
    if (idx4 >= rp.total_y_u32) { return; }
    let base = idx4 * 4u;
    let total_y = rp.ow * rp.oh;
    var packed: u32 = 0u;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let bi = base + k;
        if (bi < total_y) {
            let y = i32(bi / rp.ow);
            let x = i32(bi) - y * i32(rp.ow);
            packed = packed | ((rcas_at(x, y) & 0xffu) << (k * 8u));
        }
    }
    if (base + 4u <= total_y) {
        out_nv12[idx4] = packed;
    } else {
        let mask = (1u << ((total_y - base) * 8u)) - 1u;
        out_nv12[idx4] = (out_nv12[idx4] & ~mask) | packed;
    }
}
"#;

pub fn portable_wgsl_sources() -> [(&'static str, &'static str); 7] {
    [
        ("down", SHADER_DOWN_BODY),
        ("census", SHADER_CENSUS_BODY),
        ("cut", SHADER_CUT_BODY),
        ("flow", SHADER_FLOW_BODY),
        ("mid", SHADER_MID_BODY),
        ("warp", SHADER_WARP_BODY),
        ("rcas", SHADER_RCAS_BODY),
    ]
}

pub struct GpuCtx {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
    pub device_type: String,
    pub backend_api: String,
    pub max_texture_dim_2d: u32,
    pub max_wg_storage_bytes: u32,
    pub uses_f16: bool,
    pub has_timestamps: bool,
    timestamp_period_ns: f32,
    pyr_tex_fmt: wgpu::TextureFormat,
    flow_tex_fmt: wgpu::TextureFormat,
    hist_y_fmt: wgpu::TextureFormat,
    hist_uv_fmt: wgpu::TextureFormat,
    down_bgl: wgpu::BindGroupLayout,
    cen_bgl: wgpu::BindGroupLayout,
    cut_bgl: wgpu::BindGroupLayout,
    dir_bgl: wgpu::BindGroupLayout,
    mid_bgl: wgpu::BindGroupLayout,
    warp_bgl: wgpu::BindGroupLayout,
    rcas_bgl: wgpu::BindGroupLayout,
    down2_pyr_pipe: wgpu::ComputePipeline,
    census_3x3_pipe: wgpu::ComputePipeline,
    scene_cut_pipe: wgpu::ComputePipeline,
    coarse_l3_pipe: wgpu::ComputePipeline,
    refine_up_pipe: wgpu::ComputePipeline,
    refine_jacobi_pipe: wgpu::ComputePipeline,
    mid_init_pipe: wgpu::ComputePipeline,
    mid_refine_pipe: wgpu::ComputePipeline,
    subpixel_mid_pipe: wgpu::ComputePipeline,
    warp_none_pipe: wgpu::ComputePipeline,
    warp_sgsr_pipe: wgpu::ComputePipeline,
    warp_fsr1_pipe: wgpu::ComputePipeline,
    warp_tsr_pipe: wgpu::ComputePipeline,
    warp_linear_pipe: wgpu::ComputePipeline,
    rcas_aligned_pipe: wgpu::ComputePipeline,
    rcas_linear_pipe: wgpu::ComputePipeline,
}

impl GpuCtx {
    pub fn init() -> Result<Arc<Self>, String> {
        let backends = if cfg!(target_os = "macos") {
            wgpu::Backends::METAL
        } else if cfg!(target_os = "windows") {
            wgpu::Backends::VULKAN | wgpu::Backends::DX12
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
            return Err(format!("refusing CPU/software adapter ({})", info.name));
        }

        let avail_features = adapter.features();
        let use_f16 = avail_features.contains(wgpu::Features::SHADER_F16);
        let has_tex_adapter =
            avail_features.contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES);
        let has_timestamps = avail_features.contains(wgpu::Features::TIMESTAMP_QUERY);

        let mut required_features = wgpu::Features::empty();
        if use_f16 {
            required_features |= wgpu::Features::SHADER_F16;
        }
        if has_tex_adapter {
            required_features |= wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
        }
        if has_timestamps {
            required_features |= wgpu::Features::TIMESTAMP_QUERY;
        }

        let (pyr_tex_fmt, pyr_wgsl_fmt) = if has_tex_adapter
            && adapter
                .get_texture_format_features(wgpu::TextureFormat::R16Float)
                .allowed_usages
                .contains(wgpu::TextureUsages::STORAGE_BINDING)
        {
            (wgpu::TextureFormat::R16Float, "r16float")
        } else {
            (wgpu::TextureFormat::R32Float, "r32float")
        };

        let (flow_tex_fmt, flow_wgsl_fmt) = if has_tex_adapter
            && adapter
                .get_texture_format_features(wgpu::TextureFormat::Rg16Float)
                .allowed_usages
                .contains(wgpu::TextureUsages::STORAGE_BINDING)
        {
            (wgpu::TextureFormat::Rg16Float, "rg16float")
        } else {
            (wgpu::TextureFormat::Rgba16Float, "rgba16float")
        };

        let (hist_y_fmt, hist_y_wgsl_fmt) = if has_tex_adapter
            && adapter
                .get_texture_format_features(wgpu::TextureFormat::R8Unorm)
                .allowed_usages
                .contains(wgpu::TextureUsages::STORAGE_BINDING)
        {
            (wgpu::TextureFormat::R8Unorm, "r8unorm")
        } else {
            (pyr_tex_fmt, pyr_wgsl_fmt)
        };

        let (hist_uv_fmt, hist_uv_wgsl_fmt) = if has_tex_adapter
            && adapter
                .get_texture_format_features(wgpu::TextureFormat::Rg8Unorm)
                .allowed_usages
                .contains(wgpu::TextureUsages::STORAGE_BINDING)
        {
            (wgpu::TextureFormat::Rg8Unorm, "rg8unorm")
        } else {
            (flow_tex_fmt, flow_wgsl_fmt)
        };

        let limits = adapter.limits();
        let max_texture_dim_2d = limits.max_texture_dimension_2d;
        let max_wg_storage_bytes = limits.max_compute_workgroup_storage_size;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("vidboost-v2.5-gpu"),
            required_features,
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .map_err(|e| format!("request_device failed: {e:?}"))?;

        let timestamp_period_ns = if has_timestamps {
            queue.get_timestamp_period()
        } else {
            0.0
        };

        let down_src = build_shader_source(SHADER_DOWN_BODY, use_f16, pyr_wgsl_fmt, flow_wgsl_fmt, hist_y_wgsl_fmt, hist_uv_wgsl_fmt);
        let cen_src = build_shader_source(SHADER_CENSUS_BODY, use_f16, pyr_wgsl_fmt, flow_wgsl_fmt, hist_y_wgsl_fmt, hist_uv_wgsl_fmt);
        let cut_src = build_shader_source(SHADER_CUT_BODY, use_f16, pyr_wgsl_fmt, flow_wgsl_fmt, hist_y_wgsl_fmt, hist_uv_wgsl_fmt);
        let flow_src = build_shader_source(SHADER_FLOW_BODY, use_f16, pyr_wgsl_fmt, flow_wgsl_fmt, hist_y_wgsl_fmt, hist_uv_wgsl_fmt);
        let mid_src = build_shader_source(SHADER_MID_BODY, use_f16, pyr_wgsl_fmt, flow_wgsl_fmt, hist_y_wgsl_fmt, hist_uv_wgsl_fmt);
        let warp_src = build_shader_source(SHADER_WARP_BODY, use_f16, pyr_wgsl_fmt, flow_wgsl_fmt, hist_y_wgsl_fmt, hist_uv_wgsl_fmt);
        let rcas_src = build_shader_source(SHADER_RCAS_BODY, use_f16, pyr_wgsl_fmt, flow_wgsl_fmt, hist_y_wgsl_fmt, hist_uv_wgsl_fmt);

        let mk_mod = |lbl: &str, src: String| {
            device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(lbl),
                source: wgpu::ShaderSource::Wgsl(src.into()),
            })
        };
        let down_mod = mk_mod("v25-down", down_src);
        let cen_mod = mk_mod("v25-census", cen_src);
        let cut_mod = mk_mod("v25-cut", cut_src);
        let flow_mod = mk_mod("v25-flow", flow_src);
        let mid_mod = mk_mod("v25-mid", mid_src);
        let warp_mod = mk_mod("v25-warp", warp_src);
        let rcas_mod = mk_mod("v25-rcas", rcas_src);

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
        let bgl_tex_f = |binding: u32, filterable: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let bgl_tex_u = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Uint,
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let bgl_st_tex = |binding: u32, format: wgpu::TextureFormat| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::StorageTexture {
                access: wgpu::StorageTextureAccess::WriteOnly,
                format,
                view_dimension: wgpu::TextureViewDimension::D2,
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

        let down_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("down_bgl"),
            entries: &[
                bgl_buf(0, wgpu::BufferBindingType::Uniform),
                bgl_tex_f(1, true),
                bgl_samp(2),
                bgl_st_tex(3, pyr_tex_fmt),
            ],
        });
        let down_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("down_pl"),
            bind_group_layouts: &[Some(&down_bgl)],
            immediate_size: 0,
        });
        let down2_pyr_pipe = make_pipe(&down_pl, &down_mod, "down2_pyr");

        let cen_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cen_bgl"),
            entries: &[
                bgl_buf(0, wgpu::BufferBindingType::Uniform),
                bgl_tex_f(1, false),
                bgl_st_tex(2, wgpu::TextureFormat::R32Uint),
            ],
        });
        let cen_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cen_pl"),
            bind_group_layouts: &[Some(&cen_bgl)],
            immediate_size: 0,
        });
        let census_3x3_pipe = make_pipe(&cen_pl, &cen_mod, "census_3x3_packed");

        let cut_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("cut_bgl"),
            entries: &[
                bgl_buf(0, wgpu::BufferBindingType::Uniform),
                bgl_tex_f(1, false),
                bgl_tex_f(2, false),
                bgl_buf(3, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let cut_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cut_pl"),
            bind_group_layouts: &[Some(&cut_bgl)],
            immediate_size: 0,
        });
        let scene_cut_pipe = make_pipe(&cut_pl, &cut_mod, "scene_cut_l3");

        let dir_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dir_bgl"),
            entries: &[
                bgl_buf(0, wgpu::BufferBindingType::Uniform),
                bgl_tex_u(1),
                bgl_tex_u(2),
                bgl_tex_f(3, false),
                bgl_st_tex(4, flow_tex_fmt),
                bgl_buf(5, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_tex_f(6, true),
                bgl_tex_f(7, true),
                bgl_samp(8),
            ],
        });
        let dir_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dir_pl"),
            bind_group_layouts: &[Some(&dir_bgl)],
            immediate_size: 0,
        });
        let coarse_l3_pipe = make_pipe(&dir_pl, &flow_mod, "coarse_l3");
        let refine_up_pipe = make_pipe(&dir_pl, &flow_mod, "refine_up");
        let refine_jacobi_pipe = make_pipe(&dir_pl, &flow_mod, "refine_jacobi");

        let mid_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("mid_bgl"),
            entries: &[
                bgl_buf(0, wgpu::BufferBindingType::Uniform),
                bgl_tex_u(1),
                bgl_tex_u(2),
                bgl_tex_f(3, false),
                bgl_tex_f(4, false),
                bgl_tex_f(5, false),
                bgl_st_tex(6, flow_tex_fmt),
                bgl_buf(7, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_tex_f(8, true),
                bgl_tex_f(9, true),
                bgl_samp(10),
            ],
        });
        let mid_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("mid_pl"),
            bind_group_layouts: &[Some(&mid_bgl)],
            immediate_size: 0,
        });
        let mid_init_pipe = make_pipe(&mid_pl, &mid_mod, "mid_init_l1");
        let mid_refine_pipe = make_pipe(&mid_pl, &mid_mod, "mid_refine_l1");
        let subpixel_mid_pipe = make_pipe(&mid_pl, &mid_mod, "subpixel_mid_l1");

        let warp_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("warp_bgl"),
            entries: &[
                bgl_buf(0, wgpu::BufferBindingType::Uniform),
                bgl_tex_f(1, true),
                bgl_tex_f(2, true),
                bgl_tex_f(3, true),
                bgl_tex_f(4, true),
                bgl_samp(5),
                bgl_tex_f(6, true),
                bgl_tex_f(7, true),
                bgl_tex_f(8, true),
                bgl_buf(9, wgpu::BufferBindingType::Storage { read_only: true }),
                bgl_tex_f(10, true),
                bgl_tex_f(11, true),
                bgl_st_tex(12, hist_y_fmt),
                bgl_st_tex(13, hist_uv_fmt),
                bgl_st_tex(14, hist_y_fmt),
                bgl_buf(15, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let warp_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("warp_pl"),
            bind_group_layouts: &[Some(&warp_bgl)],
            immediate_size: 0,
        });
        let warp_none_pipe = make_pipe(&warp_pl, &warp_mod, "warp_aligned_none");
        let warp_sgsr_pipe = make_pipe(&warp_pl, &warp_mod, "warp_aligned_sgsr");
        let warp_fsr1_pipe = make_pipe(&warp_pl, &warp_mod, "warp_aligned_fsr1");
        let warp_tsr_pipe = make_pipe(&warp_pl, &warp_mod, "warp_aligned_tsr");
        let warp_linear_pipe = make_pipe(&warp_pl, &warp_mod, "warp_fused_linear");

        let rcas_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rcas_bgl"),
            entries: &[
                bgl_buf(0, wgpu::BufferBindingType::Uniform),
                bgl_tex_f(1, false),
                bgl_buf(2, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let rcas_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rcas_pl"),
            bind_group_layouts: &[Some(&rcas_bgl)],
            immediate_size: 0,
        });
        let rcas_aligned_pipe = make_pipe(&rcas_pl, &rcas_mod, "rcas_aligned");
        let rcas_linear_pipe = make_pipe(&rcas_pl, &rcas_mod, "rcas_linear");

        let device_type = format!("{:?}", info.device_type);
        let backend_api = format!("{:?}", info.backend);

        Ok(Arc::new(Self {
            device,
            queue,
            adapter_name: info.name,
            device_type,
            backend_api,
            max_texture_dim_2d,
            max_wg_storage_bytes,
            uses_f16: use_f16,
            has_timestamps,
            timestamp_period_ns,
            pyr_tex_fmt,
            flow_tex_fmt,
            hist_y_fmt,
            hist_uv_fmt,
            down_bgl,
            cen_bgl,
            cut_bgl,
            dir_bgl,
            mid_bgl,
            warp_bgl,
            rcas_bgl,
            down2_pyr_pipe,
            census_3x3_pipe,
            scene_cut_pipe,
            coarse_l3_pipe,
            refine_up_pipe,
            refine_jacobi_pipe,
            mid_init_pipe,
            mid_refine_pipe,
            subpixel_mid_pipe,
            warp_none_pipe,
            warp_sgsr_pipe,
            warp_fsr1_pipe,
            warp_tsr_pipe,
            warp_linear_pipe,
            rcas_aligned_pipe,
            rcas_linear_pipe,
        }))
    }
}

struct PrepSlotBgs {
    down_l1: wgpu::BindGroup,
    cen_l1: wgpu::BindGroup,
    down_l2: wgpu::BindGroup,
    cen_l2: wgpu::BindGroup,
    down_l3: wgpu::BindGroup,
    cen_l3: wgpu::BindGroup,
}

struct DirFlowChain {
    bg_l3: wgpu::BindGroup,
    bg_l3_j1: wgpu::BindGroup,
    bg_l3_j2: wgpu::BindGroup,
    bg_l2_up: wgpu::BindGroup,
    bg_l2_j1: wgpu::BindGroup,
    bg_l2_j2: wgpu::BindGroup,
    bg_l1_up: wgpu::BindGroup,
    bg_l1_j1: wgpu::BindGroup,
}

pub struct GpuSession {
    ctx: Arc<GpuCtx>,
    sw: usize,
    sh: usize,
    ow: usize,
    oh: usize,
    upscale: UpscaleMode,
    sharpness: f32,
    y_bytes: usize,
    out_nv12_bytes: usize,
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
    slots_y: [wgpu::Texture; 2],
    slots_uv: [wgpu::Texture; 2],
    prep_bgs: [PrepSlotBgs; 2],
    cut_bgs: [wgpu::BindGroup; 2],
    dir_chains_f: [DirFlowChain; 2],
    dir_chains_b: [DirFlowChain; 2],
    mid_init_bgs: [wgpu::BindGroup; 2],
    mid_ref_bgs: [wgpu::BindGroup; 2],
    mid_ref2_bgs: [wgpu::BindGroup; 2],
    mid_subpx_bgs: [wgpu::BindGroup; 2],
    wp_buf: wgpu::Buffer,
    warp_bgs: [[wgpu::BindGroup; 2]; 2],
    rcas_bg: wgpu::BindGroup,
    out_nv12: wgpu::Buffer,
    stg_nv12: wgpu::Buffer,
    ts_query: Option<wgpu::QuerySet>,
    ts_resolve: Option<wgpu::Buffer>,
    ts_stg: Option<wgpu::Buffer>,
    ts_prep_pending: bool,
    ts_flow_pending: bool,
    pub stats: GpuPassTimings,
    prev_slot: usize,
    hist_slot: usize,
    hist_valid: bool,
    _keep_sampler: wgpu::Sampler,
    _keep_textures: Vec<wgpu::Texture>,
    _keep_buffers: Vec<wgpu::Buffer>,
}

fn aligned_size(bytes: usize) -> u64 {
    bytes.div_ceil(4).max(1) as u64 * 4
}

impl GpuSession {
    pub fn new(
        ctx: Arc<GpuCtx>,
        sw: usize,
        sh: usize,
        ow: usize,
        oh: usize,
        upscale: UpscaleMode,
        sharpness: f32,
    ) -> Self {
        let dev = &ctx.device;
        let y_bytes = sw * sh;
        let out_nv12_bytes = nv12_size(ow, oh);

        let w1 = (sw / 2).max(1) as u32;
        let h1 = (sh / 2).max(1) as u32;
        let w2 = (w1 / 2).max(1);
        let h2 = (h1 / 2).max(1);
        let w3 = (w2 / 2).max(1);
        let h3 = (h2 / 2).max(1);

        let bw1 = w1.div_ceil(4);
        let bh1 = h1.div_ceil(4);
        let bw2 = w2.div_ceil(4);
        let bh2 = h2.div_ceil(4);
        let bw3 = w3.div_ceil(4);
        let bh3 = h3.div_ceil(4);

        let samp_lin = dev.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("v25_linear_clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            ..Default::default()
        });

        let mk_in_tex = |lbl: &str, tw: u32, th: u32, fmt: wgpu::TextureFormat| {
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
                format: fmt,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
        };
        let mk_st_tex = |lbl: &str, tw: u32, th: u32, fmt: wgpu::TextureFormat| {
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
                format: fmt,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
                view_formats: &[],
            })
        };
        let mk_storage = |lbl: &str, size: u64| {
            dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some(lbl),
                size: size.max(16),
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

        let slots_y = [
            mk_in_tex("y0", sw as u32, sh as u32, wgpu::TextureFormat::R8Unorm),
            mk_in_tex("y1", sw as u32, sh as u32, wgpu::TextureFormat::R8Unorm),
        ];
        let slots_uv = [
            mk_in_tex("uv0", w1, h1, wgpu::TextureFormat::Rg8Unorm),
            mk_in_tex("uv1", w1, h1, wgpu::TextureFormat::Rg8Unorm),
        ];
        let y_views = [
            slots_y[0].create_view(&Default::default()),
            slots_y[1].create_view(&Default::default()),
        ];
        let uv_views = [
            slots_uv[0].create_view(&Default::default()),
            slots_uv[1].create_view(&Default::default()),
        ];

        let pyr_l1 = [
            mk_st_tex("pyr_l1_0", w1, h1, ctx.pyr_tex_fmt),
            mk_st_tex("pyr_l1_1", w1, h1, ctx.pyr_tex_fmt),
        ];
        let pyr_l2 = [
            mk_st_tex("pyr_l2_0", w2, h2, ctx.pyr_tex_fmt),
            mk_st_tex("pyr_l2_1", w2, h2, ctx.pyr_tex_fmt),
        ];
        let pyr_l3 = [
            mk_st_tex("pyr_l3_0", w3, h3, ctx.pyr_tex_fmt),
            mk_st_tex("pyr_l3_1", w3, h3, ctx.pyr_tex_fmt),
        ];

        let cen_l1 = [
            mk_st_tex("cen_l1_0", w1.div_ceil(4), h1, wgpu::TextureFormat::R32Uint),
            mk_st_tex("cen_l1_1", w1.div_ceil(4), h1, wgpu::TextureFormat::R32Uint),
        ];
        let cen_l2 = [
            mk_st_tex("cen_l2_0", w2.div_ceil(4), h2, wgpu::TextureFormat::R32Uint),
            mk_st_tex("cen_l2_1", w2.div_ceil(4), h2, wgpu::TextureFormat::R32Uint),
        ];
        let cen_l3 = [
            mk_st_tex("cen_l3_0", w3.div_ceil(4), h3, wgpu::TextureFormat::R32Uint),
            mk_st_tex("cen_l3_1", w3.div_ceil(4), h3, wgpu::TextureFormat::R32Uint),
        ];

        let pv_l1 = [pyr_l1[0].create_view(&Default::default()), pyr_l1[1].create_view(&Default::default())];
        let pv_l2 = [pyr_l2[0].create_view(&Default::default()), pyr_l2[1].create_view(&Default::default())];
        let pv_l3 = [pyr_l3[0].create_view(&Default::default()), pyr_l3[1].create_view(&Default::default())];
        let cv_l1 = [cen_l1[0].create_view(&Default::default()), cen_l1[1].create_view(&Default::default())];
        let cv_l2 = [cen_l2[0].create_view(&Default::default()), cen_l2[1].create_view(&Default::default())];
        let cv_l3 = [cen_l3[0].create_view(&Default::default()), cen_l3[1].create_view(&Default::default())];

        let flow_l3 = mk_st_tex("flow_l3", bw3, bh3, ctx.flow_tex_fmt);
        let flow_l3_tmp = mk_st_tex("flow_l3_tmp", bw3, bh3, ctx.flow_tex_fmt);
        let flow_l2_a = mk_st_tex("flow_l2_a", bw2, bh2, ctx.flow_tex_fmt);
        let flow_l2_b = mk_st_tex("flow_l2_b", bw2, bh2, ctx.flow_tex_fmt);
        let flow_l1_tmp = mk_st_tex("flow_l1_tmp", bw1, bh1, ctx.flow_tex_fmt);
        let flow_f1 = mk_st_tex("flow_f1", bw1, bh1, ctx.flow_tex_fmt);
        let flow_b1 = mk_st_tex("flow_b1", bw1, bh1, ctx.flow_tex_fmt);
        let flow_m1 = mk_st_tex("flow_m1", bw1, bh1, ctx.flow_tex_fmt);

        let fv_l3 = flow_l3.create_view(&Default::default());
        let fv_l3_tmp = flow_l3_tmp.create_view(&Default::default());
        let fv_l2_a = flow_l2_a.create_view(&Default::default());
        let fv_l2_b = flow_l2_b.create_view(&Default::default());
        let fv_l1_tmp = flow_l1_tmp.create_view(&Default::default());
        let fv_f1 = flow_f1.create_view(&Default::default());
        let fv_b1 = flow_b1.create_view(&Default::default());
        let fv_m1 = flow_m1.create_view(&Default::default());

        // High-res optional buffers (only full-size when needed by fsr1+RCAS or tsr)
        let (hw_rcas_w, hw_rcas_h) = if upscale == UpscaleMode::Fsr1 && sharpness > 0.0 {
            (ow as u32, oh as u32)
        } else {
            (1, 1)
        };
        let hi_y = mk_st_tex("hi_y", hw_rcas_w, hw_rcas_h, ctx.hist_y_fmt);
        let hi_y_view = hi_y.create_view(&Default::default());

        let (hw_tsr_w, hw_tsr_h) = if upscale == UpscaleMode::Tsr {
            (ow as u32, oh as u32)
        } else {
            (2, 2)
        };
        let hist_y = [
            mk_st_tex("hist_y_0", hw_tsr_w, hw_tsr_h, ctx.hist_y_fmt),
            mk_st_tex("hist_y_1", hw_tsr_w, hw_tsr_h, ctx.hist_y_fmt),
        ];
        let hist_uv = [
            mk_st_tex("hist_uv_0", hw_tsr_w / 2, hw_tsr_h / 2, ctx.hist_uv_fmt),
            mk_st_tex("hist_uv_1", hw_tsr_w / 2, hw_tsr_h / 2, ctx.hist_uv_fmt),
        ];
        let hv_y = [hist_y[0].create_view(&Default::default()), hist_y[1].create_view(&Default::default())];
        let hv_uv = [hist_uv[0].create_view(&Default::default()), hist_uv[1].create_view(&Default::default())];

        let cut_flag = mk_storage("cut_flag", 16);

        let dp1 = mk_uniform(
            "dp1",
            bytemuck::bytes_of(&DownParams {
                sw: sw as u32,
                sh: sh as u32,
                dw: w1,
                dh: h1,
                inv_dw: 1.0 / w1 as f32,
                inv_dh: 1.0 / h1 as f32,
                _pad0: 0,
                _pad1: 0,
            }),
        );
        let dp2 = mk_uniform(
            "dp2",
            bytemuck::bytes_of(&DownParams {
                sw: w1,
                sh: h1,
                dw: w2,
                dh: h2,
                inv_dw: 1.0 / w2 as f32,
                inv_dh: 1.0 / h2 as f32,
                _pad0: 0,
                _pad1: 0,
            }),
        );
        let dp3 = mk_uniform(
            "dp3",
            bytemuck::bytes_of(&DownParams {
                sw: w2,
                sh: h2,
                dw: w3,
                dh: h3,
                inv_dw: 1.0 / w3 as f32,
                inv_dh: 1.0 / h3 as f32,
                _pad0: 0,
                _pad1: 0,
            }),
        );

        let mk_down_bg = |u: &wgpu::Buffer, src: &wgpu::TextureView, dst_p: &wgpu::TextureView| {
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("down_bg"),
                layout: &ctx.down_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(src) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&samp_lin) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(dst_p) },
                ],
            })
        };
        let mk_cen_bg = |u: &wgpu::Buffer, src: &wgpu::TextureView, dst_c: &wgpu::TextureView| {
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cen_bg"),
                layout: &ctx.cen_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(src) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(dst_c) },
                ],
            })
        };

        let prep_bgs = [
            PrepSlotBgs {
                down_l1: mk_down_bg(&dp1, &y_views[0], &pv_l1[0]),
                cen_l1: mk_cen_bg(&dp1, &pv_l1[0], &cv_l1[0]),
                down_l2: mk_down_bg(&dp2, &pv_l1[0], &pv_l2[0]),
                cen_l2: mk_cen_bg(&dp2, &pv_l2[0], &cv_l2[0]),
                down_l3: mk_down_bg(&dp3, &pv_l2[0], &pv_l3[0]),
                cen_l3: mk_cen_bg(&dp3, &pv_l3[0], &cv_l3[0]),
            },
            PrepSlotBgs {
                down_l1: mk_down_bg(&dp1, &y_views[1], &pv_l1[1]),
                cen_l1: mk_cen_bg(&dp1, &pv_l1[1], &cv_l1[1]),
                down_l2: mk_down_bg(&dp2, &pv_l1[1], &pv_l2[1]),
                cen_l2: mk_cen_bg(&dp2, &pv_l2[1], &cv_l2[1]),
                down_l3: mk_down_bg(&dp3, &pv_l2[1], &pv_l3[1]),
                cen_l3: mk_cen_bg(&dp3, &pv_l3[1], &cv_l3[1]),
            },
        ];

        let cp_buf = mk_uniform(
            "cut_params",
            bytemuck::bytes_of(&CutParams {
                w3,
                h3,
                total_px: w3 * h3,
                _pad: 0,
            }),
        );
        let mk_cut_bg = |va: &wgpu::TextureView, vb: &wgpu::TextureView| {
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cut_bg"),
                layout: &ctx.cut_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: cp_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(va) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(vb) },
                    wgpu::BindGroupEntry { binding: 3, resource: cut_flag.as_entire_binding() },
                ],
            })
        };
        let cut_bgs = [mk_cut_bg(&pv_l3[0], &pv_l3[1]), mk_cut_bg(&pv_l3[1], &pv_l3[0])];

        let dp_l3 = mk_uniform(
            "dir_l3",
            bytemuck::bytes_of(&DirParams { w: w3, h: h3, bw: bw3, bh: bh3, pbw: bw3, pbh: bh3, range: 12, lambda: 4 }),
        );
        let dp_l2 = mk_uniform(
            "dir_l2",
            bytemuck::bytes_of(&DirParams { w: w2, h: h2, bw: bw2, bh: bh2, pbw: bw3, pbh: bh3, range: 2, lambda: 4 }),
        );
        let dp_l1 = mk_uniform(
            "dir_l1",
            bytemuck::bytes_of(&DirParams { w: w1, h: h1, bw: bw1, bh: bh1, pbw: bw2, pbh: bh2, range: 2, lambda: 5 }),
        );

        let mk_dir_bg = |u: &wgpu::Buffer, ca: &wgpu::TextureView, cb: &wgpu::TextureView, pin: &wgpu::TextureView, pout: &wgpu::TextureView, pa: &wgpu::TextureView, pb: &wgpu::TextureView| {
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("dir_bg"),
                layout: &ctx.dir_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: u.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(ca) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(cb) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(pin) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(pout) },
                    wgpu::BindGroupEntry { binding: 5, resource: cut_flag.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(pa) },
                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(pb) },
                    wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::Sampler(&samp_lin) },
                ],
            })
        };

        let mk_dir_chain = |sa: usize, sb: usize, out_flow: &wgpu::TextureView| DirFlowChain {
            bg_l3: mk_dir_bg(&dp_l3, &cv_l3[sa], &cv_l3[sb], &fv_l2_a, &fv_l3, &pv_l3[sa], &pv_l3[sb]),
            bg_l3_j1: mk_dir_bg(&dp_l3, &cv_l3[sa], &cv_l3[sb], &fv_l3, &fv_l3_tmp, &pv_l3[sa], &pv_l3[sb]),
            bg_l3_j2: mk_dir_bg(&dp_l3, &cv_l3[sa], &cv_l3[sb], &fv_l3_tmp, &fv_l3, &pv_l3[sa], &pv_l3[sb]),
            bg_l2_up: mk_dir_bg(&dp_l2, &cv_l2[sa], &cv_l2[sb], &fv_l3, &fv_l2_a, &pv_l2[sa], &pv_l2[sb]),
            bg_l2_j1: mk_dir_bg(&dp_l2, &cv_l2[sa], &cv_l2[sb], &fv_l2_a, &fv_l2_b, &pv_l2[sa], &pv_l2[sb]),
            bg_l2_j2: mk_dir_bg(&dp_l2, &cv_l2[sa], &cv_l2[sb], &fv_l2_b, &fv_l2_a, &pv_l2[sa], &pv_l2[sb]),
            bg_l1_up: mk_dir_bg(&dp_l1, &cv_l1[sa], &cv_l1[sb], &fv_l2_a, &fv_l1_tmp, &pv_l1[sa], &pv_l1[sb]),
            bg_l1_j1: mk_dir_bg(&dp_l1, &cv_l1[sa], &cv_l1[sb], &fv_l1_tmp, out_flow, &pv_l1[sa], &pv_l1[sb]),
        };
        let dir_chains_f = [mk_dir_chain(0, 1, &fv_f1), mk_dir_chain(1, 0, &fv_f1)];
        let dir_chains_b = [mk_dir_chain(1, 0, &fv_b1), mk_dir_chain(0, 1, &fv_b1)];

        let mk_mid_bg = |sa: usize, sb: usize, min_v: &wgpu::TextureView, mout_v: &wgpu::TextureView| {
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mid_bg"),
                layout: &ctx.mid_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: dp_l1.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&cv_l1[sa]) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&cv_l1[sb]) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&fv_f1) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&fv_b1) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(min_v) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(mout_v) },
                    wgpu::BindGroupEntry { binding: 7, resource: cut_flag.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&pv_l1[sa]) },
                    wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&pv_l1[sb]) },
                    wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::Sampler(&samp_lin) },
                ],
            })
        };
        let mid_init_bgs = [mk_mid_bg(0, 1, &fv_m1, &fv_l1_tmp), mk_mid_bg(1, 0, &fv_m1, &fv_l1_tmp)];
        let mid_ref_bgs = [mk_mid_bg(0, 1, &fv_l1_tmp, &fv_m1), mk_mid_bg(1, 0, &fv_l1_tmp, &fv_m1)];
        let mid_ref2_bgs = [mk_mid_bg(0, 1, &fv_m1, &fv_l1_tmp), mk_mid_bg(1, 0, &fv_m1, &fv_l1_tmp)];
        let mid_subpx_bgs = [mk_mid_bg(0, 1, &fv_l1_tmp, &fv_m1), mk_mid_bg(1, 0, &fv_l1_tmp, &fv_m1)];

        let out_nv12 = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("out_nv12"),
            size: aligned_size(out_nv12_bytes),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let stg_nv12 = dev.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stg_nv12"),
            size: aligned_size(out_nv12_bytes),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let wp_buf = mk_uniform("wp_buf", bytemuck::bytes_of(&WarpParams::zeroed()));

        let mk_warp_bg = |sa: usize, sb: usize, hs: usize| {
            let hc = 1 - hs;
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("warp_bg"),
                layout: &ctx.warp_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wp_buf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&y_views[sa]) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&y_views[sb]) },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&uv_views[sa]) },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&uv_views[sb]) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(&samp_lin) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&fv_f1) },
                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&fv_b1) },
                    wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&fv_m1) },
                    wgpu::BindGroupEntry { binding: 9, resource: cut_flag.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 10, resource: wgpu::BindingResource::TextureView(&hv_y[hs]) },
                    wgpu::BindGroupEntry { binding: 11, resource: wgpu::BindingResource::TextureView(&hv_uv[hs]) },
                    wgpu::BindGroupEntry { binding: 12, resource: wgpu::BindingResource::TextureView(&hv_y[hc]) },
                    wgpu::BindGroupEntry { binding: 13, resource: wgpu::BindingResource::TextureView(&hv_uv[hc]) },
                    wgpu::BindGroupEntry { binding: 14, resource: wgpu::BindingResource::TextureView(&hi_y_view) },
                    wgpu::BindGroupEntry { binding: 15, resource: out_nv12.as_entire_binding() },
                ],
            })
        };
        let warp_bgs = [
            [mk_warp_bg(0, 1, 0), mk_warp_bg(0, 1, 1)],
            [mk_warp_bg(1, 0, 0), mk_warp_bg(1, 0, 1)],
        ];

        let rp_buf = mk_uniform(
            "rcas_params",
            bytemuck::bytes_of(&RcasParams {
                ow: ow as u32,
                oh: oh as u32,
                total_y_u32: (ow * oh).div_ceil(4) as u32,
                sharpness: sharpness.clamp(0.0, 1.0),
            }),
        );
        let rcas_bg = dev.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rcas_bg"),
            layout: &ctx.rcas_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: rp_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hi_y_view) },
                wgpu::BindGroupEntry { binding: 2, resource: out_nv12.as_entire_binding() },
            ],
        });

        let (ts_query, ts_resolve, ts_stg) = if ctx.has_timestamps {
            let qs = dev.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("v25_ts_queries"),
                ty: wgpu::QueryType::Timestamp,
                count: 10,
            });
            let res = dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("v25_ts_resolve"),
                size: 80,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let stg = dev.create_buffer(&wgpu::BufferDescriptor {
                label: Some("v25_ts_stg"),
                size: 80,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (Some(qs), Some(res), Some(stg))
        } else {
            (None, None, None)
        };

        let mut keep_textures = Vec::with_capacity(24);
        keep_textures.extend(pyr_l1);
        keep_textures.extend(pyr_l2);
        keep_textures.extend(pyr_l3);
        keep_textures.extend(cen_l1);
        keep_textures.extend(cen_l2);
        keep_textures.extend(cen_l3);
        keep_textures.extend(hist_y);
        keep_textures.extend(hist_uv);
        keep_textures.extend([
            flow_l3,
            flow_l3_tmp,
            flow_l2_a,
            flow_l2_b,
            flow_l1_tmp,
            flow_f1,
            flow_b1,
            flow_m1,
            hi_y,
        ]);

        let keep_buffers = vec![dp1, dp2, dp3, cp_buf, dp_l3, dp_l2, dp_l1, cut_flag, rp_buf];

        Self {
            ctx,
            sw,
            sh,
            ow,
            oh,
            upscale,
            sharpness: sharpness.clamp(0.0, 1.0),
            y_bytes,
            out_nv12_bytes,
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
            slots_y,
            slots_uv,
            prep_bgs,
            cut_bgs,
            dir_chains_f,
            dir_chains_b,
            mid_init_bgs,
            mid_ref_bgs,
            mid_ref2_bgs,
            mid_subpx_bgs,
            wp_buf,
            warp_bgs,
            rcas_bg,
            out_nv12,
            stg_nv12,
            ts_query,
            ts_resolve,
            ts_stg,
            ts_prep_pending: false,
            ts_flow_pending: false,
            stats: GpuPassTimings::default(),
            prev_slot: 0,
            hist_slot: 0,
            hist_valid: false,
            _keep_sampler: samp_lin,
            _keep_textures: keep_textures,
            _keep_buffers: keep_buffers,
        }
    }

    fn ts_writes(&self, begin: u32, end: u32) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        self.ts_query.as_ref().map(|qs| wgpu::ComputePassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(begin),
            end_of_pass_write_index: Some(end),
        })
    }

    fn upload_and_prepare_slot(&mut self, slot: usize, f: &Frame) {
        let sw = self.sw as u32;
        let sh = self.sh as u32;
        self.ctx.queue.write_texture(
            self.slots_y[slot].as_image_copy(),
            &f.data[..self.y_bytes],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(sw),
                rows_per_image: Some(sh),
            },
            wgpu::Extent3d { width: sw, height: sh, depth_or_array_layers: 1 },
        );
        self.ctx.queue.write_texture(
            self.slots_uv[slot].as_image_copy(),
            &f.data[self.y_bytes..],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.w1 * 2),
                rows_per_image: Some(self.h1),
            },
            wgpu::Extent3d { width: self.w1, height: self.h1, depth_or_array_layers: 1 },
        );

        let bgs = &self.prep_bgs[slot];
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("v25_prep_enc") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("v25_prep_pass"),
                timestamp_writes: self.ts_writes(0, 1),
            });
            pass.set_pipeline(&self.ctx.down2_pyr_pipe);
            pass.set_bind_group(0, &bgs.down_l1, &[]);
            pass.dispatch_workgroups(self.w1.div_ceil(8), self.h1.div_ceil(8), 1);

            pass.set_bind_group(0, &bgs.down_l2, &[]);
            pass.dispatch_workgroups(self.w2.div_ceil(8), self.h2.div_ceil(8), 1);

            pass.set_bind_group(0, &bgs.down_l3, &[]);
            pass.dispatch_workgroups(self.w3.div_ceil(8), self.h3.div_ceil(8), 1);

            pass.set_pipeline(&self.ctx.census_3x3_pipe);
            pass.set_bind_group(0, &bgs.cen_l1, &[]);
            pass.dispatch_workgroups(self.w1.div_ceil(32), self.h1.div_ceil(8), 1);

            pass.set_bind_group(0, &bgs.cen_l2, &[]);
            pass.dispatch_workgroups(self.w2.div_ceil(32), self.h2.div_ceil(8), 1);

            pass.set_bind_group(0, &bgs.cen_l3, &[]);
            pass.dispatch_workgroups(self.w3.div_ceil(32), self.h3.div_ceil(8), 1);
        }
        self.ctx.queue.submit(Some(enc.finish()));
        self.ts_prep_pending = self.ts_query.is_some();
    }

    pub fn upload_prev(&mut self, f: &Frame) {
        self.prev_slot = 0;
        self.hist_slot = 0;
        self.hist_valid = false;
        self.upload_and_prepare_slot(0, f);
    }

    pub fn upload_next(&mut self, f: &Frame) {
        let next_slot = 1 - self.prev_slot;
        self.upload_and_prepare_slot(next_slot, f);
    }

    pub fn advance(&mut self) {
        self.prev_slot = 1 - self.prev_slot;
    }

    fn dispatch_dir(&self, pass: &mut wgpu::ComputePass<'_>, c: &DirFlowChain) {
        pass.set_pipeline(&self.ctx.coarse_l3_pipe);
        pass.set_bind_group(0, &c.bg_l3, &[]);
        pass.dispatch_workgroups(self.bw3 * self.bh3, 1, 1);

        pass.set_pipeline(&self.ctx.refine_jacobi_pipe);
        pass.set_bind_group(0, &c.bg_l3_j1, &[]);
        pass.dispatch_workgroups(self.bw3.div_ceil(8), self.bh3.div_ceil(8), 1);
        pass.set_bind_group(0, &c.bg_l3_j2, &[]);
        pass.dispatch_workgroups(self.bw3.div_ceil(8), self.bh3.div_ceil(8), 1);

        pass.set_pipeline(&self.ctx.refine_up_pipe);
        pass.set_bind_group(0, &c.bg_l2_up, &[]);
        pass.dispatch_workgroups(self.bw2.div_ceil(8), self.bh2.div_ceil(8), 1);

        pass.set_pipeline(&self.ctx.refine_jacobi_pipe);
        pass.set_bind_group(0, &c.bg_l2_j1, &[]);
        pass.dispatch_workgroups(self.bw2.div_ceil(8), self.bh2.div_ceil(8), 1);
        pass.set_bind_group(0, &c.bg_l2_j2, &[]);
        pass.dispatch_workgroups(self.bw2.div_ceil(8), self.bh2.div_ceil(8), 1);

        pass.set_pipeline(&self.ctx.refine_up_pipe);
        pass.set_bind_group(0, &c.bg_l1_up, &[]);
        pass.dispatch_workgroups(self.bw1.div_ceil(8), self.bh1.div_ceil(8), 1);

        pass.set_pipeline(&self.ctx.refine_jacobi_pipe);
        pass.set_bind_group(0, &c.bg_l1_j1, &[]);
        pass.dispatch_workgroups(self.bw1.div_ceil(8), self.bh1.div_ceil(8), 1);
    }

    pub fn estimate(&mut self) {
        let s = self.prev_slot;

        // Submission 1: Hard Scene-Cut Gate + Forward Flow F_0to1 (L3 -> L2 -> L1)
        let mut enc_f = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("v25_flow_fwd_enc") });
        {
            let mut pass = enc_f.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("v25_flow_fwd_pass"),
                timestamp_writes: self.ts_writes(2, 3),
            });
            pass.set_pipeline(&self.ctx.scene_cut_pipe);
            pass.set_bind_group(0, &self.cut_bgs[s], &[]);
            pass.dispatch_workgroups(1, 1, 1);

            self.dispatch_dir(&mut pass, &self.dir_chains_f[s]);
        }
        self.ctx.queue.submit(Some(enc_f.finish()));

        // Submission 2: Backward Flow F_1to0 + Midpoint L1 Alignment
        let mut enc_b = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("v25_flow_bwd_enc") });
        {
            let mut pass = enc_b.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("v25_flow_bwd_pass"),
                timestamp_writes: self.ts_writes(4, 5),
            });
            self.dispatch_dir(&mut pass, &self.dir_chains_b[s]);

            let wg1x = self.bw1.div_ceil(8);
            let wg1y = self.bh1.div_ceil(8);
            pass.set_pipeline(&self.ctx.mid_init_pipe);
            pass.set_bind_group(0, &self.mid_init_bgs[s], &[]);
            pass.dispatch_workgroups(wg1x, wg1y, 1);

            pass.set_pipeline(&self.ctx.mid_refine_pipe);
            pass.set_bind_group(0, &self.mid_ref_bgs[s], &[]);
            pass.dispatch_workgroups(wg1x, wg1y, 1);
            pass.set_bind_group(0, &self.mid_ref2_bgs[s], &[]);
            pass.dispatch_workgroups(wg1x, wg1y, 1);

            pass.set_pipeline(&self.ctx.subpixel_mid_pipe);
            pass.set_bind_group(0, &self.mid_subpx_bgs[s], &[]);
            pass.dispatch_workgroups(wg1x, wg1y, 1);
        }
        self.ctx.queue.submit(Some(enc_b.finish()));
        self.ts_flow_pending = self.ts_query.is_some();
    }

    fn write_warp_params(&self, t: f32, dt_hist: f32, is_pass_b: bool, write_hi_y: bool) {
        let uv_byte_off = (self.ow * self.oh) as u32;
        let total_nv12_u32 = self.out_nv12_bytes.div_ceil(4) as u32;
        let wp = WarpParams {
            sw: self.sw as u32,
            sh: self.sh as u32,
            ow: self.ow as u32,
            oh: self.oh as u32,
            bw1: self.bw1,
            bh1: self.bh1,
            t_val: t,
            dt_hist,
            mode: self.upscale.as_u32(),
            is_pass_b: u32::from(is_pass_b),
            hist_valid: u32::from(self.hist_valid),
            sharpness: self.sharpness,
            scale_x: self.sw as f32 / self.ow as f32,
            scale_y: self.sh as f32 / self.oh as f32,
            inv_sw: 1.0 / self.sw as f32,
            inv_sh: 1.0 / self.sh as f32,
            inv_scw: 1.0 / self.w1 as f32,
            inv_sch: 1.0 / self.h1 as f32,
            inv_ow: 1.0 / self.ow as f32,
            inv_oh: 1.0 / self.oh as f32,
            uv_byte_off,
            total_nv12_u32,
            write_hi_y: u32::from(write_hi_y),
            _pad0: 0,
        };
        self.ctx.queue.write_buffer(&self.wp_buf, 0, bytemuck::bytes_of(&wp));
    }

    fn dispatch_and_readback(&mut self, t: f32, dt_hist: f32, is_pass_b: bool, out: &mut Frame) {
        let run_rcas = self.upscale == UpscaleMode::Fsr1 && self.sharpness > 0.0;
        self.write_warp_params(t, dt_hist, is_pass_b, run_rcas);

        let slot = self.prev_slot;
        let hslot = self.hist_slot;
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("v25_synth_enc") });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("v25_warp_pass"),
                timestamp_writes: self.ts_writes(6, 7),
            });
            if self.ow.is_multiple_of(4) && self.ow >= self.sw && self.oh >= self.sh {
                let qw = (self.ow as u32 / 2).div_ceil(8);
                let qh = (self.oh as u32 / 2).div_ceil(8);
                let pipe = match self.upscale {
                    UpscaleMode::None => &self.ctx.warp_none_pipe,
                    UpscaleMode::Sgsr => &self.ctx.warp_sgsr_pipe,
                    UpscaleMode::Fsr1 => &self.ctx.warp_fsr1_pipe,
                    UpscaleMode::Tsr => &self.ctx.warp_tsr_pipe,
                };
                pass.set_pipeline(pipe);
                pass.set_bind_group(0, &self.warp_bgs[slot][hslot], &[]);
                pass.dispatch_workgroups(qw, qh, 1);
            } else if self.ow.is_multiple_of(4) && self.upscale == UpscaleMode::None {
                let qw = (self.ow as u32 / 2).div_ceil(8);
                let qh = (self.oh as u32 / 2).div_ceil(8);
                pass.set_pipeline(&self.ctx.warp_none_pipe);
                pass.set_bind_group(0, &self.warp_bgs[slot][hslot], &[]);
                pass.dispatch_workgroups(qw, qh, 1);
            } else {
                let total_u32 = self.out_nv12_bytes.div_ceil(4) as u32;
                pass.set_pipeline(&self.ctx.warp_linear_pipe);
                pass.set_bind_group(0, &self.warp_bgs[slot][hslot], &[]);
                pass.dispatch_workgroups(total_u32.div_ceil(64), 1, 1);
            }
        }
        if run_rcas {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("v25_rcas_pass"),
                timestamp_writes: self.ts_writes(8, 9),
            });
            if self.ow.is_multiple_of(4) {
                pass.set_pipeline(&self.ctx.rcas_aligned_pipe);
                pass.set_bind_group(0, &self.rcas_bg, &[]);
                pass.dispatch_workgroups((self.ow as u32).div_ceil(32), (self.oh as u32).div_ceil(8), 1);
            } else {
                let total_y_u32 = (self.ow * self.oh).div_ceil(4) as u32;
                pass.set_pipeline(&self.ctx.rcas_linear_pipe);
                pass.set_bind_group(0, &self.rcas_bg, &[]);
                pass.dispatch_workgroups(total_y_u32.div_ceil(64), 1, 1);
            }
        }
        enc.copy_buffer_to_buffer(
            &self.out_nv12,
            0,
            &self.stg_nv12,
            0,
            aligned_size(self.out_nv12_bytes),
        );

        let record_ts = self.ts_query.is_some();
        if let (Some(qs), Some(res), Some(stg)) = (&self.ts_query, &self.ts_resolve, &self.ts_stg) {
            enc.resolve_query_set(qs, 0..10, res, 0);
            enc.copy_buffer_to_buffer(res, 0, stg, 0, 80);
        }

        let idx = self.ctx.queue.submit(Some(enc.finish()));
        let slice = self.stg_nv12.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        let ts_slice = self.ts_stg.as_ref().map(|b| {
            let s = b.slice(..);
            s.map_async(wgpu::MapMode::Read, |_| {});
            s
        });

        let _ = self.ctx.device.poll(wgpu::PollType::Wait {
            submission_index: Some(idx),
            timeout: None,
        });

        out.w = self.ow;
        out.h = self.oh;
        if out.data.len() != self.out_nv12_bytes {
            out.data.resize(self.out_nv12_bytes, 0);
        }
        {
            let mapped = slice.get_mapped_range().unwrap();
            out.data.copy_from_slice(&mapped[..self.out_nv12_bytes]);
        }
        self.stg_nv12.unmap();

        if record_ts {
            if let (Some(ts_s), Some(stg)) = (ts_slice, &self.ts_stg) {
                let raw = ts_s.get_mapped_range().unwrap();
                let ticks: &[u64] = bytemuck::cast_slice(&raw);
                let to_ms = |a: u64, b: u64| -> f64 {
                    if b > a {
                        (b - a) as f64 * self.ctx.timestamp_period_ns as f64 * 1e-6
                    } else {
                        0.0
                    }
                };
                if self.ts_prep_pending {
                    let p = to_ms(ticks[0], ticks[1]);
                    self.stats.prep_ms += p;
                    self.stats.prep_samples += 1;
                    self.stats.max_single_pass_ms = self.stats.max_single_pass_ms.max(p);
                    self.ts_prep_pending = false;
                }
                if self.ts_flow_pending {
                    let ff = to_ms(ticks[2], ticks[3]);
                    let fb = to_ms(ticks[4], ticks[5]);
                    self.stats.flow_fwd_ms += ff;
                    self.stats.flow_bwd_ms += fb;
                    self.stats.max_single_pass_ms = self.stats.max_single_pass_ms.max(ff).max(fb);
                    self.ts_flow_pending = false;
                }
                let wm = to_ms(ticks[6], ticks[7]);
                if is_pass_b {
                    self.stats.warp_b_ms += wm;
                    self.stats.warp_b_samples += 1;
                } else {
                    self.stats.warp_a_ms += wm;
                    self.stats.warp_a_samples += 1;
                }
                self.stats.max_single_pass_ms = self.stats.max_single_pass_ms.max(wm);
                if run_rcas {
                    let rm = to_ms(ticks[8], ticks[9]);
                    self.stats.rcas_ms += rm;
                    self.stats.max_single_pass_ms = self.stats.max_single_pass_ms.max(rm);
                }
                self.stats.samples += 1;
                drop(raw);
                stg.unmap();
            }
        }

        if self.upscale == UpscaleMode::Tsr {
            self.hist_slot = 1 - self.hist_slot;
            self.hist_valid = true;
        }
    }

    /// Pass A: Synthesizes interpolated (and optionally upscaled/TSR-accumulated) frame at `t` (`0 < t < 1`).
    pub fn interpolate_at_into(&mut self, t: f32, dt_hist: f32, out: &mut Frame) {
        self.dispatch_and_readback(t, dt_hist, false, out);
    }

    /// Pass B: Synthesizes original frame (`t = 0.0` for `prev_slot` or `t = 1.0` for `next_slot` with TSR history reprojection).
    pub fn synthesize_original_into(&mut self, use_next_slot: bool, dt_hist: f32, out: &mut Frame) {
        let t = if use_next_slot { 1.0 } else { 0.0 };
        self.dispatch_and_readback(t, dt_hist, true, out);
    }

    /// Marks static frame pair in TSR mode so history stays valid without running flow.
    pub fn notify_static_cut_reset(&mut self) {
        if self.upscale == UpscaleMode::Tsr {
            self.hist_valid = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portable_wgsl_sources_expand_cleanly_f16_and_f32() {
        let srcs = portable_wgsl_sources();
        assert_eq!(srcs.len(), 7);
        for (name, body) in srcs {
            let s16 = build_shader_source(body, true, "r16float", "rg16float", "r8unorm", "rg8unorm");
            let s32 = build_shader_source(body, false, "r32float", "rgba16float", "r32float", "rgba16float");
            assert!(s16.contains("enable f16;"), "{name} missing f16 enable");
            assert!(s32.contains("alias flt = f32;"), "{name} missing f32 alias");
            assert!(!s16.contains("__PYR_FMT__") && !s32.contains("__FLOW_FMT__"));
            assert!(!s16.contains("__HIST_Y_FMT__") && !s32.contains("__HIST_UV_FMT__"));
        }
    }
}
