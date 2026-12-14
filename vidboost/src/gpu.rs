//! Vulkan/Metal GPU compute optical flow, interpolation, and spatial upscaling engine (v2.0):
//!   1. Native NV12 ping-pong textures (`R8Unorm` Y + `Rg8Unorm` UV), zero per-frame allocations
//!   2. 4-level Luma-only pyramid (`1/1 -> 1/2 -> 1/4 -> 1/8`) computed only for incoming frame slot
//!   3. Hard Scene-Cut Gate on 1/8 Luma level (MAD + 16-bin Luma histogram diff)
//!   4. 5x5 24-bit Census Transform (`R32Uint`) with workgroup-tiled loads + `countOneBits` Hamming cost
//!   5. Coarse-to-fine Bidirectional Flow (`F_0to1`, `F_1to0`) solved up to 1/2 resolution (`L1`)
//!      with parabolic sub-pixel polish, stored in `Rg16Float` (or `Rgba16Float` fallback)
//!   6. Split GPU command submissions (<= ~4 ms each) to prevent desktop compositor starvation / OS freeze
//!   7. Fused Warp + Joint-Bilateral Flow Upsample + Forward-Backward Occlusion Mask + 4x4 Static HUD Lock
//!      + optional FSR 1.0 EASU & CAS sharpening writing directly into a packed NV12 output buffer

use crate::interp::{nv12_size, Frame};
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
    upscale: u32,
    scale_x: f32,
    scale_y: f32,
    inv_sw: f32,
    inv_sh: f32,
    inv_scw: f32,
    inv_sch: f32,
    uv_byte_off: u32,
    total_nv12_u32: u32,
}

fn build_shader_source(body: &str, use_f16: bool, pyr_fmt: &str, flow_fmt: &str) -> String {
    let mut s = String::with_capacity(body.len() + 256);
    if use_f16 {
        s.push_str("enable f16;\nalias flt = f16;\nalias vec2f = vec2<f16>;\nalias vec4f = vec4<f16>;\n");
    } else {
        s.push_str("alias flt = f32;\nalias vec2f = vec2<f32>;\nalias vec4f = vec4<f32>;\n");
    }
    let replaced = body
        .replace("__PYR_FMT__", pyr_fmt)
        .replace("__FLOW_FMT__", flow_fmt);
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

@compute @workgroup_size(16, 8, 1)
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

var<workgroup> sh_y: array<f32, 660>;

// Packs 4 horizontal 3x3 (8-bit) Census codes into a single R32Uint texel (64x8 pixels per workgroup)
@compute @workgroup_size(16, 8, 1)
fn census_3x3_packed(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid2: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let base_x = i32(wid.x * 64u);
    let base_y = i32(wid.y * 8u);
    let wi = i32(dp.dw);
    let hi = i32(dp.dh);

    for (var k: u32 = lid; k < 660u; k = k + 128u) {
        let sx = i32(k % 66u);
        let sy = i32(k / 66u);
        let gx = clamp(base_x - 1 + sx, 0, wi - 1);
        let gy = clamp(base_y - 1 + sy, 0, hi - 1);
        sh_y[k] = textureLoad(src_tex, vec2<i32>(gx, gy), 0).r;
    }
    workgroupBarrier();

    let gx4 = wid.x * 16u + lid2.x;
    let y = wid.y * 8u + lid2.y;
    let pw = (dp.dw + 3u) >> 2u;
    if (gx4 >= pw || y >= dp.dh) { return; }

    let cy = lid2.y + 1u;
    let r_m = (cy - 1u) * 66u;
    let r_0 = cy * 66u;
    let r_p = (cy + 1u) * 66u;
    let dz = 1.0 / 255.0;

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

fn reg_cost(ham: u32, v: vec2<i32>, med: vec2<i32>) -> u32 {
    if (ham == 0xffffffffu) { return 0xffffffffu; }
    let sm = p.lambda * u32(abs(v.x - med.x) + abs(v.y - med.y));
    return ham + sm;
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

    var best_cost: u32 = 0xffffffffu;
    var best_vx: i32 = 0;
    var best_vy: i32 = 0;

    if (lid == 0u) {
        best_cost = hamming_4x4(&a_blk, bx, by, 0, 0);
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
        textureStore(flow_out, vec2<i32>(bxi, byi), vec4<f32>(f32(fvx), f32(fvy), 0.0, 1.0));
    }
}

@compute @workgroup_size(16, 8, 1)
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
        let c = reg_cost(hamming_4x4(&a_blk, bx, by, cand.x, cand.y), cand, med);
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
        let c = reg_cost(hamming_4x4(&a_blk, bx, by, v.x, v.y), v, med);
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
        let c = reg_cost(hamming_4x4(&a_blk, bx, by, v.x, v.y), v, med);
        if (c < best_cost) {
            best_cost = c;
            best = v;
        }
    }
    textureStore(flow_out, vec2<i32>(i32(bi), i32(bj)), vec4<f32>(f32(best.x), f32(best.y), 0.0, 1.0));
}

@compute @workgroup_size(16, 8, 1)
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
    var best_cost = reg_cost(hamming_4x4(&a_blk, bx, by, c0.x, c0.y), c0, med);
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
        let c = reg_cost(hamming_4x4(&a_blk, bx, by, cand.x, cand.y), cand, med);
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
        let c = reg_cost(hamming_4x4(&a_blk, bx, by, v.x, v.y), v, med);
        if (c < best_cost) {
            best_cost = c;
            best = v;
        }
    }
    textureStore(flow_out, vec2<i32>(bxi, byi), vec4<f32>(f32(best.x), f32(best.y), 0.0, 1.0));
}

@compute @workgroup_size(16, 8, 1)
fn subpixel_l1(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bi = gid.x;
    let bj = gid.y;
    if (bi >= p.bw || bj >= p.bh) { return; }
    let bxi = i32(bi);
    let byi = i32(bj);
    if (cut_flag[0] != 0u) {
        textureStore(flow_out, vec2<i32>(bxi, byi), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let v = load_flow_i(bxi, byi);
    if (v.x == 0 && v.y == 0) {
        textureStore(flow_out, vec2<i32>(bxi, byi), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        return;
    }

    let bx = bxi * 4;
    let by = byi * 4;
    var a_blk = load_cen_a_4x4(bx, by);

    let c0 = hamming_4x4(&a_blk, bx, by, v.x, v.y);
    if (c0 == 0xffffffffu) {
        textureStore(flow_out, vec2<i32>(bxi, byi), vec4<f32>(f32(v.x), f32(v.y), 0.0, 1.0));
        return;
    }

    let cl = hamming_4x4(&a_blk, bx, by, v.x - 1, v.y);
    let cr = hamming_4x4(&a_blk, bx, by, v.x + 1, v.y);
    let cu = hamming_4x4(&a_blk, bx, by, v.x, v.y - 1);
    let cd = hamming_4x4(&a_blk, bx, by, v.x, v.y + 1);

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
    textureStore(
        flow_out,
        vec2<i32>(bxi, byi),
        vec4<f32>(f32(v.x) + dx, f32(v.y) + dy, 0.0, 1.0)
    );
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
    return s;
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

@compute @workgroup_size(16, 8, 1)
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

    var cands = array<vec2<i32>, 13>(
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
    );
    var best = vec2<i32>(0, 0);
    var best_cost: u32 = 0xffffffffu;
    for (var k: u32 = 0u; k < 13u; k = k + 1u) {
        let cand = cands[k];
        var dup = false;
        for (var m: u32 = 0u; m < k; m = m + 1u) {
            if (all(cand == cands[m])) { dup = true; break; }
        }
        if (dup) { continue; }
        let s = sym_hamming_4x4(bx, by, cand.x, cand.y);
        if (s < best_cost) {
            best_cost = s;
            best = cand;
        }
    }
    textureStore(mid_out, vec2<i32>(bxi, byi), vec4<f32>(f32(best.x), f32(best.y), 0.0, 1.0));
}

@compute @workgroup_size(16, 8, 1)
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

@compute @workgroup_size(16, 8, 1)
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
    upscale: u32,
    scale_x: f32,
    scale_y: f32,
    inv_sw: f32,
    inv_sh: f32,
    inv_scw: f32,
    inv_sch: f32,
    uv_byte_off: u32,
    total_nv12_u32: u32,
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
@group(0) @binding(10) var<storage, read_write> out_nv12: array<u32>;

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
    // Test inner 2x2 first for immediate early-exit on moving areas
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
    // Only force HUD lock when the static 4x4 patch actually contains edge/UI detail
    return (max_y - min_y) > eps;
}

struct QuadFlow {
    vm00: vec2f, vm10: vec2f, vm01: vec2f, vm11: vec2f,
    w00: flt, w10: flt, w01: flt, w11: flt,
    occ_wt_b: flt,
    hud_lock: bool,
    uniform_flow: bool,
};

fn gather_quad_flow(px: f32, py: f32) -> QuadFlow {
    var q: QuadFlow;
    let t = flt(wp.t_val);
    if (is_static_4x4(px, py)) {
        q.hud_lock = true;
        q.uniform_flow = true;
        q.occ_wt_b = t;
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
    q.occ_wt_b = t;
    if (!q.uniform_flow) {
        let vm = (q.vm00 + q.vm10 + q.vm01 + q.vm11) * flt(0.25);
        let omt = one - t;
        let p0x = px - f32(t * vm.x);
        let p0y = py - f32(t * vm.y);
        let p1x = px + f32(omt * vm.x);
        let p1y = py + f32(omt * vm.y);

        let f_at_0 = sample_flow_f_l0(p0x, p0y);
        let b_at_f = sample_flow_b_l0(p0x + f32(f_at_0.x), p0y + f32(f_at_0.y));
        let err_0 = length(vec2<f32>(f_at_0 + b_at_f));

        let b_at_1 = sample_flow_b_l0(p1x, p1y);
        let f_at_b = sample_flow_f_l0(p1x + f32(b_at_1.x), p1y + f32(b_at_1.y));
        let err_1 = length(vec2<f32>(b_at_1 + f_at_b));

        let occ_thresh = 3.5 + 0.15 * length(vec2<f32>(vm));
        if (err_0 > occ_thresh && err_1 <= occ_thresh) {
            q.occ_wt_b = flt(0.0);
        } else if (err_1 > occ_thresh && err_0 <= occ_thresh) {
            q.occ_wt_b = flt(1.0);
        } else if (err_0 > occ_thresh && err_1 > occ_thresh) {
            if (err_0 > err_1 + 1.5) {
                q.occ_wt_b = flt(0.0);
            } else if (err_1 > err_0 + 1.5) {
                q.occ_wt_b = flt(1.0);
            }
        }
    }
    return q;
}

struct FlowEval {
    v: vec2f,
    wt_b: flt,
    hud: bool,
};

fn eval_pixel_flow(q: QuadFlow, px: f32, py: f32) -> FlowEval {
    var out: FlowEval;
    let t = flt(wp.t_val);
    let omt = flt(1.0) - t;
    if (q.hud_lock) {
        out.v = vec2f(flt(0.0), flt(0.0));
        out.wt_b = t;
        out.hud = true;
        return out;
    }

    var v: vec2f;
    if (q.uniform_flow) {
        v = q.vm00;
    } else {
        var vacc = vec2f(flt(0.0), flt(0.0));
        var wsum = flt(0.0);
        let reg = flt(0.0008);

        var cands_v = array<vec2f, 4>(q.vm00, q.vm10, q.vm01, q.vm11);
        var cands_w = array<flt, 4>(q.w00, q.w10, q.w01, q.w11);
        for (var k: u32 = 0u; k < 4u; k = k + 1u) {
            let cv = cands_v[k];
            let ya = sample_y0(px - f32(t * cv.x), py - f32(t * cv.y));
            let yb = sample_y1(px + f32(omt * cv.x), py + f32(omt * cv.y));
            let d = ya - yb;
            let w = cands_w[k] * (reg / (reg + d * d));
            vacc = vacc + cv * w;
            wsum = wsum + w;
        }
        v = select(q.vm00, vacc / wsum, wsum > flt(1e-4));
    }

    // Thin 1-2px static HUD glyph lock: require local spatial edge at (xi, yi) so moving objects over flat backgrounds are never erased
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
                    out.hud = true;
                    return out;
                }
            }
        }
    }

    out.v = v;
    out.wt_b = q.occ_wt_b;
    out.hud = false;
    return out;
}

// FSR 1.0 EASU 12-tap elliptical Lanczos2 directional upscale on Luma
fn easu_tap(off_x: f32, off_y: f32, dir: vec2f, len_sq: flt, lob: flt, clp: flt) -> flt {
    let ox = flt(off_x);
    let oy = flt(off_y);
    let rotx = ox * dir.x + oy * dir.y;
    let roty = -ox * dir.y + oy * dir.x;
    let sx = rotx * len_sq;
    let sy = roty;
    let d2 = min(sx * sx + sy * sy, clp);
    let w_b = flt(0.4) * d2 - flt(1.0);
    let w_a = lob * d2 - flt(1.0);
    let w_b2 = w_b * w_b;
    let w_a2 = w_a * w_a;
    let w = (flt(25.0 / 16.0) * w_b2 - flt(9.0 / 16.0)) * w_a2;
    return w;
}

fn sample_easu_y(is_frame1: bool, px: f32, py: f32) -> flt {
    let fp = floor(vec2<f32>(px, py));
    let pp = vec2<f32>(px, py) - fp;
    let ix = i32(fp.x);
    let iy = i32(fp.y);

    var b: flt; var c: flt;
    var e: flt; var f: flt; var g: flt; var h: flt;
    var i: flt; var j: flt; var k: flt; var l: flt;
    var n: flt; var o: flt;

    if (is_frame1) {
        b = load_y1_i(ix, iy - 1);     c = load_y1_i(ix + 1, iy - 1);
        e = load_y1_i(ix - 1, iy);     f = load_y1_i(ix, iy);     g = load_y1_i(ix + 1, iy);     h = load_y1_i(ix + 2, iy);
        i = load_y1_i(ix - 1, iy + 1); j = load_y1_i(ix, iy + 1); k = load_y1_i(ix + 1, iy + 1); l = load_y1_i(ix + 2, iy + 1);
        n = load_y1_i(ix, iy + 2);     o = load_y1_i(ix + 1, iy + 2);
    } else {
        b = load_y0_i(ix, iy - 1);     c = load_y0_i(ix + 1, iy - 1);
        e = load_y0_i(ix - 1, iy);     f = load_y0_i(ix, iy);     g = load_y0_i(ix + 1, iy);     h = load_y0_i(ix + 2, iy);
        i = load_y0_i(ix - 1, iy + 1); j = load_y0_i(ix, iy + 1); k = load_y0_i(ix + 1, iy + 1); l = load_y0_i(ix + 2, iy + 1);
        n = load_y0_i(ix, iy + 2);     o = load_y0_i(ix + 1, iy + 2);
    }

    // Local gradient & edge anisotropy across the inner 2x2 neighborhood
    let dx0 = g - e; let dy0 = j - b;
    let dx1 = h - f; let dy1 = k - c;
    let dx2 = k - i; let dy2 = n - f;
    let dx3 = l - j; let dy3 = o - g;

    let fx = flt(pp.x);
    let fy = flt(pp.y);
    let one = flt(1.0);
    let gx = (dx0 * (one - fx) + dx1 * fx) * (one - fy) + (dx2 * (one - fx) + dx3 * fx) * fy;
    let gy = (dy0 * (one - fx) + dy1 * fx) * (one - fy) + (dy2 * (one - fx) + dy3 * fx) * fy;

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
    let stretch = one / max(one + aniso * flt(0.75), flt(1.0));
    let lob = flt(0.5) - flt(0.29) * aniso;
    let clp = flt(1.0) / lob;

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
    return clamp(acc / max(wsum, flt(1e-4)), min4, max4);
}

fn cas_sharpen(c: flt, n: flt, s: flt, w: flt, e: flt) -> flt {
    let min_g = min(c, min(min(n, s), min(w, e)));
    let max_g = max(c, max(max(n, s), max(w, e)));
    let amp = clamp(min(min_g, flt(1.0) - max_g) / max(max_g, flt(1e-4)), flt(0.0), flt(1.0));
    let wt = -flt(sqrt(f32(amp))) * flt(0.14);
    return clamp((c + wt * (n + s + w + e)) / (flt(1.0) + flt(4.0) * wt), flt(0.0), flt(1.0));
}

fn synth_y_with_flow(ev: FlowEval, px: f32, py: f32) -> flt {
    let t = flt(wp.t_val);
    if (cut_flag[0] != 0u) {
        let use1 = wp.t_val > 0.5;
        if (wp.upscale != 0u) {
            return sample_easu_y(use1, px, py);
        }
        return select(sample_y0(px, py), sample_y1(px, py), use1);
    }

    if (ev.hud) {
        if (wp.upscale != 0u) {
            let y0 = sample_easu_y(false, px, py);
            let y1 = sample_easu_y(true, px, py);
            return y0 * (flt(1.0) - t) + y1 * t;
        }
        return sample_y0(px, py) * (flt(1.0) - t) + sample_y1(px, py) * t;
    }

    let omt = flt(1.0) - t;
    let p0x = px - f32(t * ev.v.x);
    let p0y = py - f32(t * ev.v.y);
    let p1x = px + f32(omt * ev.v.x);
    let p1y = py + f32(omt * ev.v.y);

    if (wp.upscale != 0u) {
        var c: flt;
        if (ev.wt_b <= flt(0.01)) {
            c = sample_easu_y(false, p0x, p0y);
        } else if (ev.wt_b >= flt(0.99)) {
            c = sample_easu_y(true, p1x, p1y);
        } else {
            let y0 = sample_easu_y(false, p0x, p0y);
            let y1 = sample_easu_y(true, p1x, p1y);
            c = y0 * (flt(1.0) - ev.wt_b) + y1 * ev.wt_b;
        }
        // In-register 4-tap CAS sharpening using warped bilinear neighbor samples
        let sx = wp.scale_x;
        let sy = wp.scale_y;
        let n = sample_y0(p0x, p0y - sy) * (flt(1.0) - ev.wt_b) + sample_y1(p1x, p1y - sy) * ev.wt_b;
        let s = sample_y0(p0x, p0y + sy) * (flt(1.0) - ev.wt_b) + sample_y1(p1x, p1y + sy) * ev.wt_b;
        let w_s = sample_y0(p0x - sx, p0y) * (flt(1.0) - ev.wt_b) + sample_y1(p1x - sx, p1y) * ev.wt_b;
        let e_s = sample_y0(p0x + sx, p0y) * (flt(1.0) - ev.wt_b) + sample_y1(p1x + sx, p1y) * ev.wt_b;
        return cas_sharpen(c, n, s, w_s, e_s);
    }

    let ya = sample_y0(p0x, p0y);
    let yb = sample_y1(p1x, p1y);
    return ya * (flt(1.0) - ev.wt_b) + yb * ev.wt_b;
}

fn synth_uv_with_flow(ev: FlowEval, sx: f32, sy: f32) -> vec2f {
    let t = flt(wp.t_val);
    if (cut_flag[0] != 0u) {
        return select(sample_uv0(sx, sy), sample_uv1(sx, sy), wp.t_val > 0.5);
    }
    if (ev.hud) {
        return sample_uv0(sx, sy) * (flt(1.0) - t) + sample_uv1(sx, sy) * t;
    }
    let omt = flt(1.0) - t;
    let ua = sample_uv0(sx - f32(t * ev.v.x) * 0.5, sy - f32(t * ev.v.y) * 0.5);
    let ub = sample_uv1(sx + f32(omt * ev.v.x) * 0.5, sy + f32(omt * ev.v.y) * 0.5);
    return ua * (flt(1.0) - ev.wt_b) + ub * ev.wt_b;
}

fn f_to_u8(v: flt) -> u32 {
    return u32(round(clamp(f32(v), 0.0, 1.0) * 255.0));
}

var<workgroup> sh_y0: array<u32, 128>;
var<workgroup> sh_y1: array<u32, 128>;
var<workgroup> sh_uv: array<u32, 128>;

// Fast aligned uber-shader for ow % 4 == 0: 1 thread per 2x2 Y quad + 1 UV pair, coalesced u32 writes
@compute @workgroup_size(16, 8, 1)
fn warp_fused_aligned(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let qx = gid.x;
    let qy = gid.y;
    let q_w = wp.ow >> 1u;
    let q_h = wp.oh >> 1u;
    let in_bounds = (qx < q_w) && (qy < q_h);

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

        let y00 = f_to_u8(synth_y_with_flow(ev00, px0, py0));
        let y10 = f_to_u8(synth_y_with_flow(ev10, px1, py0));
        let y01 = f_to_u8(synth_y_with_flow(ev01, px0, py1));
        let y11 = f_to_u8(synth_y_with_flow(ev11, px1, py1));

        let sx = (f32(qx) + 0.5) * wp.scale_x - 0.5;
        let sy = (f32(qy) + 0.5) * wp.scale_y - 0.5;
        let uv_f = synth_uv_with_flow(ev00, sx, sy);
        let u_b = f_to_u8(uv_f.x);
        let v_b = f_to_u8(uv_f.y);

        p_y0 = y00 | (y10 << 8u);
        p_y1 = y01 | (y11 << 8u);
        p_uv = u_b | (v_b << 8u);
    }

    sh_y0[lid] = p_y0;
    sh_y1[lid] = p_y1;
    sh_uv[lid] = p_uv;
    workgroupBarrier();

    if (in_bounds && ((qx & 1u) == 0u)) {
        let oy0 = qy * 2u;
        let y_u32_stride = wp.ow >> 2u;
        let x_u32 = qx >> 1u;
        let uv_base_u32 = wp.uv_byte_off >> 2u;

        out_nv12[oy0 * y_u32_stride + x_u32] = p_y0 | (sh_y0[lid + 1u] << 16u);
        out_nv12[(oy0 + 1u) * y_u32_stride + x_u32] = p_y1 | (sh_y1[lid + 1u] << 16u);
        out_nv12[uv_base_u32 + qy * y_u32_stride + x_u32] = p_uv | (sh_uv[lid + 1u] << 16u);
    }
}

// Fast spatial upscale + CAS sharpening only (for original frame when ow != sw || oh != sh, ow % 4 == 0)
@compute @workgroup_size(16, 8, 1)
fn upscale_only_aligned(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) lid: u32,
) {
    let qx = gid.x;
    let qy = gid.y;
    let q_w = wp.ow >> 1u;
    let q_h = wp.oh >> 1u;
    let in_bounds = (qx < q_w) && (qy < q_h);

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
        let sx_step = wp.scale_x;
        let sy_step = wp.scale_y;

        let y00 = f_to_u8(cas_sharpen(
            sample_easu_y(false, px0, py0),
            sample_y0(px0, py0 - sy_step), sample_y0(px0, py0 + sy_step),
            sample_y0(px0 - sx_step, py0), sample_y0(px0 + sx_step, py0),
        ));
        let y10 = f_to_u8(cas_sharpen(
            sample_easu_y(false, px1, py0),
            sample_y0(px1, py0 - sy_step), sample_y0(px1, py0 + sy_step),
            sample_y0(px1 - sx_step, py0), sample_y0(px1 + sx_step, py0),
        ));
        let y01 = f_to_u8(cas_sharpen(
            sample_easu_y(false, px0, py1),
            sample_y0(px0, py1 - sy_step), sample_y0(px0, py1 + sy_step),
            sample_y0(px0 - sx_step, py1), sample_y0(px0 + sx_step, py1),
        ));
        let y11 = f_to_u8(cas_sharpen(
            sample_easu_y(false, px1, py1),
            sample_y0(px1, py1 - sy_step), sample_y0(px1, py1 + sy_step),
            sample_y0(px1 - sx_step, py1), sample_y0(px1 + sx_step, py1),
        ));

        let sx = (f32(qx) + 0.5) * wp.scale_x - 0.5;
        let sy = (f32(qy) + 0.5) * wp.scale_y - 0.5;
        let uv_f = sample_uv0(sx, sy);
        p_y0 = y00 | (y10 << 8u);
        p_y1 = y01 | (y11 << 8u);
        p_uv = f_to_u8(uv_f.x) | (f_to_u8(uv_f.y) << 8u);
    }

    sh_y0[lid] = p_y0;
    sh_y1[lid] = p_y1;
    sh_uv[lid] = p_uv;
    workgroupBarrier();

    if (in_bounds && ((qx & 1u) == 0u)) {
        let oy0 = qy * 2u;
        let y_u32_stride = wp.ow >> 2u;
        let x_u32 = qx >> 1u;
        let uv_base_u32 = wp.uv_byte_off >> 2u;

        out_nv12[oy0 * y_u32_stride + x_u32] = p_y0 | (sh_y0[lid + 1u] << 16u);
        out_nv12[(oy0 + 1u) * y_u32_stride + x_u32] = p_y1 | (sh_y1[lid + 1u] << 16u);
        out_nv12[uv_base_u32 + qy * y_u32_stride + x_u32] = p_uv | (sh_uv[lid + 1u] << 16u);
    }
}

fn byte_at(byte_idx: u32) -> u32 {
    if (byte_idx < wp.uv_byte_off) {
        let y = byte_idx / wp.ow;
        let x = byte_idx - y * wp.ow;
        let px = (f32(x) + 0.5) * wp.scale_x - 0.5;
        let py = (f32(y) + 0.5) * wp.scale_y - 0.5;
        let qf = gather_quad_flow(px, py);
        let ev = eval_pixel_flow(qf, px, py);
        return f_to_u8(synth_y_with_flow(ev, px, py));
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
        let uv_f = synth_uv_with_flow(ev, sx, sy);
        return f_to_u8(select(uv_f.x, uv_f.y, is_v));
    }
}

// General fallback for any even width where ow % 4 != 0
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
    out_nv12[idx4] = packed;
}
"#;

pub struct GpuCtx {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter_name: String,
    pub uses_f16: bool,
    pyr_tex_fmt: wgpu::TextureFormat,
    flow_tex_fmt: wgpu::TextureFormat,
    down_bgl: wgpu::BindGroupLayout,
    cen_bgl: wgpu::BindGroupLayout,
    cut_bgl: wgpu::BindGroupLayout,
    dir_bgl: wgpu::BindGroupLayout,
    mid_bgl: wgpu::BindGroupLayout,
    warp_bgl: wgpu::BindGroupLayout,
    down2_pyr_pipe: wgpu::ComputePipeline,
    census_5x5_pipe: wgpu::ComputePipeline,
    scene_cut_pipe: wgpu::ComputePipeline,
    coarse_l3_pipe: wgpu::ComputePipeline,
    refine_up_pipe: wgpu::ComputePipeline,
    refine_jacobi_pipe: wgpu::ComputePipeline,
    mid_init_pipe: wgpu::ComputePipeline,
    mid_refine_pipe: wgpu::ComputePipeline,
    subpixel_mid_pipe: wgpu::ComputePipeline,
    warp_aligned_pipe: wgpu::ComputePipeline,
    upscale_aligned_pipe: wgpu::ComputePipeline,
    warp_linear_pipe: wgpu::ComputePipeline,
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
            return Err(format!("refusing CPU/software adapter ({})", info.name));
        }

        let avail_features = adapter.features();
        let use_f16 = avail_features.contains(wgpu::Features::SHADER_F16);
        let has_tex_adapter = avail_features.contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES);

        let mut required_features = wgpu::Features::empty();
        if use_f16 {
            required_features |= wgpu::Features::SHADER_F16;
        }
        if has_tex_adapter {
            required_features |= wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES;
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

        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("vidboost-v2-gpu"),
            required_features,
            required_limits: limits,
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
        }))
        .map_err(|e| format!("request_device failed: {e:?}"))?;

        let down_src = build_shader_source(SHADER_DOWN_BODY, use_f16, pyr_wgsl_fmt, flow_wgsl_fmt);
        let cen_src = build_shader_source(SHADER_CENSUS_BODY, use_f16, pyr_wgsl_fmt, flow_wgsl_fmt);
        let cut_src = build_shader_source(SHADER_CUT_BODY, use_f16, pyr_wgsl_fmt, flow_wgsl_fmt);
        let flow_src = build_shader_source(SHADER_FLOW_BODY, use_f16, pyr_wgsl_fmt, flow_wgsl_fmt);
        let mid_src = build_shader_source(SHADER_MID_BODY, use_f16, pyr_wgsl_fmt, flow_wgsl_fmt);
        let warp_src = build_shader_source(SHADER_WARP_BODY, use_f16, pyr_wgsl_fmt, flow_wgsl_fmt);

        let down_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("v2-down-shader"),
            source: wgpu::ShaderSource::Wgsl(down_src.into()),
        });
        let cen_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("v2-census-shader"),
            source: wgpu::ShaderSource::Wgsl(cen_src.into()),
        });
        let cut_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("v2-cut-shader"),
            source: wgpu::ShaderSource::Wgsl(cut_src.into()),
        });
        let flow_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("v2-flow-shader"),
            source: wgpu::ShaderSource::Wgsl(flow_src.into()),
        });
        let mid_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("v2-mid-shader"),
            source: wgpu::ShaderSource::Wgsl(mid_src.into()),
        });
        let warp_mod = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("v2-warp-shader"),
            source: wgpu::ShaderSource::Wgsl(warp_src.into()),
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
        let census_5x5_pipe = make_pipe(&cen_pl, &cen_mod, "census_3x3_packed");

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
                bgl_buf(10, wgpu::BufferBindingType::Storage { read_only: false }),
            ],
        });
        let warp_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("warp_pl"),
            bind_group_layouts: &[Some(&warp_bgl)],
            immediate_size: 0,
        });
        let warp_aligned_pipe = make_pipe(&warp_pl, &warp_mod, "warp_fused_aligned");
        let upscale_aligned_pipe = make_pipe(&warp_pl, &warp_mod, "upscale_only_aligned");
        let warp_linear_pipe = make_pipe(&warp_pl, &warp_mod, "warp_fused_linear");

        Ok(Arc::new(Self {
            device,
            queue,
            adapter_name: info.name,
            uses_f16: use_f16,
            pyr_tex_fmt,
            flow_tex_fmt,
            down_bgl,
            cen_bgl,
            cut_bgl,
            dir_bgl,
            mid_bgl,
            warp_bgl,
            down2_pyr_pipe,
            census_5x5_pipe,
            scene_cut_pipe,
            coarse_l3_pipe,
            refine_up_pipe,
            refine_jacobi_pipe,
            mid_init_pipe,
            mid_refine_pipe,
            subpixel_mid_pipe,
            warp_aligned_pipe,
            upscale_aligned_pipe,
            warp_linear_pipe,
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
    bg_l2_up: wgpu::BindGroup,
    bg_l2_j1: wgpu::BindGroup,
    bg_l1_up: wgpu::BindGroup,
    bg_l1_j1: wgpu::BindGroup,
}

pub struct GpuSession {
    ctx: Arc<GpuCtx>,
    sw: usize,
    sh: usize,
    ow: usize,
    oh: usize,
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
    mid_subpx_bgs: [wgpu::BindGroup; 2],
    wp_buf: wgpu::Buffer,
    warp_bgs: [wgpu::BindGroup; 2],
    out_nv12: wgpu::Buffer,
    stg_nv12: wgpu::Buffer,
    prev_slot: usize,
    _keep_sampler: wgpu::Sampler,
    _keep_textures: Vec<wgpu::Texture>,
    _keep_buffers: Vec<wgpu::Buffer>,
}

fn aligned_size(bytes: usize) -> u64 {
    bytes.div_ceil(4).max(1) as u64 * 4
}

impl GpuSession {
    pub fn new(ctx: Arc<GpuCtx>, sw: usize, sh: usize, ow: usize, oh: usize) -> Self {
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
            label: Some("v2_linear_clamp"),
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

        // 4-level Luma pyramid (L1, L2, L3) + 5x5 24-bit Census (L1, L2, L3) per slot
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

        let pv_l1 = [
            pyr_l1[0].create_view(&Default::default()),
            pyr_l1[1].create_view(&Default::default()),
        ];
        let pv_l2 = [
            pyr_l2[0].create_view(&Default::default()),
            pyr_l2[1].create_view(&Default::default()),
        ];
        let pv_l3 = [
            pyr_l3[0].create_view(&Default::default()),
            pyr_l3[1].create_view(&Default::default()),
        ];
        let cv_l1 = [
            cen_l1[0].create_view(&Default::default()),
            cen_l1[1].create_view(&Default::default()),
        ];
        let cv_l2 = [
            cen_l2[0].create_view(&Default::default()),
            cen_l2[1].create_view(&Default::default()),
        ];
        let cv_l3 = [
            cen_l3[0].create_view(&Default::default()),
            cen_l3[1].create_view(&Default::default()),
        ];

        // Flow textures in Rg16Float (or Rgba16Float fallback)
        let flow_l3 = mk_st_tex("flow_l3", bw3, bh3, ctx.flow_tex_fmt);
        let flow_l2_a = mk_st_tex("flow_l2_a", bw2, bh2, ctx.flow_tex_fmt);
        let flow_l2_b = mk_st_tex("flow_l2_b", bw2, bh2, ctx.flow_tex_fmt);
        let flow_l1_tmp = mk_st_tex("flow_l1_tmp", bw1, bh1, ctx.flow_tex_fmt);
        let flow_f1 = mk_st_tex("flow_f1", bw1, bh1, ctx.flow_tex_fmt);
        let flow_b1 = mk_st_tex("flow_b1", bw1, bh1, ctx.flow_tex_fmt);
        let flow_m1 = mk_st_tex("flow_m1", bw1, bh1, ctx.flow_tex_fmt);

        let fv_l3 = flow_l3.create_view(&Default::default());
        let fv_l2_a = flow_l2_a.create_view(&Default::default());
        let fv_l2_b = flow_l2_b.create_view(&Default::default());
        let fv_l1_tmp = flow_l1_tmp.create_view(&Default::default());
        let fv_f1 = flow_f1.create_view(&Default::default());
        let fv_b1 = flow_b1.create_view(&Default::default());
        let fv_m1 = flow_m1.create_view(&Default::default());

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
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(src),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&samp_lin),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(dst_p),
                    },
                ],
            })
        };
        let mk_cen_bg = |u: &wgpu::Buffer, src: &wgpu::TextureView, dst_c: &wgpu::TextureView| {
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cen_bg"),
                layout: &ctx.cen_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(src),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(dst_c),
                    },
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
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: cp_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(va),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(vb),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: cut_flag.as_entire_binding(),
                    },
                ],
            })
        };
        let cut_bgs = [
            mk_cut_bg(&pv_l3[0], &pv_l3[1]),
            mk_cut_bg(&pv_l3[1], &pv_l3[0]),
        ];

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
                lambda: 4,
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
                lambda: 4,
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
                lambda: 4,
            }),
        );

        let mk_dir_bg = |u: &wgpu::Buffer,
                         ca: &wgpu::TextureView,
                         cb: &wgpu::TextureView,
                         pin: &wgpu::TextureView,
                         pout: &wgpu::TextureView| {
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
                        resource: wgpu::BindingResource::TextureView(ca),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(cb),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(pin),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(pout),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: cut_flag.as_entire_binding(),
                    },
                ],
            })
        };

        let mk_dir_chain = |sa: usize, sb: usize, out_flow: &wgpu::TextureView| DirFlowChain {
            bg_l3: mk_dir_bg(&dp_l3, &cv_l3[sa], &cv_l3[sb], &fv_l2_a, &fv_l3),
            bg_l2_up: mk_dir_bg(&dp_l2, &cv_l2[sa], &cv_l2[sb], &fv_l3, &fv_l2_a),
            bg_l2_j1: mk_dir_bg(&dp_l2, &cv_l2[sa], &cv_l2[sb], &fv_l2_a, &fv_l2_b),
            bg_l1_up: mk_dir_bg(&dp_l1, &cv_l1[sa], &cv_l1[sb], &fv_l2_b, &fv_l1_tmp),
            bg_l1_j1: mk_dir_bg(&dp_l1, &cv_l1[sa], &cv_l1[sb], &fv_l1_tmp, out_flow),
        };

        let dir_chains_f = [
            mk_dir_chain(0, 1, &fv_f1),
            mk_dir_chain(1, 0, &fv_f1),
        ];
        let dir_chains_b = [
            mk_dir_chain(1, 0, &fv_b1),
            mk_dir_chain(0, 1, &fv_b1),
        ];

        let mk_mid_bg = |sa: usize, sb: usize, min_v: &wgpu::TextureView, mout_v: &wgpu::TextureView| {
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("mid_bg"),
                layout: &ctx.mid_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: dp_l1.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&cv_l1[sa]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&cv_l1[sb]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&fv_f1),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&fv_b1),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::TextureView(min_v),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(mout_v),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: cut_flag.as_entire_binding(),
                    },
                ],
            })
        };
        let mid_init_bgs = [
            mk_mid_bg(0, 1, &fv_l1_tmp, &fv_m1),
            mk_mid_bg(1, 0, &fv_l1_tmp, &fv_m1),
        ];
        let mid_ref_bgs = [
            mk_mid_bg(0, 1, &fv_m1, &fv_l1_tmp),
            mk_mid_bg(1, 0, &fv_m1, &fv_l1_tmp),
        ];
        let mid_subpx_bgs = [
            mk_mid_bg(0, 1, &fv_l1_tmp, &fv_m1),
            mk_mid_bg(1, 0, &fv_l1_tmp, &fv_m1),
        ];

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

        let mk_warp_bg = |sa: usize, sb: usize| {
            dev.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("warp_bg"),
                layout: &ctx.warp_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wp_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&y_views[sa]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&y_views[sb]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: wgpu::BindingResource::TextureView(&uv_views[sa]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&uv_views[sb]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: wgpu::BindingResource::Sampler(&samp_lin),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: wgpu::BindingResource::TextureView(&fv_f1),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::TextureView(&fv_b1),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: wgpu::BindingResource::TextureView(&fv_m1),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: cut_flag.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: out_nv12.as_entire_binding(),
                    },
                ],
            })
        };
        let warp_bgs = [mk_warp_bg(0, 1), mk_warp_bg(1, 0)];

        let mut keep_textures = Vec::with_capacity(18);
        keep_textures.extend(pyr_l1);
        keep_textures.extend(pyr_l2);
        keep_textures.extend(pyr_l3);
        keep_textures.extend(cen_l1);
        keep_textures.extend(cen_l2);
        keep_textures.extend(cen_l3);
        keep_textures.extend([
            flow_l3,
            flow_l2_a,
            flow_l2_b,
            flow_l1_tmp,
            flow_f1,
            flow_b1,
            flow_m1,
        ]);

        let keep_buffers = vec![dp1, dp2, dp3, cp_buf, dp_l3, dp_l2, dp_l1, cut_flag];

        Self {
            ctx,
            sw,
            sh,
            ow,
            oh,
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
            mid_subpx_bgs,
            wp_buf,
            warp_bgs,
            out_nv12,
            stg_nv12,
            prev_slot: 0,
            _keep_sampler: samp_lin,
            _keep_textures: keep_textures,
            _keep_buffers: keep_buffers,
        }
    }

    fn upload_and_prepare_slot(&self, slot: usize, f: &Frame) {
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
            wgpu::Extent3d {
                width: sw,
                height: sh,
                depth_or_array_layers: 1,
            },
        );
        self.ctx.queue.write_texture(
            self.slots_uv[slot].as_image_copy(),
            &f.data[self.y_bytes..],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.w1 * 2),
                rows_per_image: Some(self.h1),
            },
            wgpu::Extent3d {
                width: self.w1,
                height: self.h1,
                depth_or_array_layers: 1,
            },
        );

        let bgs = &self.prep_bgs[slot];
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("v2_prep_enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("v2_prep_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.ctx.down2_pyr_pipe);
            pass.set_bind_group(0, &bgs.down_l1, &[]);
            pass.dispatch_workgroups(self.w1.div_ceil(16), self.h1.div_ceil(8), 1);

            pass.set_bind_group(0, &bgs.down_l2, &[]);
            pass.dispatch_workgroups(self.w2.div_ceil(16), self.h2.div_ceil(8), 1);

            pass.set_bind_group(0, &bgs.down_l3, &[]);
            pass.dispatch_workgroups(self.w3.div_ceil(16), self.h3.div_ceil(8), 1);

            pass.set_pipeline(&self.ctx.census_5x5_pipe);
            pass.set_bind_group(0, &bgs.cen_l1, &[]);
            pass.dispatch_workgroups(self.w1.div_ceil(64), self.h1.div_ceil(8), 1);

            pass.set_bind_group(0, &bgs.cen_l2, &[]);
            pass.dispatch_workgroups(self.w2.div_ceil(64), self.h2.div_ceil(8), 1);

            pass.set_bind_group(0, &bgs.cen_l3, &[]);
            pass.dispatch_workgroups(self.w3.div_ceil(64), self.h3.div_ceil(8), 1);
        }
        self.ctx.queue.submit(Some(enc.finish()));
    }

    pub fn upload_prev(&mut self, f: &Frame) {
        self.prev_slot = 0;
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

        pass.set_pipeline(&self.ctx.refine_up_pipe);
        pass.set_bind_group(0, &c.bg_l2_up, &[]);
        pass.dispatch_workgroups(self.bw2.div_ceil(16), self.bh2.div_ceil(8), 1);

        pass.set_pipeline(&self.ctx.refine_jacobi_pipe);
        pass.set_bind_group(0, &c.bg_l2_j1, &[]);
        pass.dispatch_workgroups(self.bw2.div_ceil(16), self.bh2.div_ceil(8), 1);

        pass.set_pipeline(&self.ctx.refine_up_pipe);
        pass.set_bind_group(0, &c.bg_l1_up, &[]);
        pass.dispatch_workgroups(self.bw1.div_ceil(16), self.bh1.div_ceil(8), 1);

        pass.set_pipeline(&self.ctx.refine_jacobi_pipe);
        pass.set_bind_group(0, &c.bg_l1_j1, &[]);
        pass.dispatch_workgroups(self.bw1.div_ceil(16), self.bh1.div_ceil(8), 1);
    }

    /// Runs scene-cut gate + coarse-to-fine bidirectional flow up to 1/2 resolution (`L1`).
    /// Split into two separate command buffer submissions (Forward, then Backward) so each
    /// submission stays short (~2-4 ms) and never starves the desktop compositor on UHD 620.
    pub fn estimate(&self) {
        let s = self.prev_slot;

        // Submission 1: Hard Scene-Cut Gate + Forward Flow F_0to1 (L3 -> L2 -> L1)
        let mut enc_f = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("v2_flow_fwd_enc"),
            });
        {
            let mut pass = enc_f.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("v2_flow_fwd_pass"),
                timestamp_writes: None,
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
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("v2_flow_bwd_enc"),
            });
        {
            let mut pass = enc_b.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("v2_flow_bwd_pass"),
                timestamp_writes: None,
            });
            self.dispatch_dir(&mut pass, &self.dir_chains_b[s]);

            let wg1x = self.bw1.div_ceil(16);
            let wg1y = self.bh1.div_ceil(8);
            pass.set_pipeline(&self.ctx.mid_init_pipe);
            pass.set_bind_group(0, &self.mid_init_bgs[s], &[]);
            pass.dispatch_workgroups(wg1x, wg1y, 1);

            pass.set_pipeline(&self.ctx.mid_refine_pipe);
            pass.set_bind_group(0, &self.mid_ref_bgs[s], &[]);
            pass.dispatch_workgroups(wg1x, wg1y, 1);

            pass.set_pipeline(&self.ctx.subpixel_mid_pipe);
            pass.set_bind_group(0, &self.mid_subpx_bgs[s], &[]);
            pass.dispatch_workgroups(wg1x, wg1y, 1);
        }
        self.ctx.queue.submit(Some(enc_b.finish()));
    }

    fn write_warp_params(&self, t: f32) {
        let upscale = u32::from(self.ow > self.sw || self.oh > self.sh);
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
            upscale,
            scale_x: self.sw as f32 / self.ow as f32,
            scale_y: self.sh as f32 / self.oh as f32,
            inv_sw: 1.0 / self.sw as f32,
            inv_sh: 1.0 / self.sh as f32,
            inv_scw: 1.0 / self.w1 as f32,
            inv_sch: 1.0 / self.h1 as f32,
            uv_byte_off,
            total_nv12_u32,
        };
        self.ctx
            .queue
            .write_buffer(&self.wp_buf, 0, bytemuck::bytes_of(&wp));
    }

    fn readback_into(&self, enc: wgpu::CommandEncoder, out: &mut Frame) {
        let idx = self.ctx.queue.submit(Some(enc.finish()));
        let slice = self.stg_nv12.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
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
    }

    /// Fused single-pass Warp + Joint-Bilateral Flow Upsample + Occlusion + HUD Lock + Upscale/CAS
    /// directly into a pre-allocated NV12 `Frame` (zero heap allocations).
    pub fn interpolate_at_into(&self, t: f32, out: &mut Frame) {
        self.write_warp_params(t);
        let slot = self.prev_slot;
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("v2_warp_enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("v2_warp_pass"),
                timestamp_writes: None,
            });
            if self.ow.is_multiple_of(4) {
                let qw = (self.ow as u32 / 2).div_ceil(16);
                let qh = (self.oh as u32 / 2).div_ceil(8);
                pass.set_pipeline(&self.ctx.warp_aligned_pipe);
                pass.set_bind_group(0, &self.warp_bgs[slot], &[]);
                pass.dispatch_workgroups(qw, qh, 1);
            } else {
                let total_u32 = self.out_nv12_bytes.div_ceil(4) as u32;
                pass.set_pipeline(&self.ctx.warp_linear_pipe);
                pass.set_bind_group(0, &self.warp_bgs[slot], &[]);
                pass.dispatch_workgroups(total_u32.div_ceil(64), 1, 1);
            }
        }
        enc.copy_buffer_to_buffer(
            &self.out_nv12,
            0,
            &self.stg_nv12,
            0,
            aligned_size(self.out_nv12_bytes),
        );
        self.readback_into(enc, out);
    }

    /// Spatially upscales the `prev_slot` frame with FSR 1.0 EASU + CAS into `out` (used when `ow > sw || oh > sh`).
    pub fn upscale_prev_into(&self, out: &mut Frame) {
        self.write_warp_params(0.0);
        let slot = self.prev_slot;
        let mut enc = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("v2_upscale_enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("v2_upscale_pass"),
                timestamp_writes: None,
            });
            if self.ow.is_multiple_of(4) {
                let qw = (self.ow as u32 / 2).div_ceil(16);
                let qh = (self.oh as u32 / 2).div_ceil(8);
                pass.set_pipeline(&self.ctx.upscale_aligned_pipe);
                pass.set_bind_group(0, &self.warp_bgs[slot], &[]);
                pass.dispatch_workgroups(qw, qh, 1);
            } else {
                // Fallback via CPU if odd-aligned width with upscale
                let total_u32 = self.out_nv12_bytes.div_ceil(4) as u32;
                pass.set_pipeline(&self.ctx.warp_linear_pipe);
                pass.set_bind_group(0, &self.warp_bgs[slot], &[]);
                pass.dispatch_workgroups(total_u32.div_ceil(64), 1, 1);
            }
        }
        enc.copy_buffer_to_buffer(
            &self.out_nv12,
            0,
            &self.stg_nv12,
            0,
            aligned_size(self.out_nv12_bytes),
        );
        self.readback_into(enc, out);
    }
}
