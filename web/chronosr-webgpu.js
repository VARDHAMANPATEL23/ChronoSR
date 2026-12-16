// ChronoSR v3.0 WebGPU Compute + Zero-Copy WebCodecs Studio Engine
// Runs ChronoSR optical-flow frame generation & SGSR v1 / FSR 1.0 / TSR upscaling
// directly in desktop and mobile browsers using navigator.gpu + VideoEncoder + EBML WebM muxing.

const WGSL_PYR_CENSUS = /* wgsl */ `
struct PrepParams {
  w: u32,
  h: u32,
  dw: u32,
  dh: u32,
};
@group(0) @binding(0) var<uniform> p: PrepParams;
@group(0) @binding(1) var src_rgba: texture_2d<f32>;
@group(0) @binding(2) var dst_y: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8, 1)
fn rgba_to_luma(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.w || gid.y >= p.h) { return; }
  let c = textureLoad(src_rgba, vec2<i32>(i32(gid.x), i32(gid.y)), 0);
  let y = clamp(dot(c.rgb, vec3<f32>(0.299, 0.587, 0.114)), 0.0, 1.0);
  textureStore(dst_y, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(y, c.r, c.g, c.b));
}

@group(0) @binding(0) var<uniform> dp: PrepParams;
@group(0) @binding(1) var src_pyr: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var dst_pyr: texture_storage_2d<rgba8unorm, write>;

@compute @workgroup_size(8, 8, 1)
fn down2_luma(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= dp.dw || gid.y >= dp.dh) { return; }
  let uv = vec2<f32>((f32(gid.x) + 0.5) / f32(dp.dw), (f32(gid.y) + 0.5) / f32(dp.dh));
  let v = textureSampleLevel(src_pyr, samp, uv, 0.0).r;
  textureStore(dst_pyr, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(v, v, v, 1.0));
}

@group(0) @binding(0) var<uniform> cp: PrepParams;
@group(0) @binding(1) var cen_src: texture_2d<f32>;
@group(0) @binding(2) var dst_cen: texture_storage_2d<r32uint, write>;

@compute @workgroup_size(8, 8, 1)
fn census_3x3_packed(@builtin(global_invocation_id) gid: vec3<u32>) {
  let gx4 = gid.x;
  let y = gid.y;
  let pw = (cp.w + 3u) >> 2u;
  if (gx4 >= pw || y >= cp.h) { return; }
  let wi = i32(cp.w) - 1;
  let hi = i32(cp.h) - 1;
  let dz = 2.0 / 255.0;
  var packed: u32 = 0u;
  for (var k: u32 = 0u; k < 4u; k = k + 1u) {
    let x = i32(gx4 * 4u + k);
    if (x > wi) { break; }
    let yi = i32(y);
    let xm = max(x - 1, 0);
    let xp = min(x + 1, wi);
    let ym = max(yi - 1, 0);
    let yp = min(yi + 1, hi);
    let c = textureLoad(cen_src, vec2<i32>(x, yi), 0).r + dz;
    var bits: u32 = 0u;
    if (textureLoad(cen_src, vec2<i32>(xm, ym), 0).r > c) { bits = bits | 1u; }
    if (textureLoad(cen_src, vec2<i32>(x,  ym), 0).r > c) { bits = bits | 2u; }
    if (textureLoad(cen_src, vec2<i32>(xp, ym), 0).r > c) { bits = bits | 4u; }
    if (textureLoad(cen_src, vec2<i32>(xm, yi), 0).r > c) { bits = bits | 8u; }
    if (textureLoad(cen_src, vec2<i32>(xp, yi), 0).r > c) { bits = bits | 16u; }
    if (textureLoad(cen_src, vec2<i32>(xm, yp), 0).r > c) { bits = bits | 32u; }
    if (textureLoad(cen_src, vec2<i32>(x,  yp), 0).r > c) { bits = bits | 64u; }
    if (textureLoad(cen_src, vec2<i32>(xp, yp), 0).r > c) { bits = bits | 128u; }
    packed = packed | (bits << (k * 8u));
  }
  textureStore(dst_cen, vec2<i32>(i32(gx4), i32(y)), vec4<u32>(packed, 0u, 0u, 0u));
}
`;

const WGSL_FLOW = /* wgsl */ `
struct FlowParams {
  w: u32,
  h: u32,
  bw: u32,
  bh: u32,
  pbw: u32,
  pbh: u32,
  range: i32,
  lambda: u32,
};
@group(0) @binding(0) var<uniform> p: FlowParams;
@group(0) @binding(1) var cen_a: texture_2d<u32>;
@group(0) @binding(2) var cen_b: texture_2d<u32>;
@group(0) @binding(3) var pyr_a: texture_2d<f32>;
@group(0) @binding(4) var pyr_b: texture_2d<f32>;
@group(0) @binding(5) var prev_flow: texture_2d<f32>;
@group(0) @binding(6) var samp_lin: sampler;
@group(0) @binding(7) var flow_out: texture_storage_2d<rgba16float, write>;

fn load_4px(tex: texture_2d<u32>, x: i32, y: i32, pw: i32, mask: u32) -> u32 {
  let wx = x >> 2;
  let rem = u32(x) & 3u;
  let w0 = textureLoad(tex, vec2<i32>(wx, y), 0).x;
  if (rem == 0u) { return w0 & mask; }
  let w1 = textureLoad(tex, vec2<i32>(min(wx + 1, pw - 1), y), 0).x;
  return ((w0 >> (rem * 8u)) | (w1 << ((4u - rem) * 8u))) & mask;
}

fn load_quad_a(bx: i32, by: i32) -> vec4<f32> {
  let iw = 1.0 / f32(p.w);
  let ih = 1.0 / f32(p.h);
  return vec4<f32>(
    textureSampleLevel(pyr_a, samp_lin, vec2<f32>((f32(bx) + 1.0) * iw, (f32(by) + 1.0) * ih), 0.0).r,
    textureSampleLevel(pyr_a, samp_lin, vec2<f32>((f32(bx) + 3.0) * iw, (f32(by) + 1.0) * ih), 0.0).r,
    textureSampleLevel(pyr_a, samp_lin, vec2<f32>((f32(bx) + 1.0) * iw, (f32(by) + 3.0) * ih), 0.0).r,
    textureSampleLevel(pyr_a, samp_lin, vec2<f32>((f32(bx) + 3.0) * iw, (f32(by) + 3.0) * ih), 0.0).r,
  );
}

fn sad_cost_b(qa: vec4<f32>, b0x: i32, b0y: i32) -> u32 {
  let iw = 1.0 / f32(p.w);
  let ih = 1.0 / f32(p.h);
  let qb = vec4<f32>(
    textureSampleLevel(pyr_b, samp_lin, vec2<f32>((f32(b0x) + 1.0) * iw, (f32(b0y) + 1.0) * ih), 0.0).r,
    textureSampleLevel(pyr_b, samp_lin, vec2<f32>((f32(b0x) + 3.0) * iw, (f32(b0y) + 1.0) * ih), 0.0).r,
    textureSampleLevel(pyr_b, samp_lin, vec2<f32>((f32(b0x) + 1.0) * iw, (f32(b0y) + 3.0) * ih), 0.0).r,
    textureSampleLevel(pyr_b, samp_lin, vec2<f32>((f32(b0x) + 3.0) * iw, (f32(b0y) + 3.0) * ih), 0.0).r,
  );
  let d = abs(qa - qb);
  return u32((d.x + d.y + d.z + d.w) * 96.0);
}

fn dir_cost(qa: vec4<f32>, bx: i32, by: i32, vx: i32, vy: i32) -> u32 {
  let wi = i32(p.w);
  let hi = i32(p.h);
  let cw = min(bx + 4, wi) - bx;
  let ch = min(by + 4, hi) - by;
  let b0x = bx + vx;
  let b0y = by + vy;
  if (b0x < 0 || b0y < 0 || b0x + cw > wi || b0y + ch > hi) { return 0xffffffffu; }
  let pw = (wi + 3) >> 2;
  let mask = select(0xffffffffu, (1u << (u32(cw) * 8u)) - 1u, cw < 4);
  var s: u32 = 0u;
  for (var r: i32 = 0; r < ch; r = r + 1) {
    let ca = load_4px(cen_a, bx, by + r, pw, mask);
    let cb = load_4px(cen_b, b0x, b0y + r, pw, mask);
    s = s + countOneBits(ca ^ cb);
  }
  return s + sad_cost_b(qa, b0x, b0y);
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

@compute @workgroup_size(8, 8, 1)
fn coarse_l3(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.bw || gid.y >= p.bh) { return; }
  let bx = i32(gid.x * 4u);
  let by = i32(gid.y * 4u);
  let qa = load_quad_a(bx, by);
  var best = vec2<i32>(0, 0);
  var best_c = dir_cost(qa, bx, by, 0, 0);
  let r = p.range;
  for (var vy: i32 = -r; vy <= r; vy = vy + 1) {
    for (var vx: i32 = -r; vx <= r; vx = vx + 1) {
      if (vx == 0 && vy == 0) { continue; }
      let c = dir_cost(qa, bx, by, vx, vy);
      if (c != 0xffffffffu) {
        let tot = c + 2u * u32(abs(vx) + abs(vy));
        if (tot < best_c) { best_c = tot; best = vec2<i32>(vx, vy); }
      }
    }
  }
  textureStore(flow_out, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(f32(best.x), f32(best.y), 0.0, 1.0));
}

fn load_prev(x: i32, y: i32) -> vec2<i32> {
  let f = textureLoad(prev_flow, vec2<i32>(x, y), 0).xy;
  return vec2<i32>(i32(round(f.x)), i32(round(f.y)));
}

@compute @workgroup_size(8, 8, 1)
fn refine_up(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.bw || gid.y >= p.bh) { return; }
  let bx = i32(gid.x * 4u);
  let by = i32(gid.y * 4u);
  let qa = load_quad_a(bx, by);
  let pi = min(i32(gid.x / 2u), i32(p.pbw) - 1);
  let pj = min(i32(gid.y / 2u), i32(p.pbh) - 1);
  let pc = load_prev(pi, pj) * 2;
  let pw = load_prev(max(pi - 1, 0), pj) * 2;
  let pe = load_prev(min(pi + 1, i32(p.pbw) - 1), pj) * 2;
  let pn = load_prev(pi, max(pj - 1, 0)) * 2;
  let ps = load_prev(pi, min(pj + 1, i32(p.pbh) - 1)) * 2;
  let med = median4(pn, ps, pw, pe);

  var cands = array<vec2<i32>, 6>(vec2<i32>(0, 0), pc, pw, pe, pn, ps);
  var best = vec2<i32>(0, 0);
  var best_c: u32 = 0xffffffffu;
  for (var k: u32 = 0u; k < 6u; k = k + 1u) {
    let v = cands[k];
    let dc = dir_cost(qa, bx, by, v.x, v.y);
    if (dc != 0xffffffffu) {
      let c = dc + p.lambda * u32(abs(v.x - med.x) + abs(v.y - med.y));
      if (c < best_c) { best_c = c; best = v; }
    }
  }
  let s0 = best;
  var d2 = array<vec2<i32>, 4>(vec2<i32>(-2,0), vec2<i32>(2,0), vec2<i32>(0,-2), vec2<i32>(0,2));
  for (var k: u32 = 0u; k < 4u; k = k + 1u) {
    let v = s0 + d2[k];
    let dc = dir_cost(qa, bx, by, v.x, v.y);
    if (dc != 0xffffffffu) {
      let c = dc + p.lambda * u32(abs(v.x - med.x) + abs(v.y - med.y));
      if (c < best_c) { best_c = c; best = v; }
    }
  }
  let s1 = best;
  var d1 = array<vec2<i32>, 4>(vec2<i32>(-1,0), vec2<i32>(1,0), vec2<i32>(0,-1), vec2<i32>(0,1));
  for (var k: u32 = 0u; k < 4u; k = k + 1u) {
    let v = s1 + d1[k];
    let dc = dir_cost(qa, bx, by, v.x, v.y);
    if (dc != 0xffffffffu) {
      let c = dc + p.lambda * u32(abs(v.x - med.x) + abs(v.y - med.y));
      if (c < best_c) { best_c = c; best = v; }
    }
  }
  textureStore(flow_out, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(f32(best.x), f32(best.y), 0.0, 1.0));
}
`;

const WGSL_MID = /* wgsl */ `
struct MidParams {
  w: u32,
  h: u32,
  bw: u32,
  bh: u32,
};
@group(0) @binding(0) var<uniform> p: MidParams;
@group(0) @binding(1) var cen_a: texture_2d<u32>;
@group(0) @binding(2) var cen_b: texture_2d<u32>;
@group(0) @binding(3) var pyr_a: texture_2d<f32>;
@group(0) @binding(4) var pyr_b: texture_2d<f32>;
@group(0) @binding(5) var flow_f1: texture_2d<f32>;
@group(0) @binding(6) var flow_b1: texture_2d<f32>;
@group(0) @binding(7) var samp_lin: sampler;
@group(0) @binding(8) var mid_out: texture_storage_2d<rgba16float, write>;

fn floor_div2(v: i32) -> i32 {
  return select(v / 2, (v - 1) / 2, (v < 0) && ((v & 1) != 0));
}

fn load_4px_m(tex: texture_2d<u32>, x: i32, y: i32, pw: i32, mask: u32) -> u32 {
  let wx = x >> 2;
  let rem = u32(x) & 3u;
  let w0 = textureLoad(tex, vec2<i32>(wx, y), 0).x;
  if (rem == 0u) { return w0 & mask; }
  let w1 = textureLoad(tex, vec2<i32>(min(wx + 1, pw - 1), y), 0).x;
  return ((w0 >> (rem * 8u)) | (w1 << ((4u - rem) * 8u))) & mask;
}

fn sym_cost(bx: i32, by: i32, vx: i32, vy: i32) -> u32 {
  let ax = floor_div2(vx);
  let ay = floor_div2(vy);
  let bxo = vx - ax;
  let byo = vy - ay;
  let wi = i32(p.w);
  let hi = i32(p.h);
  let cw = min(bx + 4, wi) - bx;
  let ch = min(by + 4, hi) - by;
  let a0x = bx - ax;
  let a0y = by - ay;
  let b0x = bx + bxo;
  let b0y = by + byo;
  if (a0x < 0 || a0y < 0 || a0x + cw > wi || a0y + ch > hi ||
      b0x < 0 || b0y < 0 || b0x + cw > wi || b0y + ch > hi) {
    return 0xffffffffu;
  }
  let pw = (wi + 3) >> 2;
  let mask = select(0xffffffffu, (1u << (u32(cw) * 8u)) - 1u, cw < 4);
  var s: u32 = 0u;
  for (var r: i32 = 0; r < ch; r = r + 1) {
    let ca = load_4px_m(cen_a, a0x, a0y + r, pw, mask);
    let cb = load_4px_m(cen_b, b0x, b0y + r, pw, mask);
    s = s + countOneBits(ca ^ cb);
  }
  let iw = 1.0 / f32(p.w);
  let ih = 1.0 / f32(p.h);
  let qa = vec4<f32>(
    textureSampleLevel(pyr_a, samp_lin, vec2<f32>((f32(a0x) + 1.0) * iw, (f32(a0y) + 1.0) * ih), 0.0).r,
    textureSampleLevel(pyr_a, samp_lin, vec2<f32>((f32(a0x) + 3.0) * iw, (f32(a0y) + 1.0) * ih), 0.0).r,
    textureSampleLevel(pyr_a, samp_lin, vec2<f32>((f32(a0x) + 1.0) * iw, (f32(a0y) + 3.0) * ih), 0.0).r,
    textureSampleLevel(pyr_a, samp_lin, vec2<f32>((f32(a0x) + 3.0) * iw, (f32(a0y) + 3.0) * ih), 0.0).r,
  );
  let qb = vec4<f32>(
    textureSampleLevel(pyr_b, samp_lin, vec2<f32>((f32(b0x) + 1.0) * iw, (f32(b0y) + 1.0) * ih), 0.0).r,
    textureSampleLevel(pyr_b, samp_lin, vec2<f32>((f32(b0x) + 3.0) * iw, (f32(b0y) + 1.0) * ih), 0.0).r,
    textureSampleLevel(pyr_b, samp_lin, vec2<f32>((f32(b0x) + 1.0) * iw, (f32(b0y) + 3.0) * ih), 0.0).r,
    textureSampleLevel(pyr_b, samp_lin, vec2<f32>((f32(b0x) + 3.0) * iw, (f32(b0y) + 3.0) * ih), 0.0).r,
  );
  let d = abs(qa - qb);
  return s + u32((d.x + d.y + d.z + d.w) * 96.0);
}

fn load_fi(tex: texture_2d<f32>, x: i32, y: i32) -> vec2<i32> {
  let f = textureLoad(tex, vec2<i32>(x, y), 0).xy;
  return vec2<i32>(i32(round(f.x)), i32(round(f.y)));
}

@compute @workgroup_size(8, 8, 1)
fn mid_init_subpx(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= p.bw || gid.y >= p.bh) { return; }
  let bxi = i32(gid.x);
  let byi = i32(gid.y);
  let bx = bxi * 4;
  let by = byi * 4;
  let fc = load_fi(flow_f1, bxi, byi);
  let bc = load_fi(flow_b1, bxi, byi);
  let im = max(bxi - 1, 0);
  let ip = min(bxi + 1, i32(p.bw) - 1);
  let jm = max(byi - 1, 0);
  let jp = min(byi + 1, i32(p.bh) - 1);
  let afx = clamp(bxi - fc.x / 8, 0, i32(p.bw) - 1);
  let afy = clamp(byi - fc.y / 8, 0, i32(p.bh) - 1);
  let abx = clamp(bxi - bc.x / 8, 0, i32(p.bw) - 1);
  let aby = clamp(byi - bc.y / 8, 0, i32(p.bh) - 1);

  var cands = array<vec2<i32>, 9>(
    vec2<i32>(0, 0),
    fc,
    -bc,
    load_fi(flow_f1, afx, afy),
    -load_fi(flow_b1, abx, aby),
    load_fi(flow_f1, im, byi),
    load_fi(flow_f1, ip, byi),
    load_fi(flow_f1, bxi, jm),
    load_fi(flow_f1, bxi, jp),
  );
  var best = vec2<i32>(0, 0);
  var best_c: u32 = 0xffffffffu;
  for (var k: u32 = 0u; k < 9u; k = k + 1u) {
    let c = sym_cost(bx, by, cands[k].x, cands[k].y);
    if (c < best_c) { best_c = c; best = cands[k]; }
  }
  var dx: f32 = 0.0;
  var dy: f32 = 0.0;
  if (!(best.x == 0 && best.y == 0) && best_c != 0xffffffffu) {
    let cl = sym_cost(bx, by, best.x - 1, best.y);
    let cr = sym_cost(bx, by, best.x + 1, best.y);
    let cu = sym_cost(bx, by, best.x, best.y - 1);
    let cd = sym_cost(bx, by, best.x, best.y + 1);
    if (cl != 0xffffffffu && cr != 0xffffffffu && cl >= best_c && cr >= best_c) {
      let den = f32(cl + cr) - 2.0 * f32(best_c);
      if (den > 1.0) { dx = clamp(0.5 * f32(i32(cl) - i32(cr)) / den, -0.5, 0.5); }
    }
    if (cu != 0xffffffffu && cd != 0xffffffffu && cu >= best_c && cd >= best_c) {
      let den = f32(cu + cd) - 2.0 * f32(best_c);
      if (den > 1.0) { dy = clamp(0.5 * f32(i32(cu) - i32(cd)) / den, -0.5, 0.5); }
    }
  }
  textureStore(mid_out, vec2<i32>(bxi, byi), vec4<f32>(f32(best.x) + dx, f32(best.y) + dy, 0.0, 1.0));
}
`;

const WGSL_WARP_UPSCALE = /* wgsl */ `
struct WarpParams {
  sw: u32,
  sh: u32,
  ow: u32,
  oh: u32,
  bw1: u32,
  bh1: u32,
  mode: u32,
  is_pass_b: u32,
  t_val: f32,
  sharpness: f32,
  scale_x: f32,
  scale_y: f32,
  wipe: f32,
  show_wipe: u32,
  hist_valid: u32,
  _pad: u32,
};
@group(0) @binding(0) var<uniform> wp: WarpParams;
@group(0) @binding(1) var tex0: texture_2d<f32>;
@group(0) @binding(2) var tex1: texture_2d<f32>;
@group(0) @binding(3) var samp: sampler;
@group(0) @binding(4) var flow_f1: texture_2d<f32>;
@group(0) @binding(5) var flow_b1: texture_2d<f32>;
@group(0) @binding(6) var flow_m1: texture_2d<f32>;
@group(0) @binding(7) var hist_prev: texture_2d<f32>;
@group(0) @binding(8) var out_rgba: texture_storage_2d<rgba8unorm, write>;

fn s0(px: f32, py: f32) -> vec3<f32> {
  return textureSampleLevel(tex0, samp, vec2<f32>((px + 0.5) / f32(wp.sw), (py + 0.5) / f32(wp.sh)), 0.0).rgb;
}
fn s1(px: f32, py: f32) -> vec3<f32> {
  return textureSampleLevel(tex1, samp, vec2<f32>((px + 0.5) / f32(wp.sw), (py + 0.5) / f32(wp.sh)), 0.0).rgb;
}
fn luma(rgb: vec3<f32>) -> f32 {
  return dot(rgb, vec3<f32>(0.299, 0.587, 0.114));
}

fn sflow(tex: texture_2d<f32>, px: f32, py: f32) -> vec2<f32> {
  let u = clamp((px * 0.5 + 0.5) / f32(wp.bw1 * 4u), 0.0, 1.0);
  let v = clamp((py * 0.5 + 0.5) / f32(wp.bh1 * 4u), 0.0, 1.0);
  return textureSampleLevel(tex, samp, vec2<f32>(u, v), 0.0).xy * 2.0;
}

struct EvalRes {
  v: vec2<f32>,
  wt_b: f32,
  fb: f32,
  hud: bool,
};

fn eval_flow(px: f32, py: f32) -> EvalRes {
  var er: EvalRes;
  let t = wp.t_val;
  let omt = 1.0 - t;
  let xi = clamp(i32(round(px)), 0, i32(wp.sw) - 1);
  let yi = clamp(i32(round(py)), 0, i32(wp.sh) - 1);

  // Static / HUD lock check
  let c0 = s0(px, py);
  let c1 = s1(px, py);
  if (abs(luma(c0) - luma(c1)) < (3.0 / 255.0)) {
    let gn = abs(luma(c0) - luma(s0(px, py - 1.0))) + abs(luma(c0) - luma(s0(px + 1.0, py)));
    if (gn > (8.0 / 255.0)) {
      er.v = vec2<f32>(0.0, 0.0);
      er.wt_b = t;
      er.fb = 0.0;
      er.hud = true;
      return er;
    }
  }

  let gx = clamp((px + 0.5) * 0.125 - 0.5, 0.0, f32(wp.bw1 - 1u));
  let gy = clamp((py + 0.5) * 0.125 - 0.5, 0.0, f32(wp.bh1 - 1u));
  let bx0 = i32(floor(gx));
  let by0 = i32(floor(gy));
  let bx1 = min(bx0 + 1, i32(wp.bw1) - 1);
  let by1 = min(by0 + 1, i32(wp.bh1) - 1);
  let fx = gx - f32(bx0);
  let fy = gy - f32(by0);

  var cvs = array<vec2<f32>, 4>(
    textureLoad(flow_m1, vec2<i32>(bx0, by0), 0).xy * 2.0,
    textureLoad(flow_m1, vec2<i32>(bx1, by0), 0).xy * 2.0,
    textureLoad(flow_m1, vec2<i32>(bx0, by1), 0).xy * 2.0,
    textureLoad(flow_m1, vec2<i32>(bx1, by1), 0).xy * 2.0,
  );
  var wts = array<f32, 4>((1.0 - fx) * (1.0 - fy), fx * (1.0 - fy), (1.0 - fx) * fy, fx * fy);

  var best_w = -1.0;
  var best_v = cvs[0];
  var c_wts = array<f32, 4>(0.0, 0.0, 0.0, 0.0);
  let reg = 0.0020;
  for (var k: u32 = 0u; k < 4u; k = k + 1u) {
    let cv = cvs[k];
    let p0x = px - t * cv.x;
    let p0y = py - t * cv.y;
    let p1x = px + omt * cv.x;
    let p1y = py + omt * cv.y;
    let d0 = luma(s0(p0x, p0y)) - luma(s1(p1x, p1y));
    let d1 = luma(s0(p0x - 1.25, p0y + 1.25)) - luma(s1(p1x - 1.25, p1y + 1.25));
    let d2 = luma(s0(p0x + 1.25, p0y - 1.25)) - luma(s1(p1x + 1.25, p1y - 1.25));
    let err2 = (d0 * d0 + d1 * d1 + d2 * d2) / 3.0;
    let w = wts[k] * (reg / (reg + err2));
    c_wts[k] = w;
    if (w > best_w) { best_w = w; best_v = cv; }
  }
  var vacc = vec2<f32>(0.0, 0.0);
  var wsum = 0.0;
  for (var k: u32 = 0u; k < 4u; k = k + 1u) {
    if (abs(cvs[k].x - best_v.x) + abs(cvs[k].y - best_v.y) <= 2.5) {
      vacc = vacc + cvs[k] * c_wts[k];
      wsum = wsum + c_wts[k];
    }
  }
  let v = select(best_v, vacc / wsum, wsum > 1e-4);

  let p0x = px - t * v.x;
  let p0y = py - t * v.y;
  let p1x = px + omt * v.x;
  let p1y = py + omt * v.y;

  let f0 = sflow(flow_f1, p0x, p0y);
  let bf = sflow(flow_b1, p0x + f0.x, p0y + f0.y);
  let perr0 = abs(luma(s0(p0x, p0y)) - luma(s1(p0x + f0.x, p0y + f0.y)));
  let err0 = length(f0 + bf) + max(perr0 - select(0.20, 0.07, length(f0) < 1.5), 0.0) * 32.0;

  let b1 = sflow(flow_b1, p1x, p1y);
  let fbv = sflow(flow_f1, p1x + b1.x, p1y + b1.y);
  let perr1 = abs(luma(s1(p1x, p1y)) - luma(s0(p1x + b1.x, p1y + b1.y)));
  let err1 = length(b1 + fbv) + max(perr1 - select(0.20, 0.07, length(b1) < 1.5), 0.0) * 32.0;

  let occ_th = 3.5 + 0.15 * length(v);
  let min_e = min(err0, err1);
  let max_e = max(err0, err1);
  var fb = clamp((min_e - max(occ_th * 0.80, 2.8)) / max(occ_th * 0.45, 1.5), 0.0, 1.0);
  if (length(v) > 2.5 && max_e > occ_th) {
    fb = max(fb, clamp((max_e - occ_th) / max(occ_th * 0.5, 2.0), 0.0, 1.0));
  }
  var wt_b = t;
  let rel = 1.0 - fb;
  if (err0 > occ_th && err1 <= occ_th) {
    wt_b = t * (1.0 - clamp((err0 - occ_th) * 0.35, 0.0, 1.0) * rel);
  } else if (err1 > occ_th && err0 <= occ_th) {
    wt_b = t + (1.0 - t) * clamp((err1 - occ_th) * 0.35, 0.0, 1.0) * rel;
  }

  er.v = v;
  er.wt_b = wt_b;
  er.fb = fb;
  er.hud = false;
  let _unused = xi + yi;
  return er;
}

fn fetch_mc(er: EvalRes, sx: f32, sy: f32) -> vec3<f32> {
  if (wp.is_pass_b != 0u) {
    return select(s0(sx, sy), s1(sx, sy), wp.t_val > 0.5);
  }
  let t = wp.t_val;
  let omt = 1.0 - t;
  if (er.hud) {
    return s0(sx, sy) * omt + s1(sx, sy) * t;
  }
  let ya = s0(sx - t * er.v.x, sy - t * er.v.y);
  let yb = s1(sx + omt * er.v.x, sy + omt * er.v.y);
  let mc = ya * (1.0 - er.wt_b) + yb * er.wt_b;
  var fb_eff = er.fb;
  let d = abs(luma(ya) - luma(yb));
  if (abs(er.wt_b - t) < 0.20 && d > 0.14) {
    fb_eff = max(fb_eff, clamp((d - 0.14) / 0.14, 0.0, 1.0));
  }
  if (fb_eff <= 0.001) { return mc; }
  let coloc = s0(sx, sy) * omt + s1(sx, sy) * t;
  return mc * (1.0 - fb_eff) + coloc * fb_eff;
}

fn easu_tap_w(ox: f32, oy: f32, dir: vec2<f32>, stretch: f32, lob: f32, clp: f32) -> f32 {
  let rx = ox * dir.x + oy * dir.y;
  let ry = -ox * dir.y + oy * dir.x;
  let sx = rx * stretch;
  let d2 = min(sx * sx + ry * ry, clp);
  let wb = 0.4 * d2 - 1.0;
  let wa = lob * d2 - 1.0;
  return (1.5625 * wb * wb - 0.5625) * wa * wa;
}

@compute @workgroup_size(8, 8, 1)
fn warp_upscale(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= wp.ow || gid.y >= wp.oh) { return; }
  let u_out = (f32(gid.x) + 0.5) / f32(wp.ow);
  let px = (f32(gid.x) + 0.5) * wp.scale_x - 0.5;
  let py = (f32(gid.y) + 0.5) * wp.scale_y - 0.5;

  // Left of wipe preview shows source 30fps bilinear
  if (wp.show_wipe != 0u && u_out < wp.wipe) {
    var col = s0(px, py);
    if (abs(u_out - wp.wipe) < (1.5 / f32(wp.ow))) {
      col = vec3<f32>(0.18, 0.90, 0.84);
    }
    textureStore(out_rgba, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(col, 1.0));
    return;
  }

  let er = eval_flow(px, py);
  var rgb: vec3<f32>;

  if (wp.mode == 0u) {
    rgb = fetch_mc(er, px, py);
  } else {
    // 12-tap SGSR v1 / EASU anisotropic spatial reconstruction
    let fp = floor(vec2<f32>(px, py));
    let pp = vec2<f32>(px, py) - fp;
    let b = fetch_mc(er, fp.x,       fp.y - 1.0);
    let c = fetch_mc(er, fp.x + 1.0, fp.y - 1.0);
    let e = fetch_mc(er, fp.x - 1.0, fp.y);
    let f = fetch_mc(er, fp.x,       fp.y);
    let g = fetch_mc(er, fp.x + 1.0, fp.y);
    let h = fetch_mc(er, fp.x + 2.0, fp.y);
    let i = fetch_mc(er, fp.x - 1.0, fp.y + 1.0);
    let j = fetch_mc(er, fp.x,       fp.y + 1.0);
    let k = fetch_mc(er, fp.x + 1.0, fp.y + 1.0);
    let l = fetch_mc(er, fp.x + 2.0, fp.y + 1.0);
    let n = fetch_mc(er, fp.x,       fp.y + 2.0);
    let o = fetch_mc(er, fp.x + 1.0, fp.y + 2.0);

    let gx = ((luma(g) - luma(e)) * (1.0 - pp.x) + (luma(h) - luma(f)) * pp.x) * (1.0 - pp.y)
           + ((luma(k) - luma(i)) * (1.0 - pp.x) + (luma(l) - luma(j)) * pp.x) * pp.y;
    let gy = ((luma(j) - luma(b)) * (1.0 - pp.x) + (luma(k) - luma(c)) * pp.x) * (1.0 - pp.y)
           + ((luma(n) - luma(f)) * (1.0 - pp.x) + (luma(o) - luma(g)) * pp.x) * pp.y;
    let d2 = gx * gx + gy * gy;
    var dir = vec2<f32>(1.0, 0.0);
    var aniso = 0.0;
    if (d2 > 1e-5) {
      dir = vec2<f32>(gx, gy) * inverseSqrt(d2);
      aniso = min(abs(abs(dir.x) - abs(dir.y)), 1.0);
    }
    let stretch = 1.0 + aniso * 0.5;
    let lob = 0.5 - 0.25 * aniso;
    let clp = 4.0 / (2.0 * lob);

    let wb = easu_tap_w(-pp.x,       -pp.y - 1.0, dir, stretch, lob, clp);
    let wc = easu_tap_w(1.0 - pp.x,  -pp.y - 1.0, dir, stretch, lob, clp);
    let we = easu_tap_w(-pp.x - 1.0, -pp.y,       dir, stretch, lob, clp);
    let wf = easu_tap_w(-pp.x,       -pp.y,       dir, stretch, lob, clp);
    let wg = easu_tap_w(1.0 - pp.x,  -pp.y,       dir, stretch, lob, clp);
    let wh = easu_tap_w(2.0 - pp.x,  -pp.y,       dir, stretch, lob, clp);
    let wi = easu_tap_w(-pp.x - 1.0, 1.0 - pp.y,  dir, stretch, lob, clp);
    let wj = easu_tap_w(-pp.x,       1.0 - pp.y,  dir, stretch, lob, clp);
    let wk = easu_tap_w(1.0 - pp.x,  1.0 - pp.y,  dir, stretch, lob, clp);
    let wl = easu_tap_w(2.0 - pp.x,  1.0 - pp.y,  dir, stretch, lob, clp);
    let wn = easu_tap_w(-pp.x,       2.0 - pp.y,  dir, stretch, lob, clp);
    let wo = easu_tap_w(1.0 - pp.x,  2.0 - pp.y,  dir, stretch, lob, clp);

    let wsum = wb + wc + we + wf + wg + wh + wi + wj + wk + wl + wn + wo;
    let acc = b * wb + c * wc + e * we + f * wf + g * wg + h * wh + i * wi + j * wj + k * wk + l * wl + n * wn + o * wo;
    let mn = min(min(f, g), min(j, k));
    let mx = max(max(f, g), max(j, k));
    rgb = clamp(acc / max(wsum, 1e-4), mn, mx);

    if (wp.sharpness > 0.0) {
      let avg4 = (f + g + j + k) * 0.25;
      rgb = clamp(rgb + (rgb - avg4) * (wp.sharpness * 0.85), mn, mx);
    }

    // TSR temporal accumulation (neighborhood clamped)
    if (wp.mode == 3u && wp.hist_valid != 0u && !er.hud) {
      let mv = select(-er.v, er.v, wp.is_pass_b != 0u);
      let hu = u_out + mv.x / f32(wp.sw);
      let hv = ((f32(gid.y) + 0.5) / f32(wp.oh)) + mv.y / f32(wp.sh);
      if (hu >= 0.0 && hv >= 0.0 && hu <= 1.0 && hv <= 1.0) {
        let prev_rgb = textureSampleLevel(hist_prev, samp, vec2<f32>(hu, hv), 0.0).rgb;
        let box_min = min(min(e, f), min(min(g, j), k));
        let box_max = max(max(e, f), max(max(g, j), k));
        let clamped_hist = clamp(prev_rgb, box_min, box_max);
        let w_h = 0.65 * (1.0 - er.fb);
        rgb = mix(rgb, clamped_hist, w_h);
      }
    }
  }

  textureStore(out_rgba, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), 1.0));
}
`;

const WGSL_BLIT = /* wgsl */ `
@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

struct VOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VOut {
  var pos = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
  var uv = array<vec2<f32>, 3>(vec2<f32>(0.0, 1.0), vec2<f32>(2.0, 1.0), vec2<f32>(0.0, -1.0));
  var o: VOut;
  o.pos = vec4<f32>(pos[vid], 0.0, 1.0);
  o.uv = uv[vid];
  return o;
}

@fragment
fn fs_main(in: VOut) -> @location(0) vec4<f32> {
  return textureSampleLevel(src_tex, samp, in.uv, 0.0);
}
`;

// Minimal self-contained EBML / WebM Muxer for hardware-encoded VP9/VP8 chunks
class WebMMuxer {
  constructor(width, height, fps, codecId = "V_VP9") {
    this.width = width;
    this.height = height;
    this.fps = fps;
    this.codecId = codecId;
    this.parts = [];
    this.clusterStartMs = -1;
    this.clusterBlocks = [];
    this._writeHeader();
  }

  _ebmlId(id) {
    const out = [];
    let v = id;
    while (v > 0) {
      out.unshift(v & 0xff);
      v = Math.floor(v / 256);
    }
    return new Uint8Array(out);
  }

  _vintSize(len) {
    if (len < 0x7e) return new Uint8Array([0x80 | len]);
    if (len < 0x3ffe) return new Uint8Array([0x40 | (len >> 8), len & 0xff]);
    if (len < 0x1ffffe) return new Uint8Array([0x20 | (len >> 16), (len >> 8) & 0xff, len & 0xff]);
    return new Uint8Array([
      0x10 | ((len >>> 24) & 0x0f),
      (len >> 16) & 0xff,
      (len >> 8) & 0xff,
      len & 0xff,
    ]);
  }

  _uIntBytes(val) {
    if (val === 0) return new Uint8Array([0]);
    const b = [];
    let v = val;
    while (v > 0) {
      b.unshift(v & 0xff);
      v = Math.floor(v / 256);
    }
    return new Uint8Array(b);
  }

  _f32Bytes(val) {
    const ab = new ArrayBuffer(4);
    new DataView(ab).setFloat32(0, val, false);
    return new Uint8Array(ab);
  }

  _elem(id, payload) {
    const idB = this._ebmlId(id);
    const szB = this._vintSize(payload.length);
    const res = new Uint8Array(idB.length + szB.length + payload.length);
    res.set(idB, 0);
    res.set(szB, idB.length);
    res.set(payload, idB.length + szB.length);
    return res;
  }

  _concat(arrays) {
    let len = 0;
    for (const a of arrays) len += a.length;
    const out = new Uint8Array(len);
    let off = 0;
    for (const a of arrays) {
      out.set(a, off);
      off += a.length;
    }
    return out;
  }

  _writeHeader() {
    const te = new TextEncoder();
    const ebml = this._elem(
      0x1a45dfa3,
      this._concat([
        this._elem(0x4286, new Uint8Array([1])),
        this._elem(0x42f7, new Uint8Array([1])),
        this._elem(0x42f2, new Uint8Array([4])),
        this._elem(0x42f3, new Uint8Array([8])),
        this._elem(0x4282, te.encode("webm")),
        this._elem(0x4287, new Uint8Array([2])),
        this._elem(0x4285, new Uint8Array([2])),
      ])
    );

    const info = this._elem(
      0x1549a966,
      this._concat([
        this._elem(0x2ad7b1, this._uIntBytes(1000000)), // TimecodeScale = 1ms
        this._elem(0x4d80, te.encode("ChronoSR v3.0")),
        this._elem(0x5741, te.encode("ChronoSR WebGPU")),
      ])
    );

    const video = this._elem(
      0xe0,
      this._concat([
        this._elem(0xb0, this._uIntBytes(this.width)),
        this._elem(0xba, this._uIntBytes(this.height)),
      ])
    );

    const trackEntry = this._elem(
      0xae,
      this._concat([
        this._elem(0xd7, new Uint8Array([1])), // TrackNumber
        this._elem(0x73c5, new Uint8Array([1])), // TrackUID
        this._elem(0x83, new Uint8Array([1])), // TrackType = video
        this._elem(0x9c, new Uint8Array([0])), // FlagLacing = 0
        this._elem(0x86, te.encode(this.codecId)),
        this._elem(0x23e383, this._uIntBytes(Math.round(1e9 / this.fps))),
        video,
      ])
    );
    const tracks = this._elem(0x1654ae6b, trackEntry);

    // Streaming unknown-size Segment (0x01ffffffffffffff)
    const segId = new Uint8Array([0x18, 0x53, 0x80, 0x67, 0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]);
    this.parts.push(ebml, segId, info, tracks);
  }

  addChunk(encodedData, timestampUs, isKey) {
    const ms = Math.max(0, Math.round(timestampUs / 1000));
    if (this.clusterStartMs < 0 || ms - this.clusterStartMs > 2000 || (isKey && this.clusterBlocks.length > 0)) {
      this._flushCluster();
      this.clusterStartMs = ms;
    }
    const relMs = Math.max(0, ms - this.clusterStartMs);
    const hdr = new Uint8Array(4);
    hdr[0] = 0x81; // Track 1
    hdr[1] = (relMs >> 8) & 0xff;
    hdr[2] = relMs & 0xff;
    hdr[3] = isKey ? 0x80 : 0x00;

    const payload = this._concat([hdr, encodedData]);
    this.clusterBlocks.push(this._elem(0xa3, payload));
  }

  _flushCluster() {
    if (this.clusterBlocks.length === 0) return;
    const tc = this._elem(0xe7, this._uIntBytes(Math.max(0, this.clusterStartMs)));
    const cluster = this._elem(0x1f43b675, this._concat([tc, ...this.clusterBlocks]));
    this.parts.push(cluster);
    this.clusterBlocks = [];
  }

  finishBlob() {
    this._flushCluster();
    return new Blob(this.parts, { type: "video/webm" });
  }
}

class ChronoWebGpuEngine {
  constructor() {
    this.device = null;
    this.adapterInfo = null;
    this.usesF16 = false;
    this.hasTimestamps = false;
    this.deviceTier = "Unknown";
    this.pipes = null;
    this.res = null;
  }

  async init() {
    if (!("gpu" in navigator)) {
      throw new Error("WebGPU is unavailable in this browser.");
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
    if (!adapter) {
      throw new Error("No hardware WebGPU adapter available.");
    }
    this.usesF16 = Boolean(adapter.features && adapter.features.has("shader-f16"));
    this.hasTimestamps = Boolean(adapter.features && adapter.features.has("timestamp-query"));
    const info = adapter.info || (adapter.requestAdapterInfo ? await adapter.requestAdapterInfo() : {});
    this.adapterInfo = {
      name: info.description || info.architecture || info.vendor || "Hardware GPU",
      vendor: info.vendor || "",
      architecture: info.architecture || "",
    };
    const lower = `${this.adapterInfo.name} ${this.adapterInfo.vendor}`.toLowerCase();
    this.deviceTier =
      lower.includes("adreno") || lower.includes("mali") || lower.includes("apple a1")
        ? "Mobile Tile GPU"
        : lower.includes("uhd") || lower.includes("iris") || lower.includes("integrated") || lower.includes("apple m")
          ? "Integrated / Unified GPU"
          : "Discrete / High-Power GPU";

    this.device = await adapter.requestDevice();
    this._buildPipelines();
    return {
      adapterName: this.adapterInfo.name,
      deviceTier: this.deviceTier,
      usesF16: this.usesF16,
      hasTimestamps: this.hasTimestamps,
    };
  }

  _buildPipelines() {
    const d = this.device;
    const prepMod = d.createShaderModule({ code: WGSL_PYR_CENSUS });
    const flowMod = d.createShaderModule({ code: WGSL_FLOW });
    const midMod = d.createShaderModule({ code: WGSL_MID });
    const warpMod = d.createShaderModule({ code: WGSL_WARP_UPSCALE });
    const blitMod = d.createShaderModule({ code: WGSL_BLIT });

    this.pipes = {
      samp: d.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "clamp-to-edge", addressModeV: "clamp-to-edge" }),
      luma: d.createComputePipeline({ layout: "auto", compute: { module: prepMod, entryPoint: "rgba_to_luma" } }),
      down2: d.createComputePipeline({ layout: "auto", compute: { module: prepMod, entryPoint: "down2_luma" } }),
      census: d.createComputePipeline({ layout: "auto", compute: { module: prepMod, entryPoint: "census_3x3_packed" } }),
      coarseL3: d.createComputePipeline({ layout: "auto", compute: { module: flowMod, entryPoint: "coarse_l3" } }),
      refineUp: d.createComputePipeline({ layout: "auto", compute: { module: flowMod, entryPoint: "refine_up" } }),
      midInit: d.createComputePipeline({ layout: "auto", compute: { module: midMod, entryPoint: "mid_init_subpx" } }),
      warp: d.createComputePipeline({ layout: "auto", compute: { module: warpMod, entryPoint: "warp_upscale" } }),
      blitMod,
    };
  }

  ensureDims(sw, sh, ow, oh) {
    if (this.res && this.res.sw === sw && this.res.sh === sh && this.res.ow === ow && this.res.oh === oh) {
      return;
    }
    const d = this.device;
    if (this.res) {
      for (const tex of this.res.allTex) tex.destroy();
      for (const buf of this.res.allBuf) buf.destroy();
    }

    const w1 = Math.max(Math.floor(sw / 2), 1), h1 = Math.max(Math.floor(sh / 2), 1);
    const w2 = Math.max(Math.floor(w1 / 2), 1), h2 = Math.max(Math.floor(h1 / 2), 1);
    const w3 = Math.max(Math.floor(w2 / 2), 1), h3 = Math.max(Math.floor(h2 / 2), 1);
    const bw1 = Math.ceil(w1 / 4), bh1 = Math.ceil(h1 / 4);
    const bw2 = Math.ceil(w2 / 4), bh2 = Math.ceil(h2 / 4);
    const bw3 = Math.ceil(w3 / 4), bh3 = Math.ceil(h3 / 4);

    const allTex = [];
    const allBuf = [];
    const mkTex = (w, h, fmt, storage) => {
      const t = d.createTexture({
        size: [w, h, 1],
        format: fmt,
        usage:
          GPUTextureUsage.TEXTURE_BINDING |
          GPUTextureUsage.COPY_DST |
          GPUTextureUsage.RENDER_ATTACHMENT |
          (storage ? GPUTextureUsage.STORAGE_BINDING : 0),
      });
      allTex.push(t);
      return { tex: t, view: t.createView() };
    };
    const mkCenTex = (w, h) => mkTex(Math.ceil(w / 4), h, "r32uint", true);
    const mkBuf = (bytes) => {
      const b = d.createBuffer({ size: Math.max(bytes, 64), usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      allBuf.push(b);
      return b;
    };

    const inRgba = [mkTex(sw, sh, "rgba8unorm", false), mkTex(sw, sh, "rgba8unorm", false)];
    const pyr0 = [mkTex(sw, sh, "rgba8unorm", true), mkTex(sw, sh, "rgba8unorm", true)];
    const pyr1 = [mkTex(w1, h1, "rgba8unorm", true), mkTex(w1, h1, "rgba8unorm", true)];
    const pyr2 = [mkTex(w2, h2, "rgba8unorm", true), mkTex(w2, h2, "rgba8unorm", true)];
    const pyr3 = [mkTex(w3, h3, "rgba8unorm", true), mkTex(w3, h3, "rgba8unorm", true)];
    const cen1 = [mkCenTex(w1, h1), mkCenTex(w1, h1)];
    const cen2 = [mkCenTex(w2, h2), mkCenTex(w2, h2)];
    const cen3 = [mkCenTex(w3, h3), mkCenTex(w3, h3)];

    const flowDummy = mkTex(1, 1, "rgba16float", true);
    const flow3 = mkTex(bw3, bh3, "rgba16float", true);
    const flow2 = mkTex(bw2, bh2, "rgba16float", true);
    const flowF1 = mkTex(bw1, bh1, "rgba16float", true);
    const flowB1 = mkTex(bw1, bh1, "rgba16float", true);
    const flowM1 = mkTex(bw1, bh1, "rgba16float", true);

    const outTex = [mkTex(ow, oh, "rgba8unorm", true), mkTex(ow, oh, "rgba8unorm", true)];

    const ubL0 = mkBuf(16); d.queue.writeBuffer(ubL0, 0, new Uint32Array([sw, sh, sw, sh]));
    const ubD1 = mkBuf(16); d.queue.writeBuffer(ubD1, 0, new Uint32Array([sw, sh, w1, h1]));
    const ubD2 = mkBuf(16); d.queue.writeBuffer(ubD2, 0, new Uint32Array([w1, h1, w2, h2]));
    const ubD3 = mkBuf(16); d.queue.writeBuffer(ubD3, 0, new Uint32Array([w2, h2, w3, h3]));
    const ubC1 = mkBuf(16); d.queue.writeBuffer(ubC1, 0, new Uint32Array([w1, h1, w1, h1]));
    const ubC2 = mkBuf(16); d.queue.writeBuffer(ubC2, 0, new Uint32Array([w2, h2, w2, h2]));
    const ubC3 = mkBuf(16); d.queue.writeBuffer(ubC3, 0, new Uint32Array([w3, h3, w3, h3]));

    const ubF3 = mkBuf(32); d.queue.writeBuffer(ubF3, 0, new Int32Array([w3, h3, bw3, bh3, bw3, bh3, 8, 4]));
    const ubF2 = mkBuf(32); d.queue.writeBuffer(ubF2, 0, new Int32Array([w2, h2, bw2, bh2, bw3, bh3, 2, 4]));
    const ubF1 = mkBuf(32); d.queue.writeBuffer(ubF1, 0, new Int32Array([w1, h1, bw1, bh1, bw2, bh2, 2, 4]));
    const ubMid = mkBuf(16); d.queue.writeBuffer(ubMid, 0, new Uint32Array([w1, h1, bw1, bh1]));
    const ubWarp = mkBuf(64);

    this.res = {
      sw, sh, ow, oh, w1, h1, w2, h2, w3, h3, bw1, bh1, bw2, bh2, bw3, bh3,
      allTex, allBuf, inRgba, pyr0, pyr1, pyr2, pyr3, cen1, cen2, cen3,
      flowDummy, flow3, flow2, flowF1, flowB1, flowM1, outTex,
      ubL0, ubD1, ubD2, ubD3, ubC1, ubC2, ubC3, ubF3, ubF2, ubF1, ubMid, ubWarp,
      slotPrev: 0,
      histIdx: 0,
      histValid: false,
      blitPipeCache: new Map(),
    };
  }

  uploadSlot(slot, sourceImage) {
    const r = this.res;
    const d = this.device;
    d.queue.copyExternalImageToTexture(
      { source: sourceImage },
      { texture: r.inRgba[slot].tex },
      [r.sw, r.sh, 1]
    );

    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    const mkBg = (pipe, entries) => d.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });

    pass.setPipeline(this.pipes.luma);
    pass.setBindGroup(0, mkBg(this.pipes.luma, [
      { binding: 0, resource: { buffer: r.ubL0 } },
      { binding: 1, resource: r.inRgba[slot].view },
      { binding: 2, resource: r.pyr0[slot].view },
    ]));
    pass.dispatchWorkgroups(Math.ceil(r.sw / 8), Math.ceil(r.sh / 8), 1);

    const runDown = (ub, srcV, dstV, w, h) => {
      pass.setPipeline(this.pipes.down2);
      pass.setBindGroup(0, mkBg(this.pipes.down2, [
        { binding: 0, resource: { buffer: ub } },
        { binding: 1, resource: srcV },
        { binding: 2, resource: this.pipes.samp },
        { binding: 3, resource: dstV },
      ]));
      pass.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8), 1);
    };
    const runCen = (ub, srcV, dstV, w, h) => {
      pass.setPipeline(this.pipes.census);
      pass.setBindGroup(0, mkBg(this.pipes.census, [
        { binding: 0, resource: { buffer: ub } },
        { binding: 1, resource: srcV },
        { binding: 2, resource: dstV },
      ]));
      pass.dispatchWorkgroups(Math.ceil(Math.ceil(w / 4) / 8), Math.ceil(h / 8), 1);
    };

    runDown(r.ubD1, r.pyr0[slot].view, r.pyr1[slot].view, r.w1, r.h1);
    runCen(r.ubC1, r.pyr1[slot].view, r.cen1[slot].view, r.w1, r.h1);
    runDown(r.ubD2, r.pyr1[slot].view, r.pyr2[slot].view, r.w2, r.h2);
    runCen(r.ubC2, r.pyr2[slot].view, r.cen2[slot].view, r.w2, r.h2);
    runDown(r.ubD3, r.pyr2[slot].view, r.pyr3[slot].view, r.w3, r.h3);
    runCen(r.ubC3, r.pyr3[slot].view, r.cen3[slot].view, r.w3, r.h3);

    pass.end();
    d.queue.submit([enc.finish()]);
  }

  estimateFlowPair() {
    const r = this.res;
    const d = this.device;
    const sa = r.slotPrev;
    const sb = 1 - sa;
    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    const mkBg = (pipe, entries) => d.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries });

    const runDir = (a, b, outF1) => {
      pass.setPipeline(this.pipes.coarseL3);
      pass.setBindGroup(0, mkBg(this.pipes.coarseL3, [
        { binding: 0, resource: { buffer: r.ubF3 } },
        { binding: 1, resource: r.cen3[a].view },
        { binding: 2, resource: r.cen3[b].view },
        { binding: 3, resource: r.pyr3[a].view },
        { binding: 4, resource: r.pyr3[b].view },
        { binding: 6, resource: this.pipes.samp },
        { binding: 7, resource: r.flow3.view },
      ]));
      pass.dispatchWorkgroups(Math.ceil(r.bw3 / 8), Math.ceil(r.bh3 / 8), 1);

      pass.setPipeline(this.pipes.refineUp);
      pass.setBindGroup(0, mkBg(this.pipes.refineUp, [
        { binding: 0, resource: { buffer: r.ubF2 } },
        { binding: 1, resource: r.cen2[a].view },
        { binding: 2, resource: r.cen2[b].view },
        { binding: 3, resource: r.pyr2[a].view },
        { binding: 4, resource: r.pyr2[b].view },
        { binding: 5, resource: r.flow3.view },
        { binding: 6, resource: this.pipes.samp },
        { binding: 7, resource: r.flow2.view },
      ]));
      pass.dispatchWorkgroups(Math.ceil(r.bw2 / 8), Math.ceil(r.bh2 / 8), 1);

      pass.setPipeline(this.pipes.refineUp);
      pass.setBindGroup(0, mkBg(this.pipes.refineUp, [
        { binding: 0, resource: { buffer: r.ubF1 } },
        { binding: 1, resource: r.cen1[a].view },
        { binding: 2, resource: r.cen1[b].view },
        { binding: 3, resource: r.pyr1[a].view },
        { binding: 4, resource: r.pyr1[b].view },
        { binding: 5, resource: r.flow2.view },
        { binding: 6, resource: this.pipes.samp },
        { binding: 7, resource: outF1 },
      ]));
      pass.dispatchWorkgroups(Math.ceil(r.bw1 / 8), Math.ceil(r.bh1 / 8), 1);
    };

    runDir(sa, sb, r.flowF1.view);
    runDir(sb, sa, r.flowB1.view);

    pass.setPipeline(this.pipes.midInit);
    pass.setBindGroup(0, mkBg(this.pipes.midInit, [
      { binding: 0, resource: { buffer: r.ubMid } },
      { binding: 1, resource: r.cen1[sa].view },
      { binding: 2, resource: r.cen1[sb].view },
      { binding: 3, resource: r.pyr1[sa].view },
      { binding: 4, resource: r.pyr1[sb].view },
      { binding: 5, resource: r.flowF1.view },
      { binding: 6, resource: r.flowB1.view },
      { binding: 7, resource: this.pipes.samp },
      { binding: 8, resource: r.flowM1.view },
    ]));
    pass.dispatchWorkgroups(Math.ceil(r.bw1 / 8), Math.ceil(r.bh1 / 8), 1);
    pass.end();
    d.queue.submit([enc.finish()]);
  }

  synthesizeToCanvas(canvasCtx, { mode, tVal, isPassB, sharpness, wipe, showWipe }) {
    const r = this.res;
    const d = this.device;
    const sa = r.slotPrev;
    const sb = 1 - sa;
    const outIdx = 1 - r.histIdx;

    const u32View = new Uint32Array(16);
    const f32View = new Float32Array(u32View.buffer);
    u32View[0] = r.sw;
    u32View[1] = r.sh;
    u32View[2] = r.ow;
    u32View[3] = r.oh;
    u32View[4] = r.bw1;
    u32View[5] = r.bh1;
    u32View[6] = mode; // 0=none, 1=sgsr, 2=fsr1, 3=tsr
    u32View[7] = isPassB ? 1 : 0;
    f32View[8] = tVal;
    f32View[9] = sharpness;
    f32View[10] = r.sw / r.ow;
    f32View[11] = r.sh / r.oh;
    f32View[12] = wipe;
    u32View[13] = showWipe ? 1 : 0;
    u32View[14] = r.histValid ? 1 : 0;
    u32View[15] = 0;
    d.queue.writeBuffer(r.ubWarp, 0, u32View);

    const enc = d.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(this.pipes.warp);
    pass.setBindGroup(
      0,
      d.createBindGroup({
        layout: this.pipes.warp.getBindGroupLayout(0),
        entries: [
          { binding: 0, resource: { buffer: r.ubWarp } },
          { binding: 1, resource: r.inRgba[sa].view },
          { binding: 2, resource: r.inRgba[sb].view },
          { binding: 3, resource: this.pipes.samp },
          { binding: 4, resource: r.flowF1.view },
          { binding: 5, resource: r.flowB1.view },
          { binding: 6, resource: r.flowM1.view },
          { binding: 7, resource: r.outTex[r.histIdx].view },
          { binding: 8, resource: r.outTex[outIdx].view },
        ],
      })
    );
    pass.dispatchWorkgroups(Math.ceil(r.ow / 8), Math.ceil(r.oh / 8), 1);
    pass.end();

    if (canvasCtx) {
      const fmt = navigator.gpu.getPreferredCanvasFormat();
      let blitPipe = r.blitPipeCache.get(fmt);
      if (!blitPipe) {
        blitPipe = d.createRenderPipeline({
          layout: "auto",
          vertex: { module: this.pipes.blitMod, entryPoint: "vs_main" },
          fragment: { module: this.pipes.blitMod, entryPoint: "fs_main", targets: [{ format: fmt }] },
          primitive: { topology: "triangle-list" },
        });
        r.blitPipeCache.set(fmt, blitPipe);
      }
      const rpass = enc.beginRenderPass({
        colorAttachments: [{
          view: canvasCtx.getCurrentTexture().createView(),
          loadOp: "clear",
          clearValue: { r: 0.04, g: 0.05, b: 0.08, a: 1 },
          storeOp: "store",
        }],
      });
      rpass.setPipeline(blitPipe);
      rpass.setBindGroup(
        0,
        d.createBindGroup({
          layout: blitPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: r.outTex[outIdx].view },
            { binding: 1, resource: this.pipes.samp },
          ],
        })
      );
      rpass.draw(3);
      rpass.end();
    }

    d.queue.submit([enc.finish()]);
    r.histIdx = outIdx;
    r.histValid = true;
  }

  advanceSlot() {
    if (this.res) {
      this.res.slotPrev = 1 - this.res.slotPrev;
    }
  }
}

// Render deterministic 30fps test frame into an offscreen 2D canvas for instant testing
function drawSyntheticTestFrame(ctx, w, h, frameIdx) {
  ctx.fillStyle = "#0B0E14";
  ctx.fillRect(0, 0, w, h);

  // Static studio HUD corner (tests HUD lock)
  ctx.fillStyle = "#171E2C";
  ctx.fillRect(24, 24, 152, 40);
  ctx.fillStyle = "#2EE6D6";
  ctx.font = "bold 16px sans-serif";
  ctx.fillText("LIVE 30→60", 40, 50);

  // Moving crisp card + subtle motion object
  const t = frameIdx * 0.22;
  const cx = w * 0.22 + ((frameIdx * 18) % (w * 0.56));
  const cy = h * 0.5 + Math.sin(t) * (h * 0.18);

  ctx.fillStyle = "#F5A623";
  ctx.beginPath();
  ctx.roundRect(cx - 56, cy - 56, 112, 112, 16);
  ctx.fill();

  ctx.fillStyle = "#F3F6FC";
  ctx.beginPath();
  ctx.arc(cx, cy, 24, 0, Math.PI * 2);
  ctx.fill();

  // Diagonal reference grid line moving smoothly
  ctx.strokeStyle = "#2EE6D6";
  ctx.lineWidth = 4;
  ctx.beginPath();
  ctx.moveTo(cx - 90, cy + 78);
  ctx.lineTo(cx + 90, cy + 78);
  ctx.stroke();
}

window.ChronoWebGpu = {
  ChronoWebGpuEngine,
  WebMMuxer,
  drawSyntheticTestFrame,
};
