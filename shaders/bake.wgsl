// One-off GPU bakes at start-up (app.js prepends common.wgsl): the ground of the 384 m map with the arrow's
// corridor flattened, the wind-carved ripple detail of the 56 m hero area, and the distant cliffs.
// Every formula mirrors the original's bake.js / coast/terrain.js; terrain.js is the CPU twin of the ground part.

struct BakeParams {
  size: f32,
  nShore: f32,
  nCliff: f32,
  pad: f32,
};

@group(0) @binding(0) var pmTex: texture_2d<f32>;
@group(0) @binding(1) var shoreTex: texture_2d<f32>;
@group(0) @binding(2) var srcA: texture_2d<f32>;
@group(0) @binding(3) var srcB: texture_2d<f32>;
@group(0) @binding(4) var<storage, read> coast: array<vec2<f32>>;
@group(0) @binding(5) var<uniform> B: BakeParams;

@vertex
fn vs_bake(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
  let x = f32((vid << 1u) & 2u);
  let y = f32(vid & 2u);
  return vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
}

fn nearest(t: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
  let n = vec2<f32>(textureDimensions(t));
  return textureLoad(t, vec2<i32>(clamp(uv * n, vec2<f32>(0.0), n - 1.0)), 0);
}

// ---------- ground of the map ----------
const BARS = array<vec4<f32>, 8>(
  vec4<f32>(11.0, -9.0, 1.05, 5.6), vec4<f32>(-13.0, -19.0, 1.35, 5.0), vec4<f32>(19.0, -25.0, 0.8, 7.0),
  vec4<f32>(-17.0, -3.0, 1.2, 5.0), vec4<f32>(-4.0, -37.0, 1.1, 9.0), vec4<f32>(24.0, -50.0, 0.95, 12.0),
  vec4<f32>(-24.0, -52.0, 1.2, 13.0), vec4<f32>(4.0, -74.0, 1.0, 15.0));
const BARS2 = array<vec2<f32>, 8>(
  vec2<f32>(1.3, 1.55), vec2<f32>(1.05, 1.7), vec2<f32>(1.1, 2.3), vec2<f32>(0.75, 1.8),
  vec2<f32>(1.4, 2.3), vec2<f32>(1.1, 2.3), vec2<f32>(2.4, 2.3), vec2<f32>(2.6, 2.3));

fn barchan(p: vec2<f32>, b: vec4<f32>, b2: vec2<f32>) -> f32 {
  let w = b.w;
  var q = p - b.xy;
  if (dot(q, q) > 30.25 * w * w) {
    return 0.0;
  }
  let ca = cos(b.z);
  let sa = sin(b.z);
  q = vec2<f32>(ca * q.x + sa * q.y, -sa * q.x + ca * q.y);
  q += vec2<f32>(fbm(p * 0.09, 2, 301), fbm(p * 0.09 + 4.0, 2, 302)) * w * 0.38;
  let d = q.x + q.y * q.y / (w * 1.6) * 0.55;
  let hh = b2.x * exp(-sq(q.y / w) * 1.4);
  var up = exp(-max(-d, 0.0) / (w * 0.62));
  up = up * up * (3.0 - 2.0 * up);
  let dn = clamp(1.0 - max(d, 0.0) / (hh * b2.y + 0.05), 0.0, 1.0);
  if (d < 0.0) {
    return hh * up;
  }
  return hh * dn * dn * (1.6 - 0.6 * dn);
}

fn rawMacro(p: vec2<f32>) -> f32 {
  var h = fbm(p / 58.0, 3, 1) * 5.2;
  h += dune(p, normalize(vec2<f32>(0.55, 0.83)), 23.0, 11) * 1.15;
  for (var i = 0; i < 8; i++) {
    h += barchan(p, BARS[i], BARS2[i]);
  }
  h += dune(p + 40.0, normalize(vec2<f32>(0.35, 0.93)), 7.4, 31) * 0.26;
  let e = abs(p - MAP_C) / (MAP_S * 0.5);
  return h * (1.0 - ss(0.82, 0.98, max(e.x, e.y)));
}

fn humpLayer(p: vec2<f32>, cell: vec2<f32>, dens: f32, sd: i32, h_in: f32) -> f32 {
  var H = h_in;
  let base = vec2<i32>(floor(p / cell));
  let warp = vec3<f32>(fbm(p / 5.3, 3, sd + 11), fbm(p / 5.3 + 7.0, 3, sd + 14), fbm(p / 2.6, 2, sd + 17));
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let c = base + vec2<i32>(x, y);
      if (h1(vec3<i32>(c, sd + 7)) > dens) {
        continue;
      }
      let r1 = h2(vec3<i32>(c, sd));
      let r2 = h2(vec3<i32>(c, sd + 3));
      var q = p - (vec2<f32>(c) + 0.5 + (r1 - 0.5) * 0.8) * cell;
      let a = 0.35 + (r2.x - 0.5) * 1.3;
      q = vec2<f32>(cos(a) * q.x + sin(a) * q.y, -sin(a) * q.x + cos(a) * q.y);
      let R = cell * mix(vec2<f32>(0.26, 0.24), vec2<f32>(0.5, 0.46), r2.y);
      q += warp.xy * R * 0.75;
      let d = length(q / R);
      let k = max(1.0 - d * d, 0.0);
      H = max(H, k * k * (0.3 + 0.85 * r2.y) * (1.0 + 0.25 * warp.z));
    }
  }
  return H;
}

fn hump(p: vec2<f32>, s: f32) -> f32 {
  let he = max(abs(p.x - HERO_C.x - 5.0), abs(p.y - HERO_C.y));
  let k = ss(21.0, 27.0, he) * ss(62.0, 84.0, s);
  if (k <= 0.0) {
    return 0.0;
  }
  let a = ss(78.0, 205.0, s);
  var H = humpLayer(p, vec2<f32>(17.0, 11.0), 0.4 + 0.45 * a, 601, 0.0);
  H = humpLayer(p + 31.0, vec2<f32>(8.0, 5.5), 0.22 + 0.4 * a, 641, H);
  return H * k;
}

@fragment
fn fs_ground(@builtin(position) fc: vec4<f32>) -> @location(0) vec4<f32> {
  let uv = fc.xy / B.size;
  let p = (uv - 0.5) * MAP_S + MAP_C;
  let pm = bilin(pmTex, uv);
  let s = bilin(shoreTex, shoreUv(p)).x;
  let raw = rawMacro(p);
  let he = max(abs(p.x - HERO_C.x), abs(p.y - HERO_C.y));
  let keep = max(1.0 - ss(27.0, 40.0, he), exp(-sq(pm.y / 9.0)) * ss(28.0, 56.0, s));
  let sh = SEAY + beachH(s) + 0.3 * gn(p / 9.0, 461) * ss(18.0, 34.0, s) + 0.75 * fbm(p / 38.0, 3, 462) * ss(18.0, 52.0, s);
  var r = mix(raw, mix(sh, raw, 0.3), (1.0 - keep) * ss(110.0, 45.0, s));
  r = mix(r, sh, ss(30.0, 14.0, s));
  let e = abs(uv - 0.5);
  r = mix(r, farPlain(p, s), ss(0.36, 0.475, max(e.x, e.y)));
  let flat = mix(r, pm.z + (r - pm.z) * 0.16, exp(-sq(pm.y / 4.8)));
  let h = max(mix(flat, r, ss(36.0, 20.0, s)) + hump(p, s), SEAY - 9.5);
  return vec4<f32>(h, 0.0, 0.0, 1.0);
}

// height, gradient and how open each hollow is to the sky
@fragment
fn fs_macro(@builtin(position) fc: vec4<f32>) -> @location(0) vec4<f32> {
  let n = i32(B.size);
  let c = vec2<i32>(fc.xy);
  let h = textureLoad(srcA, c, 0).x;
  let hx = textureLoad(srcA, clamp(c + vec2<i32>(1, 0), vec2<i32>(0), vec2<i32>(n - 1)), 0).x - textureLoad(srcA, clamp(c - vec2<i32>(1, 0), vec2<i32>(0), vec2<i32>(n - 1)), 0).x;
  let hz = textureLoad(srcA, clamp(c + vec2<i32>(0, 1), vec2<i32>(0), vec2<i32>(n - 1)), 0).x - textureLoad(srcA, clamp(c - vec2<i32>(0, 1), vec2<i32>(0), vec2<i32>(n - 1)), 0).x;
  let w = 2.0 * MAP_S / B.size;
  let uv = fc.xy / B.size;
  var a = 0.0;
  for (var i = 0; i < 16; i++) {
    let t = f32(i) * 2.4;
    let r = (1.0 + f32(i) * 1.1) / B.size;
    a += max(0.0, bilin(srcA, uv + vec2<f32>(cos(t), sin(t)) * r).x - h) / (r * MAP_S);
  }
  return vec4<f32>(h, hx / w, hz / w, 1.0 / (1.0 + a * 0.22));
}

// ---------- hero detail: 1-3 m waves, ragged ripples, fine ripples, lumps ----------
fn cubicMacro(uv: vec2<f32>) -> f32 {
  let n = vec2<f32>(textureDimensions(srcA));
  let t = uv * n - 0.5;
  let f = fract(t);
  let b = vec2<i32>(floor(t));
  var wx: array<f32, 4>;
  var wy: array<f32, 4>;
  wx[0] = (1.0 - f.x) * (1.0 - f.x) * (1.0 - f.x) / 6.0;
  wx[1] = (4.0 - 6.0 * f.x * f.x + 3.0 * f.x * f.x * f.x) / 6.0;
  wx[3] = f.x * f.x * f.x / 6.0;
  wx[2] = 1.0 - wx[0] - wx[1] - wx[3];
  wy[0] = (1.0 - f.y) * (1.0 - f.y) * (1.0 - f.y) / 6.0;
  wy[1] = (4.0 - 6.0 * f.y * f.y + 3.0 * f.y * f.y * f.y) / 6.0;
  wy[3] = f.y * f.y * f.y / 6.0;
  wy[2] = 1.0 - wy[0] - wy[1] - wy[3];
  var s = 0.0;
  for (var j = 0; j < 4; j++) {
    for (var i = 0; i < 4; i++) {
      let c = clamp(b + vec2<i32>(i - 1, j - 1), vec2<i32>(0), vec2<i32>(n) - 1);
      s += textureLoad(srcA, c, 0).x * wx[i] * wy[j];
    }
  }
  return s;
}

fn crest(f: f32, k: f32) -> f32 {
  if (f < k) {
    return pow(f / k, 1.5);
  }
  return 1.0 - ss(k, 1.0, f);
}

@fragment
fn fs_heroH(@builtin(position) fc: vec4<f32>) -> @location(0) vec4<f32> {
  let uv = fc.xy / B.size;
  let p = (uv - 0.5) * HERO_S + HERO_C;
  let h = cubicMacro(mapUv(p));
  let zr = ss(-0.12, 0.22, fbm(p * 0.15, 3, 201));
  let zc = ss(-0.16, 0.24, fbm(p * 0.13 + 7.0, 3, 211));
  let zg = ss(0.02, 0.32, fbm(p * 0.19 + 3.0, 3, 221));
  var d = dune(p, normalize(vec2<f32>(0.42, 0.91)), 2.7, 51) * 0.105 * zc;
  let pr = vec2<f32>(p.x * 0.96 + p.y * 0.28, -p.x * 0.28 + p.y * 0.96) + 9.0;
  d += dune(pr, normalize(vec2<f32>(0.35, 0.94)), 1.15, 57) * 0.045 * mix(0.35, 1.0, zc);
  {
    let r0 = normalize(vec2<f32>(0.38, 0.92));
    let U0 = dot(p, r0);
    let W0 = dot(p, vec2<f32>(r0.y, -r0.x));
    let ph = U0 / 0.40 + 3.1 * fbm(p * 0.40 + 2.0, 2, 161) + 1.05 * fbm(vec2<f32>(W0 * 1.5, U0 * 1.7), 3, 163);
    let f = fract(ph);
    let br = 0.12 + 0.88 * ss(-0.30, 0.24, gn(vec2<f32>(W0 * 0.55, floor(ph) * 0.77 + f * 0.15), 165) + 0.4 * gn(p * 0.8, 166));
    d += crest(f, 0.66) * br * 0.034 * ss(-0.32, 0.10, fbm(p * 0.17 + 21.0, 3, 167));
  }
  {
    let rd = normalize(vec2<f32>(0.30, 0.95));
    let u = dot(p, rd);
    let v = dot(p, vec2<f32>(rd.y, -rd.x));
    let ph = u / 0.255 + 2.3 * fbm(p * 0.62, 3, 61) + 0.55 * fbm(p * 2.3, 3, 63);
    let f = fract(ph);
    let br = ss(-0.30, 0.22, gn(vec2<f32>(v * 1.05, floor(ph) * 0.73 + f * 0.1), 65) + 0.5 * gn(p * 1.7, 66));
    d += crest(f, 0.68) * br * 0.0185 * mix(0.30, 1.0, zr);
  }
  d += fbm(p * 2.6, 4, 71) * mix(0.022, 0.040, zg) + fbm(p * 15.0, 3, 75) * mix(0.0012, 0.009, zg);
  var lump = 0.0;
  let q = p * 7.0;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let c = vec2<i32>(floor(q)) + vec2<i32>(x, y);
      if (h1(vec3<i32>(c, 92)) < 0.025 + 0.40 * zg) {
        let e = length(q - (vec2<f32>(c) + h2(vec3<i32>(c, 91)))) / (0.10 + 0.22 * h1(vec3<i32>(c, 93)));
        lump = max(lump, (1.0 - ss(0.2, 1.0, e)) * (0.3 + 0.7 * h1(vec3<i32>(c, 94))));
      }
    }
  }
  d += lump * 0.013;
  d *= 1.0 - 0.45 * exp(-sq(bilin(pmTex, mapUv(p)).y / 1.5));
  let e = abs(uv - 0.5) * 2.0;
  d *= 1.0 - ss(0.86, 0.985, max(e.x, e.y));
  return vec4<f32>(h + d, 0.0, 0.0, 1.0);
}

// gradient, sky visibility of every trough and the soft shadow from the bright edge of the horizon
@fragment
fn fs_hero(@builtin(position) fc: vec4<f32>) -> @location(0) vec4<f32> {
  let uv = fc.xy / B.size;
  let texel = HERO_S / B.size;
  let e = 1.0 / B.size;
  let h = nearest(srcA, uv).x;
  let gx = nearest(srcA, uv + vec2<f32>(e, 0.0)).x - nearest(srcA, uv - vec2<f32>(e, 0.0)).x;
  let gz = nearest(srcA, uv + vec2<f32>(0.0, e)).x - nearest(srcA, uv - vec2<f32>(0.0, e)).x;
  // A spiral neighborhood estimates sky openness and directional slope.
  // The same height samples serve both, independent of any light path.
  var occlusion = 0.0;
  var slope = 0.0;
  let kd = normalize(KEY.xz);
  for (var i = 0; i < 48; i++) {
    let angle = f32(i) * 2.399963;
    let dir = vec2f(cos(angle), sin(angle));
    let r = 1.6 * texel * pow(4.0 / (1.6 * texel), f32(i) / 47.0);
    let rise = max(0.0, (nearest(srcA, uv + dir * r / HERO_S).x - h) / r);
    occlusion += rise * inverseSqrt(1.0 + rise * rise);
    slope = max(slope, rise * pow(max(0.0, dot(dir, kd)), 8.0));
  }
  let sky = pow(clamp(1.0 - 2.0 * occlusion / 48.0, 0.0, 1.0), 1.25);
  return vec4f(gx / (2.0 * texel), gz / (2.0 * texel), sky, 1.0 - ss(0.02, 0.34, slope));
}

@fragment
fn fs_down(@builtin(position) fc: vec4<f32>) -> @location(0) vec4<f32> {
  let c = vec2<i32>(fc.xy) * 2;
  return (textureLoad(srcA, c, 0) + textureLoad(srcA, c + vec2<i32>(1, 0), 0) + textureLoad(srcA, c + vec2<i32>(0, 1), 0) + textureLoad(srcA, c + vec2<i32>(1, 1), 0)) * 0.25;
}

// ---------- distant relief: beach, black plain, grassy hills, sheer capes ----------
fn lineDist(first: i32, count: i32, p: vec2<f32>) -> f32 {
  var best = 1e18;
  var sgn = 1.0;
  var a = coast[first];
  for (var i = 1; i < count; i++) {
    let c = coast[first + i];
    let ab = c - a;
    let q = p - a;
    let e = q - ab * clamp(dot(q, ab) / dot(ab, ab), 0.0, 1.0);
    let d = dot(e, e);
    if (d < best) {
      best = d;
      sgn = select(-1.0, 1.0, ab.x * q.y - ab.y * q.x > 0.0);
    }
    a = c;
  }
  return sqrt(best) * sgn;
}

@fragment
fn fs_lines(@builtin(position) fc: vec4<f32>) -> @location(0) vec4<f32> {
  let p = (fc.xy / B.size - 0.5) * FAR_S + FAR_C;
  return vec4<f32>(lineDist(0, i32(B.nShore), p), -lineDist(i32(B.nShore), i32(B.nCliff), p), 0.0, 1.0);
}

const CAPE = array<vec3<f32>, 6>(
  vec3<f32>(-30.0, -1640.0, 330.0), vec3<f32>(140.0, -3090.0, 460.0), vec3<f32>(340.0, -5430.0, 620.0),
  vec3<f32>(-370.0, -1000.0, 210.0), vec3<f32>(-545.0, -330.0, 190.0), vec3<f32>(-470.0, -640.0, 110.0));

fn ridge(p_in: vec2<f32>, seed: i32) -> f32 {
  var p = p_in;
  var a = 0.5;
  var s = 0.0;
  var w = 1.0;
  for (var i = 0; i < 3; i++) {
    var n = 1.0 - abs(gn(p, seed + i)) * 1.55;
    n *= n;
    s += a * n * w;
    w = clamp(n * 1.5, 0.0, 1.0);
    p = vec2<f32>(1.6 * p.x - 1.2 * p.y, 1.2 * p.x + 1.6 * p.y);
    a *= 0.5;
  }
  return s;
}

@fragment
fn fs_farForm(@builtin(position) fc: vec4<f32>) -> @location(0) vec4<f32> {
  let uv = fc.xy / B.size;
  let p = (uv - 0.5) * FAR_S + FAR_C;
  let L = bilin(srcA, uv).xy;
  let s = -L.x;
  let plain = farPlain(p, s);
  let big = gn(p / 620.0, 410);
  let mid = gn(p / 260.0, 409);
  let c = L.y + 100.0 * big + 44.0 * mid + 6.0 * gn(p / 110.0, 408);
  var sheer = 0.0;
  for (var i = 0; i < 6; i++) {
    let q = (p - CAPE[i].xy) / CAPE[i].z;
    sheer = max(sheer, exp(-dot(q, q) * 1.6));
  }
  let rag = gn(p / 150.0, 407) + 0.24 * gn(p / 61.0, 405) + 0.05 * gn(p / 24.0, 404);
  sheer = ss(0.34, 0.60, sheer * (0.92 + 0.35 * mid) + 0.34 * rag);
  let cut = 30.0 * (1.0 - abs(gn(p / 118.0, 411)) * 1.6) + 15.0 * (1.0 - abs(gn(p / 46.0, 412)) * 1.6)
    + 7.0 * (1.0 - abs(gn(p / 19.0, 413)) * 1.6) + 3.0 * (1.0 - abs(gn(p / 9.0, 406)) * 1.6);
  var H = (74.0 + 62.0 * ss(-300.0, -1500.0, p.y) + 30.0 * ss(-2300.0, -3200.0, p.y)) * (1.02 + 0.62 * gn(p / 520.0 + 3.7, 415) + 0.20 * gn(p / 190.0, 414));
  H = max(H, 34.0);
  let cs = c - (cut - 26.0) * 0.95;
  var cl = clamp(cs / 26.0, 0.0, 1.0);
  cl = mix(cl, cl * cl * (3.0 - 2.0 * cl), 0.6);
  let ct = c - (cut - 26.0) * 0.16;
  let hs = H * 0.34 * pow(clamp((ct + 165.0) / 167.0, 0.0, 1.0), 1.9) + H * 0.50 * cl + H * 0.24 * (1.0 - exp(-max(cs - 20.0, 0.0) / 230.0));
  let u = clamp((c + 190.0) / 520.0, 0.0, 1.0);
  let hg = H * 1.10 * mix(u * u * (3.0 - 2.0 * u), pow(u, 0.85), 0.30);
  var h = mix(hg, hs, sheer) + ss(20.0, 460.0, c) * 13.0 * fbm(p / 300.0, 3, 416);
  let lava = 5.0 * gn(p / 140.0, 417);
  let k = (h + lava) / 12.5;
  let st = (floor(k) + ss(0.12, 0.72, fract(k))) * 12.5 - lava;
  h = mix(h, st, 0.50 * sheer * ss(0.02, 0.2, cl) * ss(1.0, 0.86, cl));
  h += ss(380.0, 2100.0, c) * (210.0 * ridge(p / 2100.0, 420) - 20.0);
  return vec4<f32>(plain + h, sheer, 0.0, 1.0);
}

// gullies: water cuts the slope downhill, each octave branching from the one before
fn gul(p: vec2<f32>, side: vec2<f32>, seed: i32) -> vec3<f32> {
  let ip = vec2<i32>(floor(p));
  let fp = fract(p);
  var v = vec3<f32>(0.0);
  var wt = 0.0;
  for (var y = -1; y <= 2; y++) {
    for (var x = -1; x <= 2; x++) {
      let o = vec2<i32>(x, y);
      let q = fp - vec2<f32>(o) - (h2(vec3<i32>(ip + o, seed)) - 0.5) * 0.7;
      let w = exp(-dot(q, q) * 2.2);
      let m = dot(q, side) * 6.2831853;
      v += vec3<f32>(cos(m), -sin(m) * side) * w;
      wt += w;
    }
  }
  return v / wt;
}

@fragment
fn fs_far(@builtin(position) fc: vec4<f32>) -> @location(0) vec4<f32> {
  let uv = fc.xy / B.size;
  let p = (uv - 0.5) * FAR_S + FAR_C;
  let e = 11.0 / FAR_S;
  let f = bilin(srcA, uv);
  var h = f.x;
  var g = vec2<f32>(bilin(srcA, uv + vec2<f32>(e, 0.0)).x - bilin(srcA, uv - vec2<f32>(e, 0.0)).x,
                    bilin(srcA, uv + vec2<f32>(0.0, e)).x - bilin(srcA, uv - vec2<f32>(0.0, e)).x) / 22.0;
  let s = -bilin(srcB, uv).x;
  let m = ss(170.0, 330.0, s) * ss(3.0, 14.0, h - SEAY - 3.5);
  if (m > 0.0) {
    var a = 1.0;
    var lam = 260.0;
    var dh = 0.0;
    for (var i = 0; i < 4; i++) {
      let sl = length(g);
      let side = vec2<f32>(-g.y, g.x) / max(sl, 1e-3) * clamp(sl * 2.2, 0.0, 1.0);
      let v = gul(p / lam, side, 700 + i);
      let on = ss(0.10, 0.50, sl) * a;
      dh += (v.x - 0.35) * lam * 0.030 * on;
      g += v.yz * 0.19 * on;
      lam *= 0.50;
      a *= 0.62;
    }
    h += m * dh;
  }
  return vec4<f32>(h, f.y, s, 1.0);
}
