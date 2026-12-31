// Shared by every scene module (app.js prepends this file): frame uniforms, the original's integer-hash
// gradient noise, and the constants of its lighting rig. Module-specific bindings are declared per file.

struct SceneUniforms {
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  prevViewProj: mat4x4<f32>,
  camPos: vec4<f32>,        // xyz, w = wall time
  arrowPos: vec4<f32>,      // xyz = arrow frame origin, w = flow phase 0..1
  arrowFwd: vec4<f32>,      // xyz = T, w = dust-clock dt for this step
  arrowRight: vec4<f32>,    // xyz = B, w = neural dust lighting enabled
  arrowUp: vec4<f32>,       // xyz = U, w = particle count
  viewport: vec4<f32>,      // width, height, path s of the arrow, path step
  misc: vec4<f32>,          // glow, trail length, camera yaw, ground fan half-angle
  tip: vec4<f32>,           // xyz = lower wingtip, w = world time
  body: vec4<f32>,          // xyz = arrow body, w = dust time
  lens: vec4<f32>,          // focus distance, tan(fov/2), launch s, arrow speed m/s
  segA: array<vec4<f32>, 6>,// light segments on the arrow and its trail: start, w = strength per metre
  segB: array<vec4<f32>, 6>,// end
  mirrorVP: mat4x4<f32>,
  spray: vec4f,             // world shutter interval, mirrored, foot offset, mist count
};

const PATH_N: u32 = 1024u;
const ARROW_H: f32 = 1.3;
const SEAY: f32 = -3.0;
const MAP_C: vec2<f32> = vec2<f32>(30.0, -150.0);
const MAP_S: f32 = 384.0;
const SHORE_S: f32 = 1536.0;
const HERO_C: vec2<f32> = vec2<f32>(6.0, -8.0);
const HERO_S: f32 = 56.0;
const FAR_C: vec2<f32> = vec2<f32>(-2400.0, -1800.0);
const FAR_S: f32 = 9216.0;
const EMIT: f32 = 1.18;
// Near plane of the reversed, infinite projection: view distance = NEAR / depth
const NEAR: f32 = 0.1;

// Dusk rig of the original: soft key from the bright band over the sea, arrow lamp a touch warmer than the sky
const KEY: vec3<f32> = vec3<f32>(0.5347, 0.1898, -0.8234);
const KEYC: vec3<f32> = vec3<f32>(0.905, 0.916, 0.910);
const LAMP: vec3<f32> = vec3<f32>(1.0, 0.985, 0.955);
const IRR_UP: vec3<f32> = vec3<f32>(0.1571, 0.1881, 0.2155);
const FOG_TINT: vec3<f32> = vec3<f32>(0.86, 0.90, 0.95);

// smoothstep that is also defined for descending edges
fn ss(a: f32, b: f32, x: f32) -> f32 {
  let t = clamp((x - a) / (b - a), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

fn sq(x: f32) -> f32 {
  return x * x;
}

fn hu(v_in: vec3<u32>) -> u32 {
  var v = v_in * 1664525u + 1013904223u;
  v.x += v.y * v.z;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  v ^= v >> vec3<u32>(16u);
  v.x += v.y * v.z;
  return v.x ^ (v.x >> 15u);
}

fn h1(p: vec3<i32>) -> f32 {
  return f32(hu(vec3<u32>(p + vec3<i32>(32768))) & 0xffffffu) / 16777215.0;
}

fn h2(p: vec3<i32>) -> vec2<f32> {
  return vec2<f32>(h1(p), h1(p + vec3<i32>(91, 17, 53)));
}

fn gn(p: vec2<f32>, seed: i32) -> f32 {
  let i = vec2<i32>(floor(p));
  let f = fract(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  var r: array<f32, 4>;
  for (var k = 0; k < 4; k++) {
    let o = vec2<i32>(k & 1, k >> 1);
    let a = h1(vec3<i32>(i + o, seed)) * 6.2831853;
    r[k] = dot(vec2<f32>(cos(a), sin(a)), f - vec2<f32>(o));
  }
  return mix(mix(r[0], r[1], u.x), mix(r[2], r[3], u.x), u.y) * 1.5;
}

fn fbm(p_in: vec2<f32>, oct: i32, seed: i32) -> f32 {
  var p = p_in;
  var a = 0.5;
  var s = 0.0;
  for (var i = 0; i < oct; i++) {
    s += a * gn(p, seed + i);
    p *= 2.0;
    a *= 0.5;
  }
  return s;
}

// Dune wave: long windward slope, short steep lee
fn dune(p: vec2<f32>, dir: vec2<f32>, wl: f32, seed: i32) -> f32 {
  let w = vec2<f32>(fbm(p / wl * 0.42, 2, seed), fbm(p / wl * 0.42 + 9.3, 2, seed + 7)) * wl * 1.25;
  let f = fract(dot(p + w, dir) / wl);
  var c = 1.0 - ss(0.74, 1.0, f);
  if (f < 0.74) {
    c = pow(f / 0.74, 1.7) * (1.4 - 0.4 * f / 0.74);
  }
  let amp = ss(-0.12, 0.42, fbm(p / wl * 0.62 + 3.1, 3, seed + 3));
  return min(c, 1.0) * amp;
}

fn beachH(s: f32) -> f32 {
  if (s < 0.0) {
    return max(s * 0.05, -9.0);
  }
  return 0.046 * min(s, 24.0) + 0.85 * ss(15.0, 48.0, s) + 0.5 * (1.0 - exp(-max(s - 20.0, 0.0) / 50.0)) + 0.0068 * min(s, 520.0);
}

fn farPlain(p: vec2<f32>, s: f32) -> f32 {
  let far = ss(30.0, 240.0, s);
  return SEAY + beachH(s) + far * (3.6 * fbm(p / 230.0, 4, 401) + fbm(p / 64.0, 3, 402));
}

// Manual bilinear fetch for the 32-bit float lookup maps (not filterable on every adapter)
fn bilin(t: texture_2d<f32>, uv: vec2<f32>) -> vec4<f32> {
  let n = vec2<f32>(textureDimensions(t));
  let q = clamp(uv * n - 0.5, vec2<f32>(0.0), n - 1.001);
  let i = vec2<i32>(floor(q));
  let f = q - floor(q);
  let a = textureLoad(t, i, 0);
  let b = textureLoad(t, i + vec2<i32>(1, 0), 0);
  let c = textureLoad(t, i + vec2<i32>(0, 1), 0);
  let d = textureLoad(t, i + vec2<i32>(1, 1), 0);
  return mix(mix(a, b, f.x), mix(c, d, f.x), f.y);
}

fn heroUv(p: vec2<f32>) -> vec2<f32> {
  return (p - HERO_C) / HERO_S + 0.5;
}

fn farUv(p: vec2<f32>) -> vec2<f32> {
  return (p - FAR_C) / FAR_S + 0.5;
}

fn shoreUv(p: vec2<f32>) -> vec2<f32> {
  return (p - MAP_C) / SHORE_S + 0.5;
}

fn mapUv(p: vec2<f32>) -> vec2<f32> {
  return (p - MAP_C) / MAP_S + 0.5;
}

fn inMap(p: vec2<f32>) -> f32 {
  let e = abs(mapUv(p) - 0.5);
  return 1.0 - ss(0.47, 0.495, max(e.x, e.y));
}

// Light of a glowing segment A-B on a surface at P with normal N, integrated analytically
fn segN(P: vec3<f32>, N: vec3<f32>, A: vec3<f32>, B: vec3<f32>) -> f32 {
  let a = A - P;
  var d = B - A;
  let l = length(d);
  d /= l;
  let s0 = dot(a, d);
  let s1 = s0 + l;
  let h = a - s0 * d;
  let h2 = dot(h, h) + 0.012;
  let r0 = inverseSqrt(h2 + s0 * s0);
  let r1 = inverseSqrt(h2 + s1 * s1);
  return max(0.0, dot(N, h) / h2 * (s1 * r1 - s0 * r0) - dot(N, d) * (r1 - r0));
}

// The same segment seen by a grain floating in the air: no normal
fn segO(P: vec3<f32>, A: vec3<f32>, B: vec3<f32>) -> f32 {
  let a = A - P;
  var d = B - A;
  let l = length(d);
  d /= l;
  let s0 = dot(a, d);
  let s1 = s0 + l;
  let h = sqrt(dot(a, a) - s0 * s0 + 0.03);
  return (atan(s1 / h) - atan(s0 / h)) / h;
}

// Cheap tiling 3D value noise for ragged dust and drifting ground fog
fn hash31(p: vec3<f32>) -> f32 {
  var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
  q += dot(q, q.yxz + 33.33);
  return fract((q.x + q.y) * q.z);
}

fn vnoise3(p: vec3<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(hash31(i), hash31(i + vec3<f32>(1.0, 0.0, 0.0)), u.x),
        mix(hash31(i + vec3<f32>(0.0, 1.0, 0.0)), hash31(i + vec3<f32>(1.0, 1.0, 0.0)), u.x), u.y),
    mix(mix(hash31(i + vec3<f32>(0.0, 0.0, 1.0)), hash31(i + vec3<f32>(1.0, 0.0, 1.0)), u.x),
        mix(hash31(i + vec3<f32>(0.0, 1.0, 1.0)), hash31(i + vec3<f32>(1.0, 1.0, 1.0)), u.x), u.y),
    u.z);
}
