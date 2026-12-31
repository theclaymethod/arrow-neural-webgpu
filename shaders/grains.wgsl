// Every grain belongs to a gust (dust.js); everything about it follows from its index and that gust.
// Shared by the simulation and the dust renderer, which declare the buffers themselves.

struct Gust {
  e0: vec4<f32>,  // birth on the dust clock, origin xyz
  e1: vec4<f32>,  // throw direction, speed
  e2: vec4<f32>,  // jet radius, mass per grain, kind (0 gust, 1 crest at the wingtip, 2 heavy sand, 3 spray), tint
  e3: vec4<f32>,  // path tangent x and z, spacing of this kind along the path, d birth / d metre
};

const WIND: vec2<f32> = vec2<f32>(-2.9, -0.8);
const DUST: f32 = 0.40;
const MIST: f32 = 1.1;
const TEAR: f32 = 0.8;

fn hh(x_in: u32) -> u32 {
  var x = x_in;
  x ^= x >> 16u;
  x *= 0x7feb352du;
  x ^= x >> 15u;
  x *= 0x846ca68bu;
  x ^= x >> 16u;
  return x;
}

fn rnd(i: u32, k: u32) -> f32 {
  return f32(hh(i * 16u + k) & 0xffffffu) / 16777216.0;
}

// Spread without hard limits: far and fast grains just get rarer
fn alongPath(id: u32, g: Gust) -> f32 {
  let q = clamp(rnd(id, 0u), 0.002, 0.998);
  return log(q / (1.0 - q)) * 0.17 * g.e3.z;
}

fn birthOf(id: u32, g: Gust) -> f32 {
  return g.e0.x + alongPath(id, g) * g.e3.w - log(1.0 - 0.98 * rnd(id, 2u)) * 0.022;
}

fn strandOf(id: u32, gust: u32) -> u32 {
  let r = rnd(id, 15u);
  return gust * 64u + u32(r * r * 22.0);
}

fn unitBall(a: f32, b: f32) -> vec3<f32> {
  let ph = a * 6.2831853;
  let cz = b * 2.0 - 1.0;
  let sn = sqrt(max(1.0 - cz * cz, 0.0));
  return vec3<f32>(cos(ph) * sn, cz, sin(ph) * sn);
}

// How far the dust has aged: in a couple of seconds turbulence stirs the shreds into an even haze
fn oldP(a: f32) -> f32 {
  return ss(1.7, 4.2, a);
}

fn shred(p: vec3<f32>) -> f32 {
  return clamp(0.5 + 1.7 * (vnoise3(p) - 0.5) + 0.8 * (vnoise3(p * 2.03 + 11.3) - 0.5), 0.0, 1.0);
}

// Optical mass of a grain: jets within a gust are unequal, and the wind tears an ageing cloud into shreds
fn massP(a: f32, p: vec3<f32>, g: Gust, id: u32, strand: u32, dustT: f32) -> f32 {
  let kind = g.e2.z;
  var st = 1.0;
  var tr = 1.0;
  if (kind < 1.5) {
    if (rnd(id, 16u) < 0.80) {
      let q = rnd(strand, 23u);
      st = 0.55 + 1.35 * q * q;
    }
    let w = p - vec3<f32>(WIND.x, 0.12, WIND.y) * dustT * 0.6;
    let n = shred(w * vec3<f32>(0.48, 0.72, 0.48)) * 0.60 + shred(w * vec3<f32>(1.56, 2.10, 1.56) + 0.4) * 0.40;
    tr = mix(1.0, clamp((n - 0.36) * 3.6, 0.04, 2.0), TEAR * ss(0.15, 1.1, a) * (1.0 - 0.92 * oldP(a)));
  }
  return g.e2.y * st * tr * ss(0.0, 0.03, a) * (1.0 - ss(3.4, 6.9, a)) * exp(-a * select(0.5, 0.24, kind < 1.5));
}
