// The dust (app.js prepends common.wgsl + atmos.wgsl + lit.wgsl + grains.wgsl). Every grain is drawn on its
// own, as in the original: a sharp or soft disc with its own light, shadow, depth of field and shutter blur.
// Grains add optical depth, not colour: post.wgsl turns the sum into extinction, so the plume builds up real body.
// Light comes through deep shadow maps: how much dust lies between a grain and the arrow, the sky and the camera.

@group(0) @binding(9) var<storage, read> particles: array<vec4<f32>>;
@group(0) @binding(10) var<storage, read> gusts: array<Gust>;
@group(0) @binding(14) var<storage, read> gustOf: array<u32>;
@group(1) @binding(0) var depthTex: texture_depth_2d;

const KL: vec4<f32> = vec4<f32>(2.6, 0.5, 1.8, 0.08);  // sky, low sun, the arrow's direct light, scattering inside the cloud
const SUB: u32 = 4u;      // every fourth grain goes into the shadow maps
const EACH: u32 = 14u;    // and every fourteenth leaves a puff of fine haze

const CORNERS = array<vec2<f32>, 6>(
  vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(-1.0, 1.0),
  vec2<f32>(-1.0, 1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0));

fn viewDepth(px: vec2<f32>) -> f32 {
  let n = vec2<f32>(textureDimensions(depthTex));
  return NEAR / max(textureLoad(depthTex, vec2<i32>(clamp(px, vec2<f32>(0.0), n - 1.0)), 0), 1e-7);
}

fn hg(m: f32, g: f32) -> f32 {
  let q = 1.0 + g * g - 2.0 * g * m;
  return (1.0 - g * g) / (q * sqrt(q));
}

// Measured colour of Icelandic black-sand dust: one scattering is nearly neutral, a thick cloud warms slightly
fn dustC(tau: f32) -> vec3<f32> {
  return mix(vec3<f32>(1.006, 1.0, 0.984), vec3<f32>(1.048, 1.0, 0.896), 1.0 - exp(-tau * 0.7));
}

// Approximate the moving lobe with the mean decaying launch velocity and wind
// from cs_step. All grains from a jet share its center and expanding radius.
fn gustLight(p: vec3f, g: Gust, opticalRadius: f32) -> f32 {
  let age = max(U.body.w - g.e0.x, 0.0);
  let flight = 0.06 * (1.0 - exp(-age / 0.06));
  let center = g.e0.yzw + g.e1.xyz * g.e1.w * 0.75 * flight
             + vec3f(WIND.x, 0.12, WIND.y) * (0.6 * age);
  let radius = g.e2.x + g.e1.w * flight + 0.85 * sqrt(age);
  return arrow_particle_light(p, center, radius, opticalRadius, U.camPos.xyz, KEY);
}

fn lightP(p: vec3<f32>, g: Gust, mp: vec4<f32>, alb: vec3<f32>, fine: f32) -> vec3<f32> {
  let th = tauH(p);
  let ts = tauS(p, mp);
  let tk = tauS(p + KEY * 1.1 + vec3<f32>(0.0, 0.25, 0.0), mp);
  let above = p.y - mp.z;
  let open = mix(bilin(macroTex, mapUv(p.xz)).w, 1.0, ss(0.0, 1.4, above));
  let cam = U.camPos.xyz;
  let rv = p - cam;
  let dist = length(rv);
  let rd = rv / dist;
  let kl = normalize(mix(U.body.xyz, U.tip.xyz, exp(-max(U.viewport.z - mp.x - 1.2, 0.0) * 0.35)) - p);
  var LH = 0.0;
  var LT = 0.0;
  for (var i = 0; i < 3; i++) {
    LH += U.segA[i].w * segO(p, U.segA[i].xyz, U.segB[i].xyz);
  }
  for (var i = 3; i < 6; i++) {
    LT += U.segA[i].w * segO(p, U.segA[i].xyz, U.segB[i].xyz);
  }
  LT *= 0.75;
  let dA = length(U.tip.xyz - p);
  let fall = 0.04 + 0.96 / (1.0 + dA * dA * 0.11);
  let mu = dot(rd, kl);
  let ph = mix(0.60 * hg(mu, 0.60) + 0.40 * hg(mu, -0.20), 0.75 * hg(mu, 0.72) + 0.25, fine);
  let mk = dot(rd, KEY);
  let pk = 0.55 * hg(mk, 0.55) + 0.45 * hg(mk, -0.15);
  let tt = th * 0.8;
  let direct = LH * exp(-th * 1.9) + LT * exp(-tt * 1.8);
  let multi = LH * exp(-th * 0.30) + LT * exp(-tt * 0.30);
  let deep = (th * LH + tt * LT) / max(LH + LT, 1e-4);
  let sky = irr(vec3<f32>(0.0, 1.0, 0.0)) * 0.62 + irr(normalize(vec3<f32>(-rd.x, 0.25, -rd.z))) * 0.38;
  // Use the existing optical depths as a proxy for lobe density. The field
  // includes phase and scattering, so it replaces both factors of the key.
  var keyLight = exp(-tk * 0.8) * pk;
  if (U.arrowRight.w > 0.5) {
    keyLight = gustLight(p, g, 0.5 * (ts + tk));
  }
  let S = alb * (sky * dustC(ts) * open * (exp(-ts * 1.35) * 0.93 + 0.07) * KL.x
    + KEYC * dustC(tk) * keyLight * KL.y
    + U.misc.x * fall * LAMP * dustC(deep) * (direct / (1.0 + direct * 0.10) * ph * KL.z + multi * KL.w));
  return air(S, cam, p, dist, rd);
}

// The arrow digs up the lower, brown layer of sand: a fresh burst next to it is warm. Brown grains are heavy and
// settle quickly, what stays up is neutral grey.
fn albP(a: f32, kind: f32, tint: f32, r6: f32, r7: f32, p: vec3<f32>) -> vec3<f32> {
  var c = mix(0.117, 0.107, ss(0.4, 2.4, a)) * mix(0.94, 1.07, tint) * mix(vec3<f32>(1.06, 1.0, 0.90), vec3<f32>(1.12, 1.0, 0.82), tint);
  if (kind > 1.5) {
    c = mix(0.022, 0.060, r7 * r7) * vec3<f32>(1.03, 1.0, 0.94);
  }
  if (kind > 2.5) { return vec3f(0.31, 0.33, 0.34); }
  let d = length(U.tip.xyz - p);
  let fresh = mix(0.62, 1.0, ss(0.02, 0.40, a)) * (1.0 - ss(0.7, 3.4, a)) / (1.0 + d * d * 0.012)
    * mix(0.30, 1.0, ss(42.0, 13.0, length(p - U.camPos.xyz))) * mix(0.72, 1.15, tint);
  return c * mix(vec3<f32>(1.0), vec3<f32>(1.25, 0.950, 0.745), min(fresh, 1.3)) * (0.98 + 0.04 * r6);
}

fn cocOf(z: f32) -> f32 {
  return clamp(abs(1.0 / z - 1.0 / U.lens.x) * 0.045 - 0.0006, 0.0, 0.012);
}

// Screen motion over the shutter, capped
fn shutterMove(p: vec3<f32>, nd: vec2<f32>) -> vec2<f32> {
  let cp = U.prevViewProj * vec4<f32>(p, 1.0);
  if (cp.w <= 0.1) {
    return vec2<f32>(0.0);
  }
  let mv = nd - cp.xy / cp.w;
  return mv * min(1.0, 0.11 / max(length(mv), 1e-5));
}

struct DustOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) @interpolate(flat) S: vec4<f32>,
  @location(2) @interpolate(flat) K: vec4<f32>,
  @location(3) @interpolate(flat) P: vec3<f32>,
  @location(4) @interpolate(flat) X: vec3<f32>,
  @location(5) @interpolate(flat) Y: vec3<f32>,
};

struct DustFrag {
  @location(0) light: vec4<f32>,
  @location(1) depth: vec4<f32>,
};

fn culled() -> DustOut {
  var out: DustOut;
  out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
  return out;
}

// ---------- the grains themselves: dust draws the swirls, sand gives the crispness ----------
@vertex
fn vs_dust(@builtin(vertex_index) vid: u32, @builtin(instance_index) id: u32) -> DustOut {
  let gi = gustOf[id];
  let g = gusts[gi];
  let dustT = U.body.w;
  let a = dustT - birthOf(id, g);
  if (a < 0.0 || a > 4.7) {
    return culled();
  }
  let st = particles[id];
  let p = st.xyz;
  let kind = g.e2.z;
  if (kind > 2.5 && (st.w > 0.5 || a > 1.0)) { return culled(); }
  let c = U.viewProj * vec4<f32>(p, 1.0);
  let z = c.w;
  if (z < 0.35) {
    return culled();
  }
  var nd = c.xy / z;
  if (max(abs(nd.x), abs(nd.y)) > 1.12) {
    return culled();
  }
  let res = U.viewport.xy;
  let ppm = res.y * 0.5 / (U.lens.y * z);
  let r5 = rnd(id, 10u);
  let r6 = rnd(id, 11u);
  let r7 = rnd(id, 12u);
  let grit = kind > 1.5 || rnd(id, 14u) >= 0.74;
  let old = oldP(a);
  var ms = 1.10;
  var rw = (0.017 + 0.034 * sqrt(a)) * (0.55 + 0.9 * r5) + 0.105 * pow(max(a - 1.6, 0.0), 1.25) * (0.6 + 0.8 * r5);
  if (grit) {
    ms = select(0.075, 0.75, kind > 1.5) * (1.0 - old);
    rw = 0.0035 + 0.006 * r5 * r5 * r5;
  }
  if (kind > 2.5) {
    // Fine spray scatters across a soft footprint between the bright drops.
    let fast = ss(7.0, 30.0, U.lens.w);
    rw = select(0.006 + 0.012 * r5, 0.020 + 0.12 * r5 * sqrt(a), r6 < 0.55 + 0.29 * fast);
    ms = 1.0 - ss(0.35, 1.0, a);
  }
  let mk = massP(a, p, g, id, strandOf(id, gi), dustT) * ms * DUST;
  if (mk <= 0.0) {
    return culled();
  }
  let coc = cocOf(z) * res.y;
  if (!grit) {
    let cc = volC(p).c;
    let crowd = pre(volCTex, cc + vec3<f32>(0.0, 0.0, 1.6), NC, 8.0, AC) - pre(volCTex, cc - vec3<f32>(0.0, 0.0, 1.6), NC, 8.0, AC);
    rw = max(rw, sqrt(mk * 0.955 / min(0.008 + 0.09 * crowd, 0.085)) * (0.75 + 0.5 * r5));
  }
  let R = min(sqrt(sq(max(rw * ppm, 1.0)) + coc * coc * 0.30), mix(19.0, 44.0, old) * max(res.y / 1080.0, 1.0));
  let mv = shutterMove(p, nd);
  nd -= mv * (rnd(id, 13u) - 0.5);
  let an = r6 * 6.2831853;
  let center = vec2<f32>(nd.x * 0.5 + 0.5, 0.5 - nd.y * 0.5) * res + vec2<f32>(cos(an), sin(an)) * sqrt(r7) * coc * 0.85;
  // each grain decides its own visibility against the ground, softly, so a crest never cuts the cloud into steps
  let ja = rnd(id, 19u) * 6.2831853;
  let zs = viewDepth(center + vec2<f32>(cos(ja), sin(ja)) * sqrt(rnd(id, 20u)) * 1.7);
  let vis = ss(0.0, 0.03 + z * 0.012 + 0.0009 * z * z, zs - z + 0.02);
  if (vis <= 0.004) {
    return culled();
  }
  var tau = mk * vis * select(1.0, 1.5, kind > 1.5) * (1.0 - ss(2.4, 4.6, a)) * ppm * ppm * 0.954930 / (R * R);
  if (kind > 2.5) {
    tau = min(tau * 1.8, mix(0.10, 0.62, ss(7.0, 30.0, U.lens.w)));
  } else if (!grit) {
    tau = min(tau, 0.16);
  }
  if (st.w > 0.5) {
    tau *= 0.6 * exp(-a * 0.7);
  }
  let mp = bilin(pmTex, mapUv(p.xz));
  var out: DustOut;
  out.S = vec4<f32>(lightP(p, g, mp, albP(a, kind, g.e2.w, r6, r7, p), 0.0), exp(-tauC(p) * 1.15));
  out.K = vec4<f32>(tau, z, R, 0.0);
  let q = CORNERS[vid] * (R + 1.0);
  out.uv = q / R;
  out.pos = vec4<f32>((center + q) / res * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), 0.5, 1.0);
  return out;
}

@fragment
fn fs_dust(in: DustOut) -> DustFrag {
  let k = 1.0 - dot(in.uv, in.uv);
  if (k <= 0.0) {
    discard;
  }
  let t = in.K.x * k * k;
  let w = t * in.S.w;
  return DustFrag(vec4<f32>(in.S.rgb * w, w), vec4<f32>(t, 0.0, 0.0, 0.0));
}

// Reflect a stratified eighth of the simulated plume, spreading its
// optical mass over wider discs to filter the subpixel grains.
@vertex
fn vs_plume(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> DustOut {
  let id = iid * 8u + hh(iid) % 8u;
  let gi = gustOf[id];
  let g = gusts[gi];
  let a = U.body.w - birthOf(id, g);
  if (a < 0.0 || a > 4.6 || (g.e2.z > 2.5 && a > 1.0)) { return culled(); }
  let st = particles[id];
  let p = st.xyz;
  let c = U.viewProj * vec4f(p, 1.0);
  if (st.w > 0.5 || p.y < SEAY || c.w < 0.35 || any(abs(c.xy) > vec2f(c.w * 1.1))) { return culled(); }
  let mass = massP(a, p, g, id, strandOf(id, gi), U.body.w);
  let ppm = U.viewport.y * 0.5 / (U.lens.y * c.w);
  let radius = clamp((0.05 + 0.05 * sqrt(a)) * ppm, 1.5, 28.0);
  let opacity = 1.0 - exp(-8.0 * DUST * mass * sq(ppm / radius) * 0.955);
  let alb = albP(a, g.e2.z, g.e2.w, rnd(id, 11u), rnd(id, 12u), p);
  var out: DustOut;
  out.S = vec4f(lightP(p, g, bilin(pmTex, mapUv(p.xz)), alb, 0.0), opacity);
  out.uv = CORNERS[vid];
  out.pos = c + vec4f(out.uv * radius * 2.0 * c.w / U.viewport.xy, 0.0, 0.0);
  return out;
}

@fragment
fn fs_plume(in: DustOut) -> @location(0) vec4f {
  let a = in.S.a * sq(max(1.0 - dot(in.uv, in.uv), 0.0));
  return vec4f(in.S.rgb * a, a);
}

// ---------- lingering haze: the finest dust that does not settle; soft by nature, so a quarter of the frame ----------
@vertex
fn vs_mist(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> DustOut {
  let id = iid * EACH + hh(iid + 77u) % EACH;
  let gi = gustOf[id];
  let g = gusts[gi];
  let dustT = U.body.w;
  let a = dustT - birthOf(id, g);
  if (a < 0.0 || a > 7.5 || g.e2.z > 1.5) {
    return culled();
  }
  let r5 = rnd(id, 10u);
  var p = particles[id].xyz;
  p += unitBall(rnd(id, 11u), rnd(id, 12u)) * sqrt(rnd(id, 17u)) * (0.08 + 1.15 * (1.0 - exp(-a * 0.55)) + 0.34 * max(a - 1.8, 0.0)) * vec3<f32>(1.0, 0.62, 1.0)
     + vec3<f32>(0.0, 0.12 * a, 0.0);
  let c = U.viewProj * vec4<f32>(p, 1.0);
  let z = c.w;
  if (z < 0.6) {
    return culled();
  }
  var nd = c.xy / z;
  if (max(abs(nd.x), abs(nd.y)) > 1.25) {
    return culled();
  }
  let res = floor(U.viewport.xy / 4.0);
  let scale = max(res.y / 270.0, 1.0);
  let ppm = res.y * 0.5 / (U.lens.y * z);
  let old = oldP(a);
  let rw = (0.12 + 0.29 * sqrt(a) + 0.26 * max(a - 1.6, 0.0)) * (0.45 + 0.95 * r5);
  var coc = cocOf(z) * res.y;
  var R = clamp(sqrt(sq(rw * ppm) + coc * coc), 1.4, mix(24.0, 38.0, old) * scale);
  let mm = g.e2.y * f32(EACH) * MIST * DUST;
  R = max(R, min(sqrt(mm * 0.955 / 0.09) * ppm, 34.0 * scale));
  let mv = shutterMove(p, nd);
  coc += min(length(mv * res) * 0.25, 5.0);
  nd -= mv * (rnd(id, 13u) - 0.5);
  let mp = bilin(pmTex, mapUv(p.xz));
  var m = mm * ss(0.05, 0.55, a) * (1.0 - ss(3.2, 7.4, a)) * ss(0.2, 1.4, U.viewport.z - mp.x) * ss(0.6, 2.5, z);
  let cc = volC(p).c;
  let crowd = pre(volCTex, cc + vec3<f32>(0.0, 0.0, 2.0), NC, 8.0, AC) - pre(volCTex, cc - vec3<f32>(0.0, 0.0, 2.0), NC, 8.0, AC);
  // inside the thick of it haze is invisible, it lives at the edges
  m *= 0.10 + 0.90 * exp(-crowd * 2.6);
  if (m <= 0.0) {
    return culled();
  }
  var out: DustOut;
  out.S = vec4<f32>(lightP(p, g, mp, vec3<f32>(0.1070, 0.1055, 0.1130), 1.0), exp(-tauC(p) * 0.9));
  out.K = vec4<f32>(min(m * ppm * ppm * 0.954930 / (R * R), 0.5), z, R, old);
  let f = normalize(p - U.camPos.xyz);
  let x = normalize(cross(f, vec3<f32>(0.0, 1.0, 0.0)));
  out.P = p - vec3<f32>(WIND.x, 0.1, WIND.y) * dustT * 0.55;
  out.X = x * R / ppm;
  out.Y = cross(x, f) * R / ppm;
  let center = vec2<f32>(nd.x * 0.5 + 0.5, 0.5 - nd.y * 0.5) * res;
  let q = CORNERS[vid] * (R + 1.0);
  out.uv = q / R;
  out.pos = vec4<f32>((center + q) / res * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), 0.5, 1.0);
  return out;
}

@fragment
fn fs_mist(in: DustOut) -> DustFrag {
  let k = 1.0 - dot(in.uv, in.uv);
  if (k <= 0.0) {
    discard;
  }
  let rg = 0.45 + in.K.y * 0.10;
  let s = ss(-0.35 * rg, rg, viewDepth(in.pos.xy * 4.0) - in.K.y);
  if (s <= 0.0) {
    discard;
  }
  // ragged by a 3D noise that drifts with the wind
  let q = in.P + in.X * in.uv.x - in.Y * in.uv.y;
  let n = shred(q * vec3<f32>(1.26, 1.86, 1.26));
  let t = in.K.x * k * k * s * mix(clamp((n - 0.38) * 4.4, 0.0, 2.4), 0.72 + 0.36 * n, in.K.w * 0.94);
  let w = t * in.S.w;
  return DustFrag(vec4<f32>(in.S.rgb * w, w), vec4<f32>(t, 0.0, 0.0, 0.0));
}

// ---------- deep shadow maps: grains splat their mass into layered maps, post.wgsl sums the layers ----------
struct VolOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) @interpolate(flat) M: f32,
  @location(1) @interpolate(flat) P: vec2<f32>,
  @location(2) @interpolate(flat) B: vec4<f32>,
};

fn volCulled() -> VolOut {
  var out: VolOut;
  out.pos = vec4<f32>(2.0, 2.0, 2.0, 1.0);
  return out;
}

fn volSplat(vid: u32, iid: u32, kind: i32) -> VolOut {
  let id = iid * SUB + hh(iid) % SUB;
  let gi = gustOf[id];
  let g = gusts[gi];
  let dustT = U.body.w;
  let a = dustT - birthOf(id, g);
  if (a < 0.0 || a > 7.2) {
    return volCulled();
  }
  let st = particles[id];
  if (st.w > 0.5) {
    return volCulled();
  }
  let p = st.xyz;
  var cell: VolCell;
  var n = NC;
  var tc = 8.0;
  var atlas = AC;
  if (kind == 0) {
    if ((U.viewProj * vec4<f32>(p, 1.0)).w < 0.3) {
      return volCulled();
    }
    cell = volC(p);
  } else if (kind == 1) {
    cell = volH(p);
    n = NH;
    atlas = AH;
  } else {
    let m = bilin(pmTex, mapUv(p.xz));
    if (m.x > U.viewport.z + 0.5) {
      return volCulled();
    }
    cell = volS(p, m);
    n = NS;
    tc = 4.0;
    atlas = AS;
  }
  let c = cell.c;
  if (min(c.x, c.y) < 0.0 || max(c.x, c.y) > 1.0 || c.z >= n.z) {
    return volCulled();
  }
  let layer = clamp(floor(c.z + rnd(id, 9u) - 0.5), 0.0, n.z - 1.0);
  let tile = vec2<f32>(layer % tc, floor(layer / tc)) * n.xy;
  var out: VolOut;
  out.B = vec4<f32>(tile, tile + n.xy);
  out.P = tile + clamp(c.xy * n.xy, vec2<f32>(1.0), n.xy - 1.0);
  out.M = min(massP(a, p, g, id, strandOf(id, gi), dustT) * f32(SUB) * DUST / cell.area, 50.0);
  out.pos = vec4<f32>((out.P + CORNERS[vid] * 2.0) / atlas * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), 0.5, 1.0);
  return out;
}

@vertex
fn vs_volC(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VolOut {
  return volSplat(vid, iid, 0);
}

@vertex
fn vs_volH(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VolOut {
  return volSplat(vid, iid, 1);
}

@vertex
fn vs_volS(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> VolOut {
  return volSplat(vid, iid, 2);
}

@fragment
fn fs_vol(in: VolOut) -> @location(0) vec4<f32> {
  let f = in.pos.xy;
  if (f.x < in.B.x || f.y < in.B.y || f.x > in.B.z || f.y > in.B.w) {
    discard;
  }
  let q = abs(f - in.P);
  let w = mix(0.75 - q * q, 0.5 * (1.5 - q) * (1.5 - q), step(vec2<f32>(0.5), q)) * step(q, vec2<f32>(1.5));
  return vec4<f32>(in.M * w.x * w.y, 0.0, 0.0, 0.0);
}
