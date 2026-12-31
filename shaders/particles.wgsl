// Dust simulation (app.js prepends common.wgsl + grains.wgsl). A grain is thrown by its gust, loses that speed to
// the air within a few centimetres and is then carried by the air itself: the coastal wind, divergence-free
// eddies, and the air the arrow stirs up. That last part is the original's 160 MiB fluid simulation distilled
// into a 5 KiB INT8 FiLM-looped network (scripts/distill_air.py), evaluated here per grain in path coordinates.

struct SimParams {
  arrowPos: vec4<f32>,   // xyz = arrow frame origin, w = flow phase 0..1
  arrowFwd: vec4<f32>,   // xyz = T, w = dust clock at the start of this step
  arrowRight: vec4<f32>, // xyz = B, w = dust clock at its end
  arrowUp: vec4<f32>,    // xyz = U, w = flow mode (0 neural, 1 analytic)
  misc: vec4<f32>,       // exclusive end grain, strength of the analytic wake, first grain
  path: vec4<f32>,       // arrow's distance along the path, path step
  netCenter: vec4<f32>,  // centre of the network's input box, w = asinh scale to the side of the path
  netHalf: vec4<f32>,    // its half-size, w = asinh scale along the path
  boxOrg: vec4<f32>,     // world box the stirred air was simulated in
  boxSize: vec4<f32>,
};

// Aligned spatial weights of film_loop_40x2 (packed into vec4<f32> in JS at load time):
//   win: 40 rows x 6 vec4 (padded from 21 -> 24)  = 240 vec4  [offset 0]
//   bin: 10 vec4 (40 floats)                       =  10 vec4  [offset 240]
//   wl1: 40 rows x 10 vec4 (40 floats)             = 400 vec4  [offset 250]
//   bl1: 10 vec4 (40 floats)                       =  10 vec4  [offset 650]
//   wl2: 40 rows x 10 vec4 (40 floats)             = 400 vec4  [offset 660]
//   bl2: 10 vec4 (40 floats)                       =  10 vec4  [offset 1060]
//   wo:   3 rows x 10 vec4 (40 floats)             =  30 vec4  [offset 1070]
//   bo:   1 vec4 (3 floats + pad)                  =   1 vec4  [offset 1100]
//   Total: 1101 vec4 = 17,616 bytes (17.20 KiB runtime uniform buffer; 5,123 bytes INT8 including scales on disk)
struct NeuralWeights {
  win: array<vec4<f32>, 240>,
  bin: array<vec4<f32>, 10>,
  wl1: array<vec4<f32>, 400>,
  bl1: array<vec4<f32>, 10>,
  wl2: array<vec4<f32>, 400>,
  bl2: array<vec4<f32>, 10>,
  wo:  array<vec4<f32>, 30>,
  bo:  vec4<f32>,
};

// Per-frame FiLM modulation precomputed once on CPU from wt @ [sin(2pi t), cos(2pi t), sin(4pi t), cos(4pi t)] + bt
// 2 loops x 2 (gamma, beta) x 10 vec4 = 40 vec4 (640 bytes)
struct FilmParams {
  gb: array<vec4<f32>, 40>,
};

@group(0) @binding(0) var<uniform> SIM: SimParams;
@group(0) @binding(1) var<storage, read_write> particles: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> gusts: array<Gust>;
@group(0) @binding(3) var<storage, read> gustOf: array<u32>;
@group(0) @binding(4) var macroTex: texture_2d<f32>;
@group(0) @binding(5) var<uniform> W: NeuralWeights;
@group(0) @binding(6) var<uniform> FILM: FilmParams;
@group(0) @binding(7) var curlTex: texture_3d<f32>;
@group(0) @binding(8) var wrapSamp: sampler;
@group(0) @binding(9) var pmTex: texture_2d<f32>;
@group(0) @binding(10) var<storage, read> pathData: array<vec4<f32>>;

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;
const VEL_SCALE: f32 = 12.0;
const DOMAIN_MIN: vec3<f32> = vec3<f32>(-7.5, -2.8, -16.0);
const DOMAIN_MAX: vec3<f32> = vec3<f32>( 7.5,  3.8,   4.5);
const DOMAIN_CENTER: vec3<f32> = vec3<f32>(0.0, 0.5, -5.75);
const DOMAIN_HALF: vec3<f32> = vec3<f32>(7.5, 3.3, 10.25);

fn silu4(x: vec4<f32>) -> vec4<f32> {
  return x / (vec4<f32>(1.0) + exp(-x));
}

// ---------- Neural Flow Field Evaluation: film_loop_40x2 ----------
fn evalNeuralWake(localPos: vec3<f32>) -> vec3<f32> {
  // Exact 21-dim spatial Fourier encoding matching distill_air.py (padded to 6 vec4 = 24)
  let n = clamp((localPos - SIM.netCenter.xyz) / SIM.netHalf.xyz, vec3<f32>(-1.0), vec3<f32>(1.0));
  let p1 = n * PI;
  let p2 = n * TAU;
  let p4 = n * (4.0 * PI);

  let s1 = sin(p1);
  let c1 = cos(p1);
  let s2 = sin(p2);
  let c2 = cos(p2);
  let s4 = sin(p4);
  let c4 = cos(p4);

  let xs0 = vec4<f32>(n.x,  n.y,  n.z,  s1.x);
  let xs1 = vec4<f32>(s1.y, s1.z, c1.x, c1.y);
  let xs2 = vec4<f32>(c1.z, s2.x, s2.y, s2.z);
  let xs3 = vec4<f32>(c2.x, c2.y, c2.z, s4.x);
  let xs4 = vec4<f32>(s4.y, s4.z, c4.x, c4.y);
  let xs5 = vec4<f32>(c4.z, 0.0,  0.0,  0.0);

  // Layer 0: win (40 x 24 padded) + bin -> silu
  var h: array<vec4<f32>, 10>;
  for (var g = 0u; g < 10u; g++) {
    let base = g * 24u;
    var v = W.bin[g];
    let r0 = base;
    let r1 = base + 6u;
    let r2 = base + 12u;
    let r3 = base + 18u;
    v.x += dot(W.win[r0 + 0u], xs0) + dot(W.win[r0 + 1u], xs1) + dot(W.win[r0 + 2u], xs2) + dot(W.win[r0 + 3u], xs3) + dot(W.win[r0 + 4u], xs4) + dot(W.win[r0 + 5u], xs5);
    v.y += dot(W.win[r1 + 0u], xs0) + dot(W.win[r1 + 1u], xs1) + dot(W.win[r1 + 2u], xs2) + dot(W.win[r1 + 3u], xs3) + dot(W.win[r1 + 4u], xs4) + dot(W.win[r1 + 5u], xs5);
    v.z += dot(W.win[r2 + 0u], xs0) + dot(W.win[r2 + 1u], xs1) + dot(W.win[r2 + 2u], xs2) + dot(W.win[r2 + 3u], xs3) + dot(W.win[r2 + 4u], xs4) + dot(W.win[r2 + 5u], xs5);
    v.w += dot(W.win[r3 + 0u], xs0) + dot(W.win[r3 + 1u], xs1) + dot(W.win[r3 + 2u], xs2) + dot(W.win[r3 + 3u], xs3) + dot(W.win[r3 + 4u], xs4) + dot(W.win[r3 + 5u], xs5);
    h[g] = silu4(v);
  }

  // Looped FiLM-modulated residual block (K = 2 loops sharing wl1/wl2!)
  var t: array<vec4<f32>, 10>;
  var tmp: array<vec4<f32>, 10>;
  for (var k = 0u; k < 2u; k++) {
    let gOff = k * 20u;
    let bOff = k * 20u + 10u;
    for (var g = 0u; g < 10u; g++) {
      t[g] = h[g] * (vec4<f32>(1.0) + FILM.gb[gOff + g]) + FILM.gb[bOff + g];
    }
    // wl1 + bl1 -> silu
    for (var g = 0u; g < 10u; g++) {
      let base = g * 40u;
      let v = W.bl1[g];
      var s0 = 0.0;
      var s1a = 0.0;
      var s2a = 0.0;
      var s3a = 0.0;
      for (var j = 0u; j < 10u; j++) {
        let rj = t[j];
        s0  += dot(W.wl1[base + j], rj);
        s1a += dot(W.wl1[base + 10u + j], rj);
        s2a += dot(W.wl1[base + 20u + j], rj);
        s3a += dot(W.wl1[base + 30u + j], rj);
      }
      tmp[g] = silu4(v + vec4<f32>(s0, s1a, s2a, s3a));
    }
    // wl2 + bl2 -> residual add onto h -> silu
    for (var g = 0u; g < 10u; g++) {
      let base = g * 40u;
      let v = W.bl2[g];
      var s0 = 0.0;
      var s1a = 0.0;
      var s2a = 0.0;
      var s3a = 0.0;
      for (var j = 0u; j < 10u; j++) {
        let tj = tmp[j];
        s0  += dot(W.wl2[base + j], tj);
        s1a += dot(W.wl2[base + 10u + j], tj);
        s2a += dot(W.wl2[base + 20u + j], tj);
        s3a += dot(W.wl2[base + 30u + j], tj);
      }
      h[g] = silu4(h[g] + v + vec4<f32>(s0, s1a, s2a, s3a));
    }
  }

  // Output linear head: wo (3 x 40) + bo
  var ox = W.bo.x;
  var oy = W.bo.y;
  var oz = W.bo.z;
  for (var j = 0u; j < 10u; j++) {
    let hj = h[j];
    ox += dot(W.wo[j], hj);
    oy += dot(W.wo[10u + j], hj);
    oz += dot(W.wo[20u + j], hj);
  }
  return vec3<f32>(ox, oy, oz) * VEL_SCALE;
}

// ---------- Analytic Ground-Truth Wake Fallback ----------
fn evalAnalyticWake(p: vec3<f32>, t01: f32) -> vec3<f32> {
  let x = p.x;
  let y = p.y;
  let z = p.z;
  let phase = t01 * TAU;

  let distBack = max(0.0, 1.45 - z);
  let wakeEnv = smoothstep(2.9, 0.4, z) * exp(-0.045 * distBack);

  // Bow shock deflection
  let dzTip = z - 1.35;
  let rTip2 = x * x + y * y + dzTip * dzTip + 0.32;
  let bow = 9.5 * exp(-0.75 * rTip2) * smoothstep(-0.4, 1.2, z);
  let invR = inverseSqrt(rTip2);
  var vx = bow * x * invR * 1.35;
  var vy = bow * y * invR * 1.10;
  var vz = bow * (dzTip * invR - 0.55);

  // Counter-rotating trailing vortices
  let spread = 0.48 + 0.195 * pow(distBack, 0.85);
  let swayX = 0.38 * sin(0.58 * distBack - phase) * smoothstep(0.0, 4.0, distBack);
  let liftY = -0.14 * pow(distBack, 0.55) + 0.24 * cos(0.45 * distBack - phase) * smoothstep(0.0, 3.0, distBack);
  let coreR = 0.62 + 0.115 * distBack;
  let coreR2 = coreR * coreR;
  let gamma = 14.5 * smoothstep(2.0, -0.5, z) * exp(-0.068 * distBack);

  for (var s = -1; s <= 1; s += 2) {
    let sign = f32(s);
    let dx = x - (sign * spread + swayX);
    let dy = y - liftY;
    let r2 = dx * dx + dy * dy + 0.04;
    let swirl = sign * gamma * (1.0 - exp(-r2 / coreR2)) / r2;
    vx += -dy * swirl;
    vy += dx * swirl;
    let coreJet = exp(-r2 / (coreR2 * 1.25));
    vz += -4.2 * coreJet * wakeEnv;
  }

  // Von Karman eddy street
  let eddyPhase = 0.68 * distBack - phase;
  let eddyEnv = smoothstep(0.4, -2.0, z) * exp(-0.055 * distBack);
  let ex = x - 0.85 * sin(eddyPhase);
  let ey = y - (-0.25 + 0.38 * cos(eddyPhase * 2.0 + 0.6));
  let er2 = ex * ex + ey * ey + 0.35;
  let ec = 6.2 * sin(eddyPhase) * exp(-0.32 * er2) * eddyEnv;
  vx += -ey * ec * 1.1;
  vy += ex * ec * 1.35 + 1.8 * cos(eddyPhase) * exp(-0.28 * er2) * eddyEnv;
  vz += -2.8 * exp(-0.28 * er2) * eddyEnv;

  // Ground-effect rooster-tail dust curl
  let groundBand = exp(-0.55 * (y + 1.35) * (y + 1.35));
  let sandEnv = smoothstep(2.2, -0.5, z) * exp(-0.05 * distBack) * groundBand;
  let latPush = tanh(x * 0.72) * exp(-0.065 * x * x);
  let rooster = exp(-0.42 * pow(abs(x) - (1.45 + 0.16 * distBack), 2.0));
  vx += 5.8 * latPush * sandEnv;
  vy += (4.6 * rooster + 1.2 * exp(-0.25 * x * x)) * sandEnv;
  vz += (-2.2 - 1.5 * rooster) * sandEnv;

  // Lightweight divergence-free curl turbulence
  let px = x * 0.48;
  let py = y * 0.55;
  let pz = z * 0.34;
  let turbAmp = 0.24 + 0.76 * smoothstep(3.2, -1.5, z) * exp(-0.025 * distBack);
  let cvx = sin(0.9 * px + phase + 2.1) * (-sin(0.75 * py - 2.1) * 0.41) - cos(0.65 * pz - phase + 1.3) * 0.22 * cos(0.9 * px + 1.3);
  let cvy = sin(0.75 * py + phase + 0.2) * (-sin(0.65 * pz - 0.2) * 0.22) - cos(0.9 * px + phase + 2.1) * 0.43 * cos(0.75 * py - 2.1);
  let cvz = sin(0.65 * pz - phase + 1.3) * (-sin(0.9 * px + 1.3) * 0.43) - cos(0.75 * py + phase + 0.2) * 0.41 * cos(0.65 * pz - 0.2);
  vx += cvx * 2.1 * turbAmp;
  vy += cvy * 2.1 * turbAmp;
  vz += cvz * 2.1 * turbAmp;

  // Slipstream draft
  let slip = exp(-0.45 * (x * x + y * y)) * smoothstep(1.8, -0.2, z) * exp(-0.09 * distBack);
  vz += -5.5 * slip;
  vy += 0.9 * slip * sin(0.5 * distBack - phase);

  let n = (p - DOMAIN_CENTER) / DOMAIN_HALF;
  let b = max(max(abs(n.x), abs(n.y)), abs(n.z));
  let taper = smoothstep(1.02, 0.78, b);
  return vec3<f32>(vx, vy, vz) * taper;
}

fn curl(p: vec3<f32>) -> vec3<f32> {
  return textureSampleLevel(curlTex, wrapSamp, p, 0.0).xyz;
}

fn groundH(p: vec2<f32>) -> f32 {
  return bilin(macroTex, mapUv(p)).x;
}

struct Air {
  v: vec3<f32>,     // air velocity at the point
  wake: vec3<f32>,  // the part of it stirred by the arrow
  inBox: f32,
};

fn asinh1(x: f32) -> f32 {
  return sign(x) * log(abs(x) + sqrt(x * x + 1.0));
}

// Stirred air trails the arrow, so the network sees a point as (offset to the side of the path, height above
// the road, distance ahead of the arrow) and answers in the same frame.
fn neuralAir(p: vec3<f32>) -> vec3<f32> {
  let m = bilin(pmTex, mapUv(p.xz));
  let f = clamp(m.x / SIM.path.y, 0.0, f32(PATH_N - 2u) - 0.001);
  let i = u32(floor(f));
  let t4 = mix(pathData[PATH_N + i], pathData[PATH_N + i + 1u], fract(f));
  let T = normalize(vec3<f32>(t4.x, 0.0, t4.z));
  let side = vec3<f32>(T.z, 0.0, -T.x);
  let flow = evalNeuralWake(vec3<f32>(asinh1(m.y / SIM.netCenter.w), p.y - m.z, asinh1((m.x - SIM.path.x) / SIM.netHalf.w)));
  return side * flow.x + vec3<f32>(0.0, flow.y, 0.0) + T * flow.z;
}

fn airAt(p: vec3<f32>, gy: f32) -> Air {
  var wake = vec3<f32>(0.0);
  var inBox = 0.0;
  if (SIM.arrowUp.w < 0.5) {
    let q = (p - SIM.boxOrg.xyz) / SIM.boxSize.xyz;
    var e = min(q, 1.0 - q) * SIM.boxSize.xyz;
    e.y = SIM.boxSize.y * (1.0 - q.y);
    inBox = ss(0.0, 2.0, min(min(e.x, e.z), e.y));
    if (inBox > 0.0) {
      wake = neuralAir(p) * inBox;
    }
  } else {
    let rel = p - SIM.arrowPos.xyz;
    let local = vec3<f32>(dot(rel, SIM.arrowRight.xyz), dot(rel, SIM.arrowUp.xyz), dot(rel, SIM.arrowFwd.xyz));
    let e = min(local - DOMAIN_MIN, DOMAIN_MAX - local);
    inBox = ss(0.0, 2.0, min(min(e.x, e.z), e.y * 2.0));
    if (inBox > 0.0) {
      let flow = evalAnalyticWake(local, SIM.arrowPos.w);
      wake = (SIM.arrowRight.xyz * flow.x + SIM.arrowUp.xyz * flow.y + SIM.arrowFwd.xyz * flow.z) * inBox * SIM.misc.y;
    }
  }
  // air cannot blow through the sand
  wake.y = max(wake.y, -4.0 * max(p.y - gy, 0.0));
  let k = pow(clamp((p.y - gy) * 0.5, 0.02, 3.0), 0.30);
  return Air(wake + vec3<f32>(WIND.x * k, 0.0, WIND.y * k), wake, inBox);
}

@compute @workgroup_size(256)
fn cs_step(@builtin(global_invocation_id) gid: vec3<u32>) {
  let id = gid.x + u32(SIM.misc.z);
  if (id >= u32(SIM.misc.x)) {
    return;
  }
  let gi = gustOf[id];
  let g = gusts[gi];
  let t0In = SIM.arrowFwd.w;
  let t1 = SIM.arrowRight.w;
  let b = birthOf(id, g);
  if (t1 < b || t1 - b > 7.6) {
    return;
  }
  var s = particles[id];
  let r5 = rnd(id, 5u);
  let r6 = rnd(id, 6u);
  let r7 = rnd(id, 7u);
  let r8 = rnd(id, 8u);
  let kind = g.e2.z;
  let dusty = kind < 1.5;
  let ball = unitBall(rnd(id, 3u), rnd(id, 4u)) * sqrt(-log(1.0 - 0.988 * r5)) * 0.62;
  var p = s.xyz;
  var t0 = t0In;
  if (t0In < b) {
    p = g.e0.yzw + vec3<f32>(g.e3.x, 0.0, g.e3.y) * alongPath(id, g) + ball * g.e2.x * vec3<f32>(1.0, 0.5, 1.0) * 0.8;
    t0 = b;
    s.w = 0.0;
  }
  if (s.w > 0.5) {
    return;
  }
  let dt = t1 - t0;
  let a = (t0 + t1) * 0.5 - b;
  // the throw dies in the air: dust at once, sand flies on a ballistic arc
  var tau = mix(0.22, 0.95, r6 * r6);
  var V = g.e1.w * mix(0.45, 1.3, r7 * r7);
  if (kind < 0.5) {
    tau = 0.028 - log(1.0 - 0.985 * r6) * 0.030;
  } else if (dusty) {
    tau = 0.026 - log(1.0 - 0.985 * r6) * 0.038;
  }
  if (dusty) {
    V = g.e1.w * (0.30 - log(1.0 - 0.982 * r7) * 0.46);
  }
  let sk = strandOf(id, gi);
  let q2 = rnd(sk, 21u) * 2.0 - 1.0;
  let sd = unitBall(rnd(sk, 20u), rnd(sk, 21u));
  let strand = step(rnd(id, 16u), 0.80);
  let v0 = g.e1.xyz * V * mix(1.0, 0.7 + 0.6 * rnd(sk, 22u), strand)
    + mix(ball * select(0.24, 0.30, dusty), sd * (0.40 + 0.25 * q2) + ball * 0.13, strand) * V;
  let ex = exp(-a / tau);
  let settle = select(9.8 * tau, 0.02 + 0.10 * r8 * r8, dusty);
  let n = select(1, 2, a < 0.35);
  let h = dt / f32(n);
  for (var i = 0; i < n; i++) {
    let gy = groundH(p.xz);
    let air = airAt(p, gy);
    // the network keeps the mean of the stirred air; the gusts it averages away (a third of the energy) come back as eddies
    let stir = length(air.wake) * 1.25;
    let am = (0.17 + 0.42 * min(stir, 5.0) + g.e1.w * (0.10 + 0.22 * (1.0 - air.inBox)) * exp(-a * 2.6)) * select(0.12, 1.0, dusty);
    let q = p - vec3<f32>(WIND.x, 0.0, WIND.y) * t0 * 0.5;
    let tb = (curl(q * 0.42 + 7.3) * 0.42 * (1.0 - 0.5 * air.inBox) + curl(q * 0.95) * 0.54 + curl(q * 2.3 + 3.1) * 0.44 + curl(q * 5.6 + 1.7) * 0.20) * am;
    let gust = (curl(q * 0.17 + 5.1) * 0.65 + curl(q * 0.31 + 2.4) * 0.5) * stir * select(0.12, 1.0, dusty);
    var v = air.v * select(0.45 * (1.0 - ex), 1.0, dusty) + tb + gust + v0 * ex;
    v.y -= settle * (1.0 - ex);
    if (dusty) {
      v += ball * (0.05 + 0.34 * step(0.74, rnd(id, 14u))) * min(stir + 0.25, 1.3) * (1.0 - ex);
    }
    var np = p + v * h;
    if (np.y < groundH(np.xz) + 0.012) {
      if (dusty) {
        np = p + v * h * vec3<f32>(0.45, 0.0, 0.45);
        np.y = groundH(np.xz) + 0.012 + 0.02 * r8;
      } else {
        np.y = groundH(np.xz) + 0.012;
        s.w = 1.0;
      }
    }
    p = np;
    if (s.w > 0.5) {
      break;
    }
  }
  particles[id] = vec4<f32>(p, s.w);
}
