// Resources shared by the scene and the dust (app.js appends this after common.wgsl + atmos.wgsl):
// the path, the baked ground maps and the dust's deep shadow maps.

@group(0) @binding(1) var<storage, read> pathData: array<vec4<f32>>;
@group(0) @binding(2) var pmTex: texture_2d<f32>;
@group(0) @binding(3) var shoreTex: texture_2d<f32>;
@group(0) @binding(4) var macroTex: texture_2d<f32>;
@group(0) @binding(5) var heroTex: texture_2d<f32>;
@group(0) @binding(6) var heroHTex: texture_2d<f32>;
@group(0) @binding(7) var farTex: texture_2d<f32>;
@group(0) @binding(8) var samp: sampler;
@group(0) @binding(11) var volCTex: texture_2d<f32>;
@group(0) @binding(12) var volHTex: texture_2d<f32>;
@group(0) @binding(13) var volSTex: texture_2d<f32>;

struct PathFrame {
  P: vec3<f32>,
  T: vec3<f32>,
  U: vec3<f32>,
  B: vec3<f32>,
};

// The trail does not move: a frame depends only on the point of the path, not on where the arrow is now
fn frameAt(s: f32) -> PathFrame {
  let f = clamp(s / max(U.viewport.w, 1e-4), 0.0, f32(PATH_N - 2u) - 0.001);
  let i = u32(floor(f));
  let k = fract(f);
  let a = mix(pathData[i], pathData[i + 1u], k);
  let t4 = mix(pathData[PATH_N + i], pathData[PATH_N + i + 1u], k);
  let T = normalize(vec3<f32>(t4.x, 0.0, t4.z));
  let S = cross(vec3<f32>(0.0, 1.0, 0.0), T);
  let Up = normalize(vec3<f32>(0.0, 1.0, 0.0) * cos(a.w) + S * sin(a.w));
  return PathFrame(vec3<f32>(a.x, a.y + ARROW_H * cos(a.w) - 0.05, a.z), T, Up, cross(T, Up));
}

// World time at which the arrow passed distance s along the path
fn passedAt(s: f32) -> f32 {
  let f = clamp(s / max(U.viewport.w, 1e-4), 0.0, f32(PATH_N - 2u) - 0.001);
  let i = u32(floor(f));
  return mix(pathData[PATH_N + i].y, pathData[PATH_N + i + 1u].y, fract(f));
}

fn inlandAt(p: vec2<f32>) -> f32 {
  let e = abs(shoreUv(p) - 0.5);
  if (max(e.x, e.y) < 0.49) {
    return bilin(shoreTex, shoreUv(p)).x;
  }
  return textureSampleLevel(farTex, samp, farUv(p), 0.0).z;
}

fn groundAt(p: vec2<f32>) -> f32 {
  let mu = mapUv(p);
  let e = abs(mu - 0.5);
  let m = max(e.x, e.y);
  var h = 0.0;
  if (m < 0.497) {
    let hu = heroUv(p);
    let he = abs(hu - 0.5);
    if (max(he.x, he.y) < 0.496) {
      h = bilin(heroHTex, hu).x;
    } else {
      h = bilin(macroTex, mu).x;
    }
  }
  let f = ss(0.44, 0.495, m);
  if (f > 0.0) {
    h = mix(h, textureSampleLevel(farTex, samp, farUv(p), 0.0).x, f);
  }
  return h;
}

// ---------- deep shadow maps of the dust: optical depth towards the camera, the arrow and the sky ----------
const NC: vec3<f32> = vec3<f32>(288.0, 162.0, 48.0);
const AC: vec2<f32> = vec2<f32>(2304.0, 972.0);
const NH: vec3<f32> = vec3<f32>(256.0, 256.0, 32.0);
const AH: vec2<f32> = vec2<f32>(2048.0, 1024.0);
const NS: vec3<f32> = vec3<f32>(640.0, 128.0, 16.0);
const AS: vec2<f32> = vec2<f32>(2560.0, 512.0);
const XV: f32 = 112.0;

struct VolCell {
  c: vec3<f32>,
  area: f32,
};

// Each RGBA texel holds four consecutive layers of accumulated optical depth.
fn pre(t: texture_2d<f32>, c: vec3f, n: vec3f, tc: f32, a: vec2f) -> f32 {
  let f = clamp(c.z, 0.0, n.z - 0.001);
  let k = floor(f);
  let channel = u32(k) % 4u;
  let cell = clamp(c.xy * n.xy, vec2f(0.5), n.xy - 0.5);
  let size = a * vec2f(0.25, 1);
  let tile = vec2f(floor((k % tc) / 4.0), floor(k / tc));
  let values = textureSampleLevel(t, samp, (tile * n.xy + cell) / size, 0.0);
  var previous = 0.0;
  if (channel > 0u) {
    previous = values[channel - 1u];
  } else if (k > 0.0) {
    let prior = vec2f(floor(((k - 1.0) % tc) / 4.0), floor((k - 1.0) / tc));
    previous = textureSampleLevel(t, samp, (prior * n.xy + cell) / size, 0.0).w;
  }
  return mix(previous, values[channel], f - k);
}

fn ash(x: f32) -> f32 {
  return sign(x) * log(abs(x) + sqrt(x * x + 1.0));
}

fn volC(p: vec3<f32>) -> VolCell {
  let c = U.viewProj * vec4<f32>(p, 1.0);
  let z = max(c.w, 0.05);
  let tanA = U.lens.y * U.viewport.x / U.viewport.y;
  return VolCell(vec3<f32>(0.5 + 0.45 * c.xy / z, (0.5 + 0.5 * ash((z - U.lens.x) * 1.2) / 4.9) * NC.z),
                 4.0 * z * z * tanA * U.lens.y / (NC.x * NC.y * 0.81));
}

fn volH(p: vec3<f32>) -> VolCell {
  var d = p - mix(U.body.xyz, U.tip.xyz, 0.30);
  let r = max(length(d), 1e-3);
  d /= r;
  let q = d / (abs(d.x) + abs(d.y) + abs(d.z));
  let l = length(q);
  var e = q.xz;
  if (q.y < 0.0) {
    e = (1.0 - abs(q.zx)) * vec2<f32>(select(-1.0, 1.0, q.x >= 0.0), select(-1.0, 1.0, q.z >= 0.0));
  }
  return VolCell(vec3<f32>(e * 0.5 + 0.5, log(r / 0.22) / 5.1 * NH.z), r * r * 4.0 / (NH.x * NH.y * l * l * l));
}

fn volS(p: vec3<f32>, m: vec4<f32>) -> VolCell {
  let u = sqrt(max(U.viewport.z - m.x, 0.0) / XV);
  let h = clamp((p.y - m.z + 0.25) / 6.5, 0.0, 1.0);
  return VolCell(vec3<f32>(u, m.y / 28.0 + 0.5, (1.0 - sqrt(h)) * NS.z), 2.0 * XV * max(u, 0.02) / NS.x * 28.0 / NS.y);
}

fn tauC(p: vec3<f32>) -> f32 {
  return pre(volCTex, volC(p).c, NC, 8.0, AC);
}

fn tauH(p: vec3<f32>) -> f32 {
  return pre(volHTex, volH(p).c, NH, 8.0, AH);
}

fn tauS(p: vec3<f32>, m: vec4<f32>) -> f32 {
  let x = U.viewport.z - m.x;
  if (x < -0.5 || x > XV) {
    return 0.0;
  }
  return ss(14.0, 10.0, abs(m.y)) * ss(XV, XV * 0.8, x) * pre(volSTex, volS(p, m).c, NS, 4.0, AS);
}
