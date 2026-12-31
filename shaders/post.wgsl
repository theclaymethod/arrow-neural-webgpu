// Lens and film (app.js prepends common.wgsl): shutter blur, depth of field, the dust laid over the scene as
// extinction, bloom, and the grade of the original take.

struct PostParams {
  a: vec4<f32>,
  b: vec4<f32>,
};

@group(0) @binding(0) var linearSamp: sampler;
@group(0) @binding(1) var texA: texture_2d<f32>;
@group(0) @binding(2) var texB: texture_2d<f32>;
@group(0) @binding(3) var texC: texture_2d<f32>;
@group(0) @binding(4) var texD: texture_2d<f32>;
@group(0) @binding(5) var texE: texture_2d<f32>;
@group(0) @binding(6) var depthTex: texture_depth_2d;
@group(0) @binding(7) var<uniform> params: PostParams;
@group(0) @binding(8) var<uniform> U: SceneUniforms;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_full(@builtin(vertex_index) vid: u32) -> VsOut {
  var out: VsOut;
  let x = f32((vid << 1u) & 2u);
  let y = f32(vid & 2u);
  out.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
  out.uv = vec2<f32>(x, y);
  return out;
}

fn peak(c: vec3<f32>) -> f32 {
  return max(c.r, max(c.g, c.b));
}

fn tap(uv: vec2<f32>) -> vec4<f32> {
  return textureSampleLevel(texA, linearSamp, uv, 0.0);
}

fn depthAt(uv: vec2<f32>) -> f32 {
  let n = vec2<f32>(textureDimensions(depthTex));
  return textureLoad(depthTex, vec2<i32>(clamp(uv * n, vec2<f32>(0.0), n - 1.0)), 0);
}

fn jitter(fc: vec2<f32>, frame: f32) -> f32 {
  return fract(52.9829189 * fract(dot(fc + 5.588238 * (frame % 64.0), vec2<f32>(0.06711056, 0.00583715))));
}

// One invocation follows one light ray through every layer, in order.
@group(0) @binding(9) var sums: texture_storage_2d<rgba16float, write>;
@compute @workgroup_size(8, 8)
fn accumulate(@builtin(global_invocation_id) id: vec3u) {
  let n = params.a.xy;
  if (any(id.xy >= vec2u(n))) { return; }
  let c = vec2f(id.xy) + 0.5;
  let columns = u32(params.a.w);
  var s = 0.0;
  var packed: vec4f;
  for (var i = 0u; i < u32(params.a.z); i++) {
    let e = f32(i % 2u) - 0.5;
    let o = vec2f(e, select(-e, e, i % 4u < 2u));
    let tile = vec2u(i % columns, i / columns);
    let uv = (vec2f(tile) * n + clamp(c + o, vec2f(0.5), n - 0.5)) / params.b.xy;
    s += textureSampleLevel(texA, linearSamp, uv, 0.0).x;
    packed[i % 4u] = s;
    if (i % 4u == 3u) {
      textureStore(sums, vec2u(tile.x / 4u, tile.y) * vec2u(n) + id.xy, packed);
    }
  }
}

// Shutter: the background smears with the camera, the arrow with its own motion (panned with, it stays sharp).
// a = arrow's screen velocity xy, frame number
@fragment
fn fs_motion(in: VsOut) -> @location(0) vec4<f32> {
  let c0 = tap(in.uv);
  let z = depthAt(in.uv);
  let ndc = vec2<f32>(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
  let w = U.invViewProj * vec4<f32>(ndc, max(z, 1e-6), 1.0);
  let q = U.prevViewProj * vec4<f32>(w.xyz / w.w, 1.0);
  var vb = vec2<f32>(0.0);
  if (q.w > 0.0) {
    vb = (ndc - q.xy / q.w) * vec2<f32>(0.5, -0.5);
  }
  // In the narrow footprint of the breaking sheet use the same short
  // exposure as the drops. A full landscape shutter smears the wavelets
  // and the reflected edge of the jet into a single pale band.
  if (U.spray.w > 0.0) {
    let delta = w.xyz / w.w - U.tip.xyz;
    let along = -dot(delta.xz, U.arrowFwd.xz);
    let across = abs(dot(delta.xz, vec2f(U.arrowFwd.z, -U.arrowFwd.x)));
    let wake = ss(-0.35, 0.25, along) * ss(17.0, 9.0, along)
             * ss(2.1, 0.65, across) * ss(0.85, 0.42, abs(delta.y));
    vb *= 1.0 - wake * mix(0.85, 0.43, ss(7.0, 30.0, U.lens.w));
  }
  var va = params.a.xy;
  let lb = length(vb);
  let la = length(va);
  vb *= min(1.0, 0.055 / max(lb, 1e-5));
  va *= min(1.0, 0.055 / max(la, 1e-5));
  if (lb < 0.0004 && la < 0.0004) {
    return c0;
  }
  let j = jitter(in.pos.xy, params.a.z);
  var b = vec3<f32>(0.0);
  var h = vec3<f32>(0.0);
  var nb = 0.0;
  var nh = 0.0;
  for (var i = 0; i < 12; i++) {
    let k = (f32(i) + j) / 12.0 - 0.5;
    let t = tap(in.uv + vb * k);
    b += t.rgb / (1.0 + peak(t.rgb)) * t.a;
    nb += t.a;
    let g = tap(in.uv + va * k);
    h += g.rgb / (1.0 + peak(g.rgb)) * (1.0 - g.a);
    nh += 1.0 - g.a;
  }
  var bg = c0.rgb / (1.0 + peak(c0.rgb));
  if (nb > 0.02) {
    bg = b / nb;
  }
  let al = nh / 12.0;
  let m = mix(bg, h / max(nh, 1e-3), ss(0.0, 1.0, al));
  return vec4<f32>(m / max(1.0 - peak(m), 0.03), 1.0 - al);
}

// Depth of field. a = focus distance, aspect, strength, largest blur as a share of the frame height; b.x = turn
fn cocAt(z: f32) -> f32 {
  return clamp(abs(1.0 / z - 1.0 / params.a.x) * params.a.z - 0.0006, 0.0, params.a.w);
}

fn viewZ(uv: vec2<f32>) -> f32 {
  return min(NEAR / max(depthAt(uv), 1e-7), 600.0);
}

@fragment
fn fs_dof(in: VsOut) -> @location(0) vec4<f32> {
  let z = viewZ(in.uv);
  let c0 = cocAt(z);
  var s = tap(in.uv).rgb;
  var w = 1.0;
  let turn = params.b.x;
  for (var i = 1; i < 23; i++) {
    let a = f32(i) * 2.399963 + turn;
    let r = sqrt((f32(i) - fract(turn * 0.37)) / 22.0);
    let d = vec2<f32>(cos(a), sin(a)) * r * max(c0, 0.0014);
    let u = in.uv + d * vec2<f32>(1.0 / params.a.y, 1.0);
    let zi = viewZ(u);
    let ci = cocAt(zi);
    let k = ss(0.0, r * max(c0, 0.0014), select(min(ci, c0), ci, zi < z - 0.3) + 1e-5);
    s += min(tap(u).rgb, vec3<f32>(6.0)) * k;
    w += k;
  }
  return vec4<f32>(s / w, 1.0);
}

// Dust over the scene: what the grains scatter towards the lens, and how much of the scene they let through.
// A = scene, B = grains' light, C = grains' optical depth, D and E = the same for the quarter-size haze
@fragment
fn fs_dust(in: VsOut) -> @location(0) vec4<f32> {
  let h = tap(in.uv);
  let px = vec2<i32>(in.pos.xy);
  let d = textureLoad(texB, px, 0) + textureSampleLevel(texD, linearSamp, in.uv, 0.0);
  let k = textureLoad(texC, px, 0).x + textureSampleLevel(texE, linearSamp, in.uv, 0.0).x;
  if (d.a <= 0.0) {
    return h;
  }
  let tf = exp(-k);
  return vec4<f32>(d.rgb / d.a * (1.0 - tf) + tf * h.rgb, h.a);
}

// Bloom pyramid. a = source texel size, first level (keeps only the highlights) or the weight of an upsampled level
fn glow(uv: vec2<f32>, d: vec2<f32>) -> vec3<f32> {
  var c = tap(uv + d * params.a.xy).rgb;
  if (params.a.z > 0.5) {
    c *= ss(0.7, 2.2, peak(c));
  }
  return c;
}

@fragment
fn fs_down(in: VsOut) -> @location(0) vec4<f32> {
  var c = glow(in.uv, vec2<f32>(0.0)) * 0.125;
  c += (glow(in.uv, vec2<f32>(-2.0, -2.0)) + glow(in.uv, vec2<f32>(2.0, -2.0)) + glow(in.uv, vec2<f32>(-2.0, 2.0)) + glow(in.uv, vec2<f32>(2.0, 2.0))) * 0.03125;
  c += (glow(in.uv, vec2<f32>(0.0, -2.0)) + glow(in.uv, vec2<f32>(0.0, 2.0)) + glow(in.uv, vec2<f32>(-2.0, 0.0)) + glow(in.uv, vec2<f32>(2.0, 0.0))) * 0.0625;
  c += (glow(in.uv, vec2<f32>(-1.0, -1.0)) + glow(in.uv, vec2<f32>(1.0, -1.0)) + glow(in.uv, vec2<f32>(-1.0, 1.0)) + glow(in.uv, vec2<f32>(1.0, 1.0))) * 0.125;
  return vec4<f32>(c, 1.0);
}

@fragment
fn fs_up(in: VsOut) -> @location(0) vec4<f32> {
  var c = vec3<f32>(0.0);
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      c += tap(in.uv + vec2<f32>(f32(x), f32(y)) * params.a.xy).rgb * f32((2 - abs(x)) * (2 - abs(y)));
    }
  }
  return vec4<f32>(c / 16.0 * params.a.w, 1.0);
}

// The grade. A = frame, B = bloom; a = aspect, frame number, exposure, vignette; b = sharpening, bloom, grain, fringing
fn squash(c: vec3<f32>) -> vec3<f32> {
  return c / (1.0 + c);
}

fn filmic(x: vec3<f32>) -> vec3<f32> {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

@fragment
fn fs_final(in: VsOut) -> @location(0) vec4<f32> {
  let uv = in.uv;
  let c = uv - 0.5;
  let cs = c * vec2<f32>(params.a.x / 1.78, 1.0);
  let r2 = dot(cs, cs);
  let ca = c * r2 * 0.0028 * params.b.w;
  var s = vec3<f32>(tap(uv + ca).r, tap(uv).g, tap(uv - ca).b);
  let px = 1.0 / vec2<f32>(textureDimensions(texA));
  let av = (squash(tap(uv + vec2<f32>(px.x, 0.0)).rgb) + squash(tap(uv - vec2<f32>(px.x, 0.0)).rgb)
          + squash(tap(uv + vec2<f32>(0.0, px.y)).rgb) + squash(tap(uv - vec2<f32>(0.0, px.y)).rgb)) * 0.25;
  var q = squash(s);
  q = clamp(q + (q - av) * params.b.x, min(q, av) * 0.6, min(max(q, av) * 1.4, vec3<f32>(0.97)));
  s = q / (1.0 - q);
  s += textureSampleLevel(texB, linearSamp, uv, 0.0).rgb * vec3<f32>(0.050, 0.060, 0.067) * params.b.y;
  s *= 1.0 - params.a.w * ss(0.10, 0.62, r2);
  s = filmic(s * params.a.z);
  let l = dot(s, vec3<f32>(0.2126, 0.7152, 0.0722));
  // shadows lean cool, as on the original's film
  s = mix(s * vec3<f32>(0.905, 0.997, 1.085), s, ss(0.0, 0.30, l));
  s = mix(vec3<f32>(l), s, 1.04);
  s = pow(max(s, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.2));
  let lu = sq(dot(s, vec3<f32>(0.2126, 0.7152, 0.0722)));
  let fc = vec2<i32>(in.pos.xy);
  let fr = i32(params.a.y);
  let gr = h1(vec3<i32>(fc, fr)) + h1(vec3<i32>(fc, fr + 977)) - 1.0;
  return vec4<f32>(s + gr * params.b.z * (1.0 - lu * 0.85), 1.0);
}
