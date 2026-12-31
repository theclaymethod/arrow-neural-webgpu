// Sky, sky light and air, shared by everything that is lit (app.js appends this after common.wgsl).

@group(0) @binding(0) var<uniform> U: SceneUniforms;

// Clear dusk sky of the original, linear radiance: rows are degrees above the horizon (0, 1, 2.6, 5, 9, 13, 16.9, 20),
// columns degrees from the sun's bearing (62, 48, 37, 25, 13, 1).
const SKY = array<vec3<f32>, 48>(
  vec3<f32>(0.089, 0.112, 0.127), vec3<f32>(0.113, 0.137, 0.153), vec3<f32>(0.142, 0.164, 0.176), vec3<f32>(0.171, 0.189, 0.197), vec3<f32>(0.183, 0.199, 0.202), vec3<f32>(0.169, 0.186, 0.189),
  vec3<f32>(0.092, 0.117, 0.133), vec3<f32>(0.127, 0.153, 0.171), vec3<f32>(0.173, 0.183, 0.186), vec3<f32>(0.227, 0.214, 0.205), vec3<f32>(0.276, 0.230, 0.202), vec3<f32>(0.276, 0.224, 0.194),
  vec3<f32>(0.096, 0.125, 0.145), vec3<f32>(0.151, 0.176, 0.199), vec3<f32>(0.224, 0.224, 0.224), vec3<f32>(0.340, 0.276, 0.244), vec3<f32>(0.477, 0.335, 0.248), vec3<f32>(0.521, 0.335, 0.234),
  vec3<f32>(0.102, 0.137, 0.157), vec3<f32>(0.173, 0.197, 0.211), vec3<f32>(0.280, 0.271, 0.263), vec3<f32>(0.423, 0.365, 0.313), vec3<f32>(0.600, 0.449, 0.335), vec3<f32>(0.705, 0.477, 0.318),
  vec3<f32>(0.113, 0.155, 0.176), vec3<f32>(0.189, 0.234, 0.255), vec3<f32>(0.267, 0.313, 0.329), vec3<f32>(0.358, 0.407, 0.407), vec3<f32>(0.458, 0.458, 0.415), vec3<f32>(0.488, 0.488, 0.415),
  vec3<f32>(0.107, 0.155, 0.183), vec3<f32>(0.178, 0.230, 0.271), vec3<f32>(0.237, 0.293, 0.340), vec3<f32>(0.293, 0.352, 0.392), vec3<f32>(0.335, 0.385, 0.423), vec3<f32>(0.352, 0.385, 0.399),
  vec3<f32>(0.095, 0.151, 0.186), vec3<f32>(0.157, 0.214, 0.263), vec3<f32>(0.199, 0.255, 0.313), vec3<f32>(0.234, 0.289, 0.346), vec3<f32>(0.248, 0.308, 0.365), vec3<f32>(0.252, 0.308, 0.352),
  vec3<f32>(0.088, 0.145, 0.178), vec3<f32>(0.140, 0.199, 0.248), vec3<f32>(0.178, 0.237, 0.293), vec3<f32>(0.202, 0.259, 0.318), vec3<f32>(0.217, 0.263, 0.318), vec3<f32>(0.234, 0.276, 0.313));
const SKY_EL = array<f32, 8>(0.0, 1.0, 2.6, 5.0, 9.0, 13.0, 16.9, 20.0);
const SKY_AZ = array<f32, 6>(62.0, 48.0, 37.0, 25.0, 13.0, 1.0);
const SUN_XZ: vec2<f32> = vec2<f32>(0.5446, -0.8387);
const DUSK: f32 = 0.86;
const FOG: vec4<f32> = vec4<f32>(1.15e-4, 1.02e-3, 9.0, 0.75);

fn skyRow(j: i32, x: f32) -> vec3<f32> {
  if (x < 0.0) {
    let a = SKY[j * 6];
    return max(a + (a - SKY[j * 6 + 1]) * (1.0 - exp(x * 0.6)) * 1.3, a * 0.55);
  }
  let i = min(i32(x), 4);
  return mix(SKY[j * 6 + i], SKY[j * 6 + i + 1], clamp(x - f32(i), 0.0, 1.0));
}

fn skyClear(d: vec3<f32>) -> vec3<f32> {
  let el = degrees(asin(clamp(d.y, 0.0, 1.0)));
  let az = degrees(acos(clamp(dot(normalize(d.xz + vec2<f32>(1e-6, 0.0)), SUN_XZ), -1.0, 1.0)));
  var x = (62.0 - az) / 14.0;
  for (var i = 0; i < 5; i++) {
    if (az <= SKY_AZ[i] && az >= SKY_AZ[i + 1]) {
      x = f32(i) + (SKY_AZ[i] - az) / (SKY_AZ[i] - SKY_AZ[i + 1]);
    }
  }
  if (az < 1.0) {
    x = 5.0;
  }
  var j = 0;
  for (var i = 0; i < 7; i++) {
    if (el >= SKY_EL[i]) {
      j = i;
    }
  }
  let k = clamp((el - SKY_EL[j]) / (SKY_EL[j + 1] - SKY_EL[j]), 0.0, 1.0);
  let c = mix(skyRow(j, x), skyRow(j + 1, x), k);
  let high = ss(20.0, 78.0, el);
  return c * mix(vec3<f32>(1.0), vec3<f32>(0.50, 0.57, 0.66), high) * DUSK;
}

// Sky light on a surface facing n (fit to the original's irradiance map: cool overcast, brighter towards the sun's bearing)
fn irr(n: vec3<f32>) -> vec3<f32> {
  let horizon = vec3<f32>(0.1053, 0.1245, 0.1357);
  var c = mix(horizon, IRR_UP, max(n.y, 0.0));
  c = mix(c, vec3<f32>(0.0202, 0.0209, 0.0217), max(-n.y, 0.0));
  let h = length(n.xz);
  let toSun = dot(n.xz, SUN_XZ) / max(h, 1e-4);
  var lobe = pow(0.5 + 0.5 * toSun, 3.0) * h;
  lobe *= select(pow(max(1.0 + n.y, 0.0), 0.6), 1.0 - 0.25 * n.y * n.y, n.y > 0.0);
  return c + vec3<f32>(0.0535, 0.0485, 0.0516) * lobe;
}

// Haze per metre plus a low fog that lies in drifting sheets and thins out near the camera
fn airTau(a: vec3<f32>, b: vec3<f32>, dist: f32) -> f32 {
  let y0 = max(a.y - SEAY, 0.0) / FOG.z;
  let y1 = max(b.y - SEAY, 0.0) / FOG.z;
  let dy = y1 - y0;
  var m = exp(-0.5 * (y0 + y1));
  if (abs(dy) >= 0.01) {
    m = (exp(-y0) - exp(-y1)) / dy;
  }
  let q = mix(a.xz, b.xz, 0.72);
  let w = vec2<f32>(-2.4, -0.7) * (U.tip.w + 40.0);
  var n = clamp(0.5 + 0.45 * gn((q + w) / vec2<f32>(620.0, 410.0), 901), 0.0, 1.0) * 0.62
        + clamp(0.5 + 0.45 * gn((q + w * 1.6) / vec2<f32>(170.0, 115.0) + 0.37, 902), 0.0, 1.0) * 0.38;
  n = mix(1.0, ss(0.34, 0.74, n) * 2.1, FOG.w * (1.0 - ss(2500.0, 9000.0, dist)));
  let near = mix(1.0, ss(12.0, 240.0, dist), 0.85);
  return FOG.x * dist + FOG.y * m * dist * n * near;
}

fn haloTerm(center: vec3<f32>, weight: f32, r: f32, cam: vec3<f32>, rd: vec3<f32>, dist: f32) -> f32 {
  let q = center - cam;
  let b = dot(q, rd);
  let h = sqrt(max(dot(q, q) - b * b, 0.0) + r * r);
  return weight * (atan((dist - b) / h) + atan(b / h)) / h;
}

// The arrow's light scattered by the fog on the way to a point: the 1/r² integral along the ray, exactly
fn airGlow(cam: vec3<f32>, rd: vec3<f32>, dist: f32) -> vec3<f32> {
  var s = haloTerm(U.tip.xyz + vec3<f32>(0.0, 0.4, 0.0), 0.55, 0.4, cam, rd, dist);
  s += haloTerm(U.body.xyz, 0.9, 0.82, cam, rd, dist);
  s += haloTerm(0.5 * (U.segA[4].xyz + U.segB[4].xyz), 0.8, 2.08, cam, rd, dist);
  s += haloTerm(0.5 * (U.segA[5].xyz + U.segB[5].xyz), 0.6, 4.18, cam, rd, dist);
  return LAMP * U.misc.x * 1.7 * s * (FOG.x + FOG.y * 0.55);
}

fn airCol(rd: vec3<f32>) -> vec3<f32> {
  return skyClear(normalize(vec3<f32>(rd.x, 0.030 + max(rd.y, 0.0) * 0.6, rd.z))) * FOG_TINT;
}

fn air(c: vec3<f32>, cam: vec3<f32>, p: vec3<f32>, dist: f32, rd: vec3<f32>) -> vec3<f32> {
  let k = exp(-airTau(cam, p, dist));
  return c * k + airCol(rd) * (1.0 - k) + airGlow(cam, rd, dist);
}

// Light of the arrow and its trail on a surface: the body segment separately from the rest
fn lampOn(p: vec3<f32>, n: vec3<f32>) -> vec2<f32> {
  var rest = 0.0;
  for (var i = 0; i < 6; i++) {
    if (i != 1) {
      rest += U.segA[i].w * segN(p, n, U.segA[i].xyz, U.segB[i].xyz);
    }
  }
  return vec2<f32>(U.segA[1].w * segN(p, n, U.segA[1].xyz, U.segB[1].xyz), rest);
}
