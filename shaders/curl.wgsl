// Eddy field baked once into a tiling 64³ texture (app.js prepends common.wgsl): velocity without sources or
// sinks (the curl of a noise), so grains swirl instead of clumping.

@group(0) @binding(0) var curlOut: texture_storage_3d<rgba16float, write>;

fn g3(c: vec3<i32>, s: i32) -> vec3<f32> {
  let q = c + vec3<i32>(s * 131);
  return vec3<f32>(h1(q), h1(q + vec3<i32>(57)), h1(q + vec3<i32>(113))) * 2.0 - 1.0;
}

fn pn(p: vec3<f32>, per: i32, s: i32) -> f32 {
  let i = vec3<i32>(floor(p));
  let f = fract(p);
  let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  var v: array<f32, 8>;
  for (var k = 0; k < 8; k++) {
    let o = vec3<i32>(k & 1, (k >> 1) & 1, k >> 2);
    let c = i + o;
    v[k] = dot(g3(((c % per) + per) % per, s), f - vec3<f32>(o));
  }
  return mix(mix(mix(v[0], v[1], u.x), mix(v[2], v[3], u.x), u.y), mix(mix(v[4], v[5], u.x), mix(v[6], v[7], u.x), u.y), u.z);
}

fn psi(p: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(pn(p * 4.0, 4, 31), pn(p * 4.0, 4, 32), pn(p * 4.0, 4, 33))
    + 0.38 * vec3<f32>(pn(p * 9.0, 9, 34), pn(p * 9.0, 9, 35), pn(p * 9.0, 9, 36));
}

@compute @workgroup_size(4, 4, 4)
fn cs_curl(@builtin(global_invocation_id) gid: vec3<u32>) {
  let p = (vec3<f32>(gid) + 0.5) / 64.0 + 1.0;
  let e = 0.006;
  let dx = psi(p + vec3<f32>(e, 0.0, 0.0)) - psi(p - vec3<f32>(e, 0.0, 0.0));
  let dy = psi(p + vec3<f32>(0.0, e, 0.0)) - psi(p - vec3<f32>(0.0, e, 0.0));
  let dz = psi(p + vec3<f32>(0.0, 0.0, e)) - psi(p - vec3<f32>(0.0, 0.0, e));
  textureStore(curlOut, vec3<i32>(gid), vec4<f32>(vec3<f32>(dy.z - dz.y, dz.x - dx.z, dx.y - dy.x) / (2.0 * e) * 0.21, 1.0));
}
