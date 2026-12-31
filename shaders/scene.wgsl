// The world (app.js prepends common.wgsl + atmos.wgsl + lit.wgsl): dusk sky and sea, black sand with its
// wind-carved ripples and the arrow's light on it, distant cliffs and sea stacks, the arrow and its trail.

const ARROW_SH: f32 = 0.24;
const ARROW_TH: f32 = 0.075;
const GRID_REACH: f32 = 9000.0;

// ---------- sky ----------
fn skyAt(d: vec3<f32>) -> vec3<f32> {
  var c = skyClear(d);
  if (d.y <= 0.004) {
    return c;
  }
  let toSun = dot(normalize(d.xz), SUN_XZ);
  let u = d.xz / (d.y + 0.10);
  let drift = vec2<f32>(0.004, -0.0015) * U.tip.w;
  // thin dusk stratus: seen edge-on near the horizon it flattens into wisps by itself
  let q = vec2<f32>(u.x * 0.80 + u.y * 0.60, -u.x * 0.60 + u.y * 0.80);
  let streak = fbm(q * vec2<f32>(0.34, 0.62) + drift + 3.7, 4, 951);
  let veil = fbm(u * 0.22 - drift, 3, 957);
  let band = ss(0.025, 0.09, d.y) * ss(0.40, 0.15, d.y);
  let dens = ss(0.02, 0.36, streak + 0.35 * veil) * band;
  let lit = pow(0.5 + 0.5 * toSun, 5.0) * ss(0.30, 0.04, d.y);
  let cloud = c * mix(vec3<f32>(0.50, 0.56, 0.66), vec3<f32>(0.80, 0.70, 0.66), lit);
  c = mix(c, cloud, dens * 0.82);
  // heavier cover overhead
  c *= 1.0 - 0.30 * ss(-0.10, 0.35, veil) * ss(0.16, 0.60, d.y);
  return c;
}

// ---------- shore: three overlapping surges, quick up the sand and slow back ----------
// x = water's edge in metres inland, y = upper limit of wet sand
fn swash(along: f32, w: f32) -> vec2<f32> {
  var edge = -0.6;
  for (var k = 0; k < 3; k++) {
    let u = fract(w / 6.8 + 0.37 * f32(k) + 0.45 * gn(vec2<f32>(along / 27.0, f32(k) * 7.3), 880));
    let run = select(1.0 - ss(0.26, 1.0, u), ss(0.0, 0.26, u), u < 0.26);
    edge = max(edge, -0.6 + run * (3.2 + 2.4 * h1(vec3<i32>(i32(floor(w / 6.8 + 0.37 * f32(k))), k, 881)))
                     * (0.75 + 0.5 * gn(vec2<f32>(along / 11.0, f32(k) * 3.1 + w * 0.05), 882)));
  }
  return vec2<f32>(edge, 5.6 + 0.9 * gn(vec2<f32>(along / 13.0, 1.7), 883));
}

fn foamLight(V: vec3<f32>) -> vec3<f32> {
  return vec3<f32>(0.90, 0.92, 0.93) * (irr(vec3<f32>(0.0, 1.0, 0.0)) * 0.86 + skyClear(normalize(vec3<f32>(-V.x, 0.35, -V.z))) * 0.56 + KEYC * KEY.y * 0.35);
}

fn seaAt(ro: vec3<f32>, rd: vec3<f32>, t: f32) -> vec3<f32> {
  let sp = ro + rd * t;
  let p = sp.xz;
  let d = -inlandAt(p);
  let w = U.tip.w;
  let foot = t * 2.0 * U.lens.y / U.viewport.y / max(-rd.y, 0.03);
  // swell rolling in parallel to the shore, steepening before it breaks
  let warp = 1.6 * gn(p / 46.0, 861) + 0.5 * gn(p / 15.0, 862);
  let ph = (d + 2.6 * w) / 15.0 + warp;
  let f = fract(ph);
  let steep = ss(95.0, 20.0, d) * ss(-1.0, 6.0, d);
  let swell = (ss(0.0, 0.5, f) - ss(0.5, 1.0, f)) * (0.06 + 0.30 * steep) * ss(7.0, 1.5, foot);
  var slope = vec2<f32>(0.0);
  slope += vec2<f32>(gn(p / 6.3 + vec2<f32>(w * 0.30, 0.0), 863), gn(p / 6.3 - vec2<f32>(0.0, w * 0.30), 864)) * 0.040 * ss(12.0, 2.0, foot);
  slope += vec2<f32>(gn(p / 1.7 - vec2<f32>(w * 0.5, 0.0), 865), gn(p / 1.7 + vec2<f32>(0.0, w * 0.5), 866)) * 0.032 * ss(3.4, 0.6, foot);
  slope += vec2<f32>(gn(p / 0.45 + w * 0.7, 867), gn(p / 0.45 - w * 0.7, 868)) * 0.022 * ss(0.9, 0.15, foot);
  let n = normalize(vec3<f32>(slope.x + swell * 0.5, 1.0, slope.y - swell));
  var R = reflect(rd, n);
  // seen at a grazing angle, a ruffled sea mirrors the sky well above the horizon, not the glow along it
  R.y = abs(R.y) + mix(0.03, 0.22, ss(40.0, 400.0, t));
  let F = 0.02 + 0.98 * pow(1.0 - clamp(dot(-rd, n), 0.0, 1.0), 5.0);
  var col = vec3<f32>(0.010, 0.019, 0.024) * (1.0 - F) + skyAt(normalize(R)) * vec3<f32>(0.80, 0.86, 0.92) * F;
  // broken water: a sharp front on the shoreward side of each crest, lace trailing behind it
  let id = floor(ph);
  let power = 0.35 + 0.65 * h1(vec3<i32>(i32(id), 3, 871));
  let lace = ss(-0.25, 0.45, gn(p / 1.9 + vec2<f32>(0.0, w * 0.2), 872) + 0.6 * gn(p / 0.62, 873) * ss(1.6, 0.4, foot));
  let front = ss(0.0, 0.05, f) * exp(-f * 15.0 / (2.5 + 5.0 * power));
  let zone = ss(78.0, 30.0, d) * ss(-0.5, 2.5, d) * ss(-0.5, 0.35, gn(vec2<f32>(p.y / 31.0 + id * 1.7, id), 874) + power - 0.5);
  var foam = front * zone * (0.35 + 0.9 * lace) * 1.5;
  // the wash at the water's edge; flats behind the beach that lie below sea level stay a still film of water
  foam += ss(9.0, 0.0, d) * ss(-2.5, -0.3, d) * (0.45 + 0.5 * lace) * ss(0.0, 0.6, gn(p / 5.0 + w * 0.1, 875) + 0.5);
  // a kilometre away the surf is a pale band, not white water
  col = mix(col, foamLight(-rd), clamp(foam, 0.0, 1.0) * mix(0.9, 0.3, ss(250.0, 1100.0, t)));
  return air(col, ro, sp, t, rd);
}

// ---------- fullscreen sky + sea ----------
struct SkyOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyOut {
  var out: SkyOut;
  let x = f32((vid << 1u) & 2u);
  let y = f32(vid & 2u);
  out.ndc = vec2<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0);
  out.pos = vec4<f32>(out.ndc, 0.0, 1.0);
  return out;
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
  let far = U.invViewProj * vec4<f32>(in.ndc, 0.5, 1.0);
  let ro = U.camPos.xyz;
  let rd = normalize(far.xyz / far.w - ro);
  if (rd.y < -1e-4) {
    return vec4<f32>(seaAt(ro, rd, min((SEAY - ro.y) / rd.y, 60000.0)), 1.0);
  }
  return vec4<f32>(skyAt(rd), 1.0);
}

// ---------- ground ----------
struct TerrainOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) wp: vec3<f32>,
};

@vertex
fn vs_terrain(@location(0) a: vec2<f32>) -> TerrainOut {
  var out: TerrainOut;
  let r = 0.9 * pow(GRID_REACH, a.y) * step(1e-5, a.y);
  let ang = U.misc.z + a.x * U.misc.w;
  let dir = vec2<f32>(sin(ang), -cos(ang));
  let p = U.camPos.xz + dir * r;
  var h = groundAt(p);
  if (r >= 9.0) {
    h = 0.5 * h + 0.25 * (groundAt(p + dir * r * 0.009) + groundAt(p - dir * r * 0.009));
  }
  out.wp = vec3<f32>(p.x, h, p.y);
  out.pos = U.viewProj * vec4<f32>(out.wp, 1.0);
  return out;
}

// Sand grain: slope, tone and the odd pale grain, each octave dropped once it is finer than a pixel
fn grain(p: vec2<f32>, foot: f32) -> vec4<f32> {
  var r = vec4<f32>(0.0);
  let k0 = ss(0.060, 0.016, foot);
  let k1 = ss(0.024, 0.006, foot);
  let k2 = ss(0.009, 0.0025, foot);
  if (k0 > 0.0) {
    r += vec4<f32>(gn(p * 21.0, 801), gn(p * 21.0, 802), gn(p * 17.0, 803) * 0.5, 0.0) * 0.26 * k0;
  }
  if (k1 > 0.0) {
    r += vec4<f32>(gn(p * 57.0, 804), gn(p * 57.0, 805), gn(p * 49.0, 806) * 0.5, 0.0) * 0.30 * k1;
  }
  if (k2 > 0.0) {
    r += vec4<f32>(gn(p * 151.0, 807), gn(p * 151.0, 808), gn(p * 131.0, 809) * 0.5, 0.0) * 0.30 * k2;
    let c = vec2<i32>(floor(p * 85.0));
    let speck = h1(vec3<i32>(c, 811));
    if (speck > 0.985) {
      let q = fract(p * 85.0) - 0.5;
      r.w = (1.0 - ss(0.1, 0.5, length(q))) * (speck - 0.985) / 0.015 * k2;
    }
  }
  return r;
}

// Groove cut by the lower wingtip, the neighbouring ruts and the slumped sand; only behind the arrow
fn track(p: vec2<f32>, m: vec4<f32>) -> f32 {
  let x = U.viewport.z - m.x - 1.25;
  let rv = ss(0.0, 0.5, x);
  if (rv <= 0.0 || abs(m.y) > 4.0) {
    return 0.0;
  }
  let camD = length(p - U.camPos.xz);
  let dd = -m.y * sign(m.w) - abs(sin(m.w)) * 1.22 + 0.12 * gn(vec2<f32>(m.x * 0.55, 1.0), 3);
  let ld = ss(9.0, 30.0, camD);
  let r1 = gn(vec2<f32>(m.x * 1.5, dd * 2.0), 5) * (1.0 - 0.7 * ld);
  var r2 = 0.0;
  if (ld < 1.0) {
    r2 = gn(vec2<f32>(m.x * 4.1, dd * 6.0), 6) * (1.0 - ld);
  }
  var g = -0.085 * exp(-sq(dd / 0.16)) * (0.8 + 0.6 * r1) + (0.040 + 0.06 * r1 + 0.028 * r2) * exp(-sq((dd - 0.32 - 0.14 * r2) / (0.17 + 0.10 * r1)));
  let l1 = dd + 0.62 + 0.10 * gn(vec2<f32>(m.x * 0.23, 4.0), 3);
  let l2 = dd + 1.42 + 0.16 * gn(vec2<f32>(m.x * 0.17, 9.0), 3);
  g += (-0.045 * exp(-sq(l1 / 0.15)) + 0.020 * exp(-sq((l1 - 0.24) / 0.09))) * (0.55 + 0.9 * r1)
     + (-0.036 * exp(-sq(l2 / 0.20)) + 0.018 * exp(-sq((l2 + 0.29) / 0.11))) * (0.55 + 0.9 * r1);
  let band = ss(2.0, 0.6, abs(m.y)) * (1.0 - ld);
  if (band > 0.0) {
    g += band * (0.011 * gn(vec2<f32>(m.y * 6.0, m.x * 0.22), 7) + 0.007 * gn(vec2<f32>(m.y * 15.0, m.x * 0.5), 8) + 0.010 * r2);
  }
  return g * rv * ss(75.0, 35.0, camD);
}

// Estimate grazing visibility from the ripple normal and baked sky openness.
fn rippleVisibility(n: vec3f, toLight: vec3f, openness: f32) -> f32 {
  let elevation = dot(n, normalize(toLight));
  let horizon = 0.35 * (1.0 - openness);
  return ss(horizon - 0.075, horizon + 0.075, elevation);
}

struct Surface {
  alb: vec3<f32>,
  N: vec3<f32>,
  ao: f32,
};

// Hills beyond the plain: dry and damp grass, scree, and layered basalt where the sea undercuts the capes
fn farSurface(wp: vec3<f32>, N0: vec3<f32>, s: f32) -> Surface {
  let p = wp.xz;
  let hs = wp.y - SEAY;
  let sl = 1.0 - N0.y;
  let n1 = fbm(p / 85.0, 3, 481);
  let n2 = fbm(p / 17.0, 3, 482);
  let n3 = 0.5 + 0.5 * gn(p / 37.0 + wp.y * 0.02, 484);
  let rock = ss(0.27, 0.44, sl + 0.06 * (n3 - 0.5));
  let along = dot(p, vec2<f32>(N0.z, -N0.x) / max(length(N0.xz), 1e-3));
  let cracks = vec2<f32>(gn(vec2<f32>(along / 7.0, wp.y / 31.0), 485), gn(vec2<f32>(along / 2.6, wp.y / 11.0), 486));
  let lumps = vec2<f32>(gn(p / 21.0, 487), gn(p / 21.0, 488));
  let N = normalize(N0 + vec3<f32>(N0.z, 0.0, -N0.x) * (cracks.x * 0.9 + cracks.y * 0.5) * rock
                       + vec3<f32>(lumps.x, 0.0, lumps.y) * 0.16 * (1.0 - rock));
  let sand = vec3<f32>(0.0245, 0.0258, 0.0268) * (1.0 + 0.5 * n2);
  let dry = clamp(0.46 + 0.70 * fbm(p / 310.0, 3, 483) + 0.62 * n1 + 0.26 * n2, 0.0, 1.0);
  var grass = mix(vec3<f32>(0.027, 0.027, 0.019), vec3<f32>(0.076, 0.061, 0.040), dry * dry * (3.0 - 2.0 * dry));
  grass = mix(grass, vec3<f32>(0.094, 0.070, 0.043) * (1.0 + 0.7 * n2), ss(13.0, 5.0, hs) * 0.75);
  let band = 0.5 + 0.5 * gn(vec2<f32>((wp.y + 13.0 * n1 + 5.0 * n2) * 0.21, along * 0.004), 489);
  var bas = mix(vec3<f32>(0.025, 0.024, 0.024), vec3<f32>(0.052, 0.046, 0.040), ss(0.36, 0.68, band) * 0.55 + 0.35 * n3);
  bas *= vec3<f32>(1.04, 1.0, 0.95) * mix(0.50, 1.22, ss(0.28, 0.70, 0.5 + 0.4 * cracks.x + 0.3 * cracks.y));
  let scree = mix(vec3<f32>(0.036, 0.032, 0.027), vec3<f32>(0.064, 0.052, 0.036), ss(0.35, 0.65, n3));
  let gr = max(ss(95.0, 190.0, s + 90.0 * n1), ss(9.0, 24.0, hs + 14.0 * n1)) * ss(0.50, 0.30, sl + 0.10 * (n3 - 0.5));
  var alb = mix(sand, grass, gr);
  alb = mix(alb, scree, ss(0.20, 0.34, sl + 0.14 * (n3 - 0.5)) * (1.0 - 0.70 * ss(0.36, 0.60, n3)) * max(ss(90.0, 170.0, s), ss(6.0, 16.0, hs)));
  alb = mix(alb, bas, rock);
  alb *= mix(0.55, 1.0, ss(0.0, 5.0, hs));
  return Surface(alb, N, mix(1.0, 0.55 + 0.60 * ss(-0.4, 0.5, cracks.x + cracks.y), rock * 0.75));
}

@fragment
fn fs_terrain(in: TerrainOut) -> @location(0) vec4<f32> {
  let wp = in.wp;
  let p = wp.xz;
  let foot = length(dpdx(p)) + length(dpdy(p));
  let hu = heroUv(p);
  let heroS = textureSampleGrad(heroTex, samp, hu, dpdx(hu), dpdy(hu));
  if (wp.y < SEAY) {
    discard;
  }
  let cam = U.camPos.xyz;
  var V = cam - wp;
  let dist = length(V);
  V /= dist;
  let mu = mapUv(p);
  let e = abs(mu - 0.5);
  let outm = ss(0.44, 0.495, max(e.x, e.y));
  let mac = bilin(macroTex, mu);
  var g = mac.yz;
  var ao = mac.w;
  var sh = mix(0.72, 1.0, ss(0.6, 1.0, mac.w));
  var inl = inlandAt(p);
  if (outm > 0.0) {
    let q = farUv(p);
    let d = 1.2 / 2048.0;
    let fg = vec2<f32>(
      textureSampleLevel(farTex, samp, q + vec2<f32>(d, 0.0), 0.0).x - textureSampleLevel(farTex, samp, q - vec2<f32>(d, 0.0), 0.0).x,
      textureSampleLevel(farTex, samp, q + vec2<f32>(0.0, d), 0.0).x - textureSampleLevel(farTex, samp, q - vec2<f32>(0.0, d), 0.0).x) / (2.0 * d * FAR_S);
    g = mix(g, fg, outm);
    ao = mix(ao, 0.92, outm);
    sh = mix(sh, 0.8, outm);
  }
  let he = abs(hu - 0.5);
  let hero = 1.0 - ss(0.44, 0.49, max(he.x, he.y));
  if (hero > 0.0) {
    g = mix(g, heroS.xy, hero);
    ao = mix(ao, heroS.z * mix(1.0, mac.w, 0.5), hero);
    sh = mix(sh, heroS.w * mix(1.0, sh, 0.6), hero);
  }
  let pm = bilin(pmTex, mu);
  let x = U.viewport.z - pm.x - 1.25;
  var swept = 0.0;
  if (x > 0.0 && abs(pm.y) < 3.2 && dist < 60.0 && outm < 1.0) {
    let ep = 0.016 + dist * 0.0024;
    let t0 = track(p, pm);
    let q1 = p + vec2<f32>(ep, 0.0);
    let q2 = p + vec2<f32>(0.0, ep);
    let tg = vec2<f32>(track(q1, bilin(pmTex, mapUv(q1))) - t0, track(q2, bilin(pmTex, mapUv(q2))) - t0) / ep;
    swept = ss(0.0, 0.6, x) * ss(2.3, 0.8, abs(pm.y));
    g = g * (1.0 - 0.35 * swept) + tg;
    ao *= 1.0 - 0.38 * ss(0.0, -0.08, t0);
  }
  let gr = grain(p, foot);
  let gk = ss(60.0, 8.0, dist);
  let Ns = normalize(vec3<f32>(-g.x, 1.0, -g.y));
  var N = normalize(vec3<f32>(-g.x - gr.x * 1.5 * gk, 1.0, -g.y - gr.y * 1.5 * gk));

  // Basalt sand: almost black; dry and paler on the crests, damp in the hollows
  let z1 = fbm(p / 13.0, 3, 231) * 1.3;
  let z2 = fbm(p / 3.1, 3, 235) * 1.3;
  var alb = mix(vec3<f32>(0.0212, 0.0250, 0.0268), vec3<f32>(0.0268, 0.0268, 0.0258), ss(-0.1, 0.5, z1 + 0.4 * z2));
  alb *= 1.0 + 0.50 * z1 + 0.35 * z2;
  alb *= mix(0.72, 1.18, ss(0.55, 1.0, ao));
  alb *= clamp(1.0 + gr.z * 3.4, 0.4, 2.0);
  alb += vec3<f32>(0.150, 0.158, 0.162) * gr.w * (0.5 + 0.9 * ss(-0.1, 0.3, z2));
  alb = mix(alb, alb * vec3<f32>(0.77, 0.745, 0.715), swept * 0.65);
  let nearPath = exp(-sq(pm.y / 2.8)) * ss(0.0, 3.0, x) * (1.0 - outm);
  alb *= mix(vec3<f32>(1.0), vec3<f32>(1.05, 1.02, 0.97), nearPath * 0.7);
  alb *= mix(vec3<f32>(1.0), vec3<f32>(1.20, 1.0, 0.78), swept * exp(-max(x, 0.0) * 0.16) * mix(0.35, 1.0, ss(42.0, 13.0, dist)));

  if (outm > 0.0 && (inl > 60.0 || wp.y > SEAY + 6.0)) {
    let fs = farSurface(wp, Ns, inl);
    let k = outm * max(ss(60.0, 140.0, inl), ss(6.0, 12.0, wp.y - SEAY));
    alb = mix(alb, fs.alb, k);
    N = normalize(mix(N, fs.N, k));
    ao = mix(ao, ao * fs.ao, k);
  }

  // Wash: dry -> wet glossy sand -> a film of water edged with foam
  var wetG = 0.0;
  var filmG = 0.0;
  var foamG = 0.0;
  if (inl < 26.0) {
    let sw = swash(p.y, U.tip.w);
    inl += 0.35 * gn(p / 2.3, 494) + 0.14 * gn(p / 0.7, 495) + 0.05 * gn(p / 0.17, 496) * ss(30.0, 8.0, dist);
    let px = ss(30.0, 170.0, dist);
    // from the far end of the bay the wash is too thin to see; left on, it mirrors the whole horizon glow
    let near = ss(700.0, 250.0, dist);
    wetG = ss(sw.y + 0.5 + px, sw.y - 0.5 - px, inl) * near;
    filmG = ss(sw.x + 0.18 + px * 0.5, sw.x - 0.30 - px * 0.5, inl) * near;
    alb *= mix(1.0, 0.40, wetG);
    ao = mix(ao, 1.0, wetG);
    N = normalize(mix(N, Ns, wetG * 0.85));
    let behind = sw.x - inl;
    let lace = ss(-0.3, 0.5, gn(p / 1.3 + vec2<f32>(0.0, U.tip.w * 0.15), 497) + 0.6 * gn(p / 0.41, 498) * ss(60.0, 15.0, dist));
    foamG = exp(-sq((behind - 0.10) / (0.22 + px))) * (0.55 + 0.45 * lace) + ss(0.2, 2.2, behind) * ss(6.0, 1.5, behind) * lace * 0.75;
    foamG = max(foamG, exp(-sq((inl - sw.y + 0.5) / 0.16)) * ss(-0.1, 0.4, gn(p / 2.7, 493)) * 0.35 * (1.0 - px));
    foamG = clamp(foamG, 0.0, 1.0) * near;
  }

  // Dust in the air dims the sky and the arrow's light on the ground under it
  var dsh = 1.0;
  var dl = 1.0;
  var dk = 1.0;
  if (pm.x < U.viewport.z + 3.0 && U.viewport.z - pm.x < XV && abs(pm.y) < 14.0 && outm < 1.0) {
    let dp = wp + vec3<f32>(0.0, 0.05, 0.0);
    dsh = 0.12 + 0.88 * exp(-tauS(dp, pm) * 0.75);
    dk = exp(-tauS(dp + KEY * 1.1, bilin(pmTex, mapUv(p + KEY.xz * 1.1))) * 0.8);
    if (U.viewport.z - pm.x < 40.0) {
      dl = exp(-tauH(dp) * 0.95 * ss(40.0, 26.0, U.viewport.z - pm.x));
    }
  }

  var col = alb * (irr(N) * ao * 1.12 * dsh + KEYC * max(dot(N, KEY), 0.0) * mix(0.16, 1.0, sh) * 1.35 * dk);
  var Rr = reflect(-V, normalize(mix(N, Ns, 0.55)));
  Rr.y = abs(Rr.y) + 0.02;
  col += skyClear(normalize(Rr)) * (0.020 + 0.55 * pow(1.0 - max(dot(Ns, V), 0.0), 5.0)) * 0.105 * ao * mix(0.35, 1.0, sh) * dsh;

  // The arrow: extended sources, shadowed by the ripples
  let L = lampOn(wp, N);
  let glow = U.misc.x;
  if (L.x + L.y > 0.010) {
    var s1 = 1.0;
    var s2 = 1.0;
    if (hero > 0.5 && L.x + L.y > 0.045) {
      s1 = rippleVisibility(Ns, U.tip.xyz + vec3f(0.0, 0.10, 0.0) - wp, heroS.z);
      s2 = rippleVisibility(Ns, U.body.xyz - wp, heroS.z);
    }
    let dA = length(U.tip.xyz - wp);
    let fresh = ss(6.5, 1.0, dA) * mix(0.35, 1.0, ss(42.0, 13.0, dist));
    let aw = dot(alb, vec3<f32>(0.33)) * mix(1.17, 1.02, ss(1.2, 4.5, dA)) * mix(vec3<f32>(1.05, 1.005, 0.935), vec3<f32>(1.135, 0.985, 0.845), fresh);
    var LL = LAMP * (L.x * s1 + L.y * s2) * dl * mix(0.6, 1.0, ao);
    LL *= 0.20 + 0.80 / (1.0 + dA * dA * 0.22);
    col += aw * LL * glow * 2.2;
    let hv = normalize(normalize(U.body.xyz - wp) + V);
    col += LAMP * pow(max(dot(N, hv), 0.0), 26.0) * L.y * s2 * 0.010 * glow;
  }

  if (wetG > 0.0) {
    let rg = mix(0.055, 0.017, filmG);
    let nw = normalize(vec3<f32>(0.0, 1.0, 0.0) + vec3<f32>(-g.x, 0.0, -g.y) * 0.25
      + vec3<f32>(gr.x + 0.5 * gn(p / 0.8, 501), 0.0, gr.y + 0.5 * gn(p / 0.8, 502)) * rg * ss(90.0, 15.0, dist));
    var Rf = reflect(-V, nw);
    Rf.y = abs(Rf.y) + mix(0.05, 0.015, filmG);
    let F = 0.022 + 0.978 * pow(1.0 - clamp(dot(nw, V), 0.0, 1.0), 5.0);
    col = mix(col, col * 0.55 + skyAt(normalize(Rf)) * F * mix(0.80, 1.0, filmG) + irr(vec3<f32>(0.0, 1.0, 0.0)) * vec3<f32>(0.010, 0.013, 0.012) * filmG, wetG);
  }
  col = mix(col, foamLight(V), foamG * 0.88);
  return vec4<f32>(air(col, cam, wp, dist, -V), 1.0);
}

// ---------- sea stacks: real geometry, their thin spires would shimmer on the ground grid ----------
const STACKS = array<vec4<f32>, 7>(
  vec4<f32>(438.0, -612.0, 24.0, 43.0), vec4<f32>(474.0, -632.0, 11.0, 23.0), vec4<f32>(532.0, -622.0, 15.0, 57.0),
  vec4<f32>(553.0, -640.0, 9.0, 30.0), vec4<f32>(612.0, -704.0, 8.0, 14.0), vec4<f32>(175.0, -1668.0, 34.0, 58.0),
  vec4<f32>(232.0, -1712.0, 18.0, 44.0));

fn stackH(q: vec2<f32>, k: vec4<f32>, i: i32) -> f32 {
  let r = k.z;
  var d = length(q * vec2<f32>(1.0, 1.35));
  d += r * 0.50 * gn(q / (r * 0.8), 430 + i) + r * 0.30 * gn(q / (r * 0.3), 440 + i)
     + r * 0.20 * (abs(gn(q / (r * 0.14), 445 + i)) - 0.3) + r * 0.09 * (abs(gn(q / (r * 0.055), 455 + i)) - 0.3);
  let t = clamp(1.0 - d / r, 0.0, 1.0);
  var e = pow(t, 0.60) * (0.86 + 0.22 * t) + (0.16 * gn(q / (r * 0.42), 460 + i) + 0.10 * gn(q / (r * 0.16), 450 + i)) * sqrt(t);
  let ledge = 0.8 * gn(q / (r * 0.5), 470 + i);
  let kk = e * k.w * 0.13 + ledge;
  e = mix(e, (floor(kk) + ss(0.0, 0.55, fract(kk)) - ledge) / (k.w * 0.13), 0.45);
  return SEAY - 7.0 + (k.w + 7.0) * e;
}

struct StackOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) wp: vec3<f32>,
  @location(1) n: vec3<f32>,
};

@vertex
fn vs_stack(@location(0) a: vec2<f32>, @builtin(instance_index) iid: u32) -> StackOut {
  var out: StackOut;
  let k = STACKS[iid];
  let i = i32(iid);
  let q = a * k.z * vec2<f32>(1.75, 1.35);
  let d = k.z * 0.05;
  let h = stackH(q, k, i);
  let gx = stackH(q + vec2<f32>(d, 0.0), k, i) - stackH(q - vec2<f32>(d, 0.0), k, i);
  let gz = stackH(q + vec2<f32>(0.0, d), k, i) - stackH(q - vec2<f32>(0.0, d), k, i);
  out.wp = vec3<f32>(k.x + q.x, h, k.y + q.y);
  out.n = vec3<f32>(-gx, 2.0 * d, -gz);
  out.pos = U.viewProj * vec4<f32>(out.wp, 1.0);
  return out;
}

@fragment
fn fs_stack(in: StackOut) -> @location(0) vec4<f32> {
  if (in.wp.y < SEAY) {
    discard;
  }
  let cam = U.camPos.xyz;
  var V = cam - in.wp;
  let dist = length(V);
  V /= dist;
  let fs = farSurface(in.wp, normalize(in.n), -20.0);
  let wet = mix(0.45, 1.0, ss(0.5, 7.0, in.wp.y - SEAY));
  var col = fs.alb * 0.8 * wet * (irr(fs.N) * fs.ao * 1.10 + KEYC * max(dot(fs.N, KEY) * 0.93 + 0.07, 0.0) * 1.35);
  col = mix(col, foamLight(V), ss(1.1, 0.1, in.wp.y - SEAY) * 0.5);
  // the stacks stand in clearer air than the land behind the beach: dark silhouettes against the glow
  return vec4<f32>(air(col, cam, in.wp, dist * 0.35, -V), 1.0);
}

// ---------- arrowhead ----------
struct ArrowOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) worldNormal: vec3<f32>,
  @location(1) localNormal: vec3<f32>,
};

@vertex
fn vs_arrow(@location(0) pos: vec3<f32>, @location(1) normal: vec3<f32>) -> ArrowOut {
  var out: ArrowOut;
  let f = frameAt(U.viewport.z - 0.9 * ARROW_H);
  let w = f.P + f.T * (pos.x + 0.9) * ARROW_H + f.U * pos.y * ARROW_H + f.B * pos.z * ARROW_H;
  out.worldNormal = normalize(f.T * normal.x + f.U * normal.y + f.B * normal.z);
  out.localNormal = normal;
  out.pos = U.viewProj * vec4<f32>(w, 1.0);
  return out;
}

@fragment
fn fs_arrow(in: ArrowOut) -> @location(0) vec4<f32> {
  let face = smoothstep(0.55, 0.95, abs(normalize(in.localNormal).z));
  let N = normalize(in.worldNormal);
  let c = mix(vec3<f32>(1.05, 1.16, 1.28) * (1.0 + 0.35 * abs(N.y)), vec3<f32>(5.2, 5.4, 5.6), face);
  // alpha 0 marks the arrow for the shutter: it smears with its own motion, not the background's
  return vec4<f32>(c * U.misc.x, 0.0);
}

// ---------- trail: like headlights on a long exposure, the ribbon behind the tail only fades ----------
fn worn(s: f32, x: f32) -> f32 {
  return min(x, max(U.tip.w - passedAt(s), 0.0) * 27.0) / max(U.misc.y, 0.25);
}

struct TrailOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) aT: vec4<f32>,
  @location(1) vX: f32,
};

@vertex
fn vs_trail(@location(0) aT: vec4<f32>) -> TrailOut {
  var out: TrailOut;
  let x = 0.70 * ARROW_H + pow(aT.x, 1.4) * 13.0;
  var f = frameAt(U.viewport.z - x);
  if (x < 0.9 * ARROW_H) {
    f = frameAt(U.viewport.z - 0.9 * ARROW_H);
    f.P += f.T * (0.9 * ARROW_H - x);
  }
  let yz = select(vec2<f32>(aT.z * ARROW_SH, aT.y * ARROW_TH), vec2<f32>(aT.y * ARROW_SH * 1.25, aT.z * ARROW_TH), aT.w < 0.5);
  out.aT = aT;
  out.vX = x;
  out.pos = U.viewProj * vec4<f32>(f.P + f.U * yz.x * ARROW_H + f.B * yz.y * ARROW_H, 1.0);
  return out;
}

@fragment
fn fs_trail(in: TrailOut) -> @location(0) vec4<f32> {
  let x = in.vX;
  let cap = in.aT.w > 0.5;
  let v = select(in.aT.y * 1.25, in.aT.z, cap);
  let fw = select(max(abs(dpdx(v)) + abs(dpdy(v)), 1e-4), 0.02, cap);
  let z = max(x - 0.95, 0.0);
  // every strip has its own length, so the dissolving front is ragged along the travel, not straight across
  let len = 1.0 + 0.55 * gn(vec2<f32>(v * 3.1, 7.0), 71) + 0.45 * gn(vec2<f32>(v * 8.7, 3.0), 72)
    + 0.30 * gn(vec2<f32>(v * 21.0, 5.0), 73) * ss(0.16, 0.04, fw);
  let zi = z / (max(len, 0.35) * max(U.misc.y, 0.25));
  let e = max(fw * 1.2, 0.26 * (1.0 - exp(-z * 0.45)));
  var dens = 6.0 * exp(-zi * zi * 0.17 - zi * 0.30) * (1.0 - ss(1.0 - e, 1.0 + e * 0.8, abs(v)));
  if (cap) {
    dens *= 1.0 - ss(0.2, 3.0, z);
  }
  let al = (1.0 - exp(-dens)) * (1.0 - ss(8.0, 13.0, x));
  if (al < 0.002) {
    discard;
  }
  var c = mix(vec3<f32>(0.62, 0.72, 0.82), vec3<f32>(5.2, 5.4, 5.6), exp(-zi * 0.62));
  if (cap) {
    c *= mix(0.40, 1.0, ss(0.0, 1.6, z));
  }
  return vec4<f32>(c * al * U.misc.x, al * min(U.misc.x, 1.0));
}

// ---------- threads: each is the path of one glowing point of the arrow's trailing edge ----------
struct ThreadOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) vV: f32,
  @location(1) vC: vec4<f32>,
};

@vertex
fn vs_threads(@location(0) pos: vec2<f32>, @location(1) aA: vec4<f32>, @location(2) aB: vec4<f32>) -> ThreadOut {
  var out: ThreadOut;
  let x = 0.86 * ARROW_H + pow(pos.x, 1.45) * 64.0;
  let s = U.viewport.z - x;
  let f = frameAt(s);
  let th = ARROW_TH * mix(0.85, 2.3, ss(1.2, 7.0, x));
  let c = f.P + (f.U * aA.x * ARROW_SH + f.B * aA.y * th) * ARROW_H;
  let q = U.viewProj * vec4<f32>(c, 1.0);
  let px = U.viewport.y * 0.5 / (U.lens.y * max(q.w, 0.1));
  let r = aA.z * ARROW_H * 1.15;
  let mr = max(r, 0.85 / px);
  let side = normalize(cross(f.T, U.camPos.xyz - c) + vec3<f32>(1e-5, 0.0, 0.0));
  let w = c + side * (pos.y * mr * 2.1);
  let k = clamp(worn(s, x) / (28.0 * max(aB.y, 0.05)), 0.0, 1.0);
  let a = pow(1.0 - k, 1.6) * (1.0 - ss(0.75, 1.0, k)) * (1.0 - ss(30.0, 62.0, x)) * ss(0.86 * ARROW_H, 2.6, x) * step(0.0, s);
  let tint = mix(vec3<f32>(0.90, 1.0, 1.12), vec3<f32>(1.12, 1.0, 0.86), ss(0.72, 1.0, aB.z));
  let hot = exp(-max(x - 1.2, 0.0) * 0.46);
  out.vC = vec4<f32>(tint * mix(0.80, 4.4, hot) * U.misc.x, a * aB.x * r / mr);
  out.vV = pos.y * 2.1;
  out.pos = select(U.viewProj * vec4<f32>(w, 1.0), vec4<f32>(2.0, 2.0, 2.0, 1.0), q.w < 0.15 || a <= 0.0);
  return out;
}

@fragment
fn fs_threads(in: ThreadOut) -> @location(0) vec4<f32> {
  let v = in.vV;
  let k = (exp(-v * v * 1.9) * 0.8 + exp(-v * v * 0.75) * 0.2) * in.vC.a * ss(2.1, 1.5, abs(v));
  if (k < 0.002) {
    discard;
  }
  return vec4<f32>(in.vC.rgb * k, min(k * 0.62, 1.0));
}
