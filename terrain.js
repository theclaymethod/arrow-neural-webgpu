// CPU twin of the procedural coast terrain evaluated in shaders/scene.wgsl and shaders/particles.wgsl.
// The camera operator, the arrow's road height and the baked path/shore maps all read the ground from here,
// so every formula below must stay in step with its WGSL counterpart.

export const SEAY = -3.0;
export const MAP_C = [30, -150];
export const MAP_S = 384;
export const HERO_C = [6, -8];
export const PM_N = 512;
export const SHORE_N = 512;
export const SHORE_S = 1536;

const BARS = [
  [11, -9, 1.05, 5.6, 1.3, 1.55],
  [-13, -19, 1.35, 5, 1.05, 1.7],
  [19, -25, 0.8, 7, 1.1, 2.3],
  [-17, -3, 1.2, 5, 0.75, 1.8],
  [-4, -37, 1.1, 9, 1.4, 2.3],
  [24, -50, 0.95, 12, 1.1, 2.3],
  [-24, -52, 1.2, 13, 2.4, 2.3],
  [4, -74, 1, 15, 2.6, 2.3],
];

const SHORE = [
  [-500, 2800], [-260, 1700], [-60, 900], [30, 420], [64, 170], [72, 60], [74, 12], [88, -28], [105, -74],
  [114, -125], [117, -185], [112, -260], [92, -370], [46, -540], [-25, -780], [-95, -1060], [-110, -1300],
  [-20, -1480], [70, -1600], [90, -1720], [10, -1880], [-180, -2050], [-270, -2350], [-130, -2680],
  [110, -2930], [225, -3100], [190, -3290], [-60, -3520], [-260, -4150], [60, -4800], [360, -5200],
  [450, -5480], [330, -5800], [-400, -6500],
];

const CLIFF = [
  [-1500, 2800], [-1050, 1500], [-800, 800], [-640, 300], [-560, -100], [-490, -500], [-410, -850], [-310, -1130],
  [-180, -1350], [-60, -1500], [20, -1610], [45, -1720], [-40, -1860], [-300, -1960], [-430, -2300], [-270, -2640],
  [10, -2900], [160, -3080], [130, -3260], [-150, -3450], [-420, -4100], [-100, -4750], [260, -5180], [370, -5460],
  [240, -5780], [-700, -6500],
];

const clamp = (v, a, b) => Math.min(Math.max(v, a), b);
const mix = (a, b, k) => a + (b - a) * k;
export function smoothstep(e0, e1, x) {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

function hu(x, y, z) {
  x = (Math.imul(x, 1664525) + 1013904223) >>> 0;
  y = (Math.imul(y, 1664525) + 1013904223) >>> 0;
  z = (Math.imul(z, 1664525) + 1013904223) >>> 0;
  x = (x + Math.imul(y, z)) >>> 0;
  y = (y + Math.imul(z, x)) >>> 0;
  z = (z + Math.imul(x, y)) >>> 0;
  x = (x ^ (x >>> 16)) >>> 0;
  y = (y ^ (y >>> 16)) >>> 0;
  z = (z ^ (z >>> 16)) >>> 0;
  x = (x + Math.imul(y, z)) >>> 0;
  return (x ^ (x >>> 15)) >>> 0;
}
export function h1(x, y, z) {
  return (hu((x + 32768) >>> 0, (y + 32768) >>> 0, (z + 32768) >>> 0) & 0xffffff) / 16777215;
}

export function gn(px, py, seed) {
  const ix = Math.floor(px), iy = Math.floor(py);
  const fx = px - ix, fy = py - iy;
  const ux = fx * fx * fx * (fx * (fx * 6 - 15) + 10);
  const uy = fy * fy * fy * (fy * (fy * 6 - 15) + 10);
  const r = [0, 0, 0, 0];
  for (let k = 0; k < 4; k++) {
    const ox = k & 1, oy = k >> 1;
    const a = h1(ix + ox, iy + oy, seed) * 6.2831853;
    r[k] = Math.cos(a) * (fx - ox) + Math.sin(a) * (fy - oy);
  }
  return mix(mix(r[0], r[1], ux), mix(r[2], r[3], ux), uy) * 1.5;
}

export function fbm(px, py, oct, seed) {
  let a = 0.5, s = 0;
  for (let i = 0; i < oct; i++) {
    s += a * gn(px, py, seed + i);
    px *= 2; py *= 2; a *= 0.5;
  }
  return s;
}

function dune(px, py, dx, dy, wl, seed) {
  const wx = fbm((px / wl) * 0.42, (py / wl) * 0.42, 2, seed) * wl * 1.25;
  const wy = fbm((px / wl) * 0.42 + 9.3, (py / wl) * 0.42 + 9.3, 2, seed + 7) * wl * 1.25;
  const u = ((px + wx) * dx + (py + wy) * dy) / wl;
  const f = u - Math.floor(u);
  let c = f < 0.74 ? Math.pow(f / 0.74, 1.7) * (1.4 - (0.4 * f) / 0.74) : 1 - smoothstep(0.74, 1, f);
  c = Math.min(c, 1);
  const amp = smoothstep(-0.12, 0.42, fbm((px / wl) * 0.62 + 3.1, (py / wl) * 0.62 + 3.1, 3, seed + 3));
  return c * amp;
}

function barchan(px, py, bar) {
  const [cx, cz, a, w, A, lee] = bar;
  let qx = px - cx, qy = py - cz;
  if (qx * qx + qy * qy > 30.25 * w * w) return 0;
  const ca = Math.cos(a), sa = Math.sin(a);
  const rx = ca * qx + sa * qy, ry = -sa * qx + ca * qy;
  qx = rx + fbm(px * 0.09, py * 0.09, 2, 301) * w * 0.38;
  qy = ry + fbm(px * 0.09 + 4, py * 0.09 + 4, 2, 302) * w * 0.38;
  const d = qx + ((qy * qy) / (w * 1.6)) * 0.55;
  const lat = Math.exp(-Math.pow(qy / w, 2) * 1.4);
  const hh = A * lat;
  let up = Math.exp(-Math.max(-d, 0) / (w * 0.62));
  up = up * up * (3 - 2 * up);
  const dn = clamp(1 - Math.max(d, 0) / (hh * lee + 0.05), 0, 1);
  return hh * (d < 0 ? up : dn * dn * (1.6 - 0.6 * dn));
}

const DN1 = Math.hypot(0.55, 0.83), DN2 = Math.hypot(0.35, 0.93);
function rawMacro(x, z) {
  let h = fbm(x / 58, z / 58, 3, 1) * 5.2;
  h += dune(x, z, 0.55 / DN1, 0.83 / DN1, 23, 11) * 1.15;
  for (const b of BARS) h += barchan(x, z, b);
  h += dune(x + 40, z + 40, 0.35 / DN2, 0.93 / DN2, 7.4, 31) * 0.26;
  const e = Math.max(Math.abs(x - MAP_C[0]), Math.abs(z - MAP_C[1])) / (MAP_S * 0.5);
  return h * (1 - smoothstep(0.82, 0.98, e));
}

export function beachH(s) {
  if (s < 0) return Math.max(s * 0.05, -9);
  return 0.046 * Math.min(s, 24) + 0.85 * smoothstep(15, 48, s) + 0.5 * (1 - Math.exp(-Math.max(s - 20, 0) / 50)) + 0.0068 * Math.min(s, 520);
}

function farPlain(x, z, s) {
  const far = smoothstep(30, 240, s);
  return SEAY + beachH(s) + far * (3.6 * fbm(x / 230, z / 230, 4, 401) + 1.0 * fbm(x / 64, z / 64, 3, 402));
}

function humpLayer(px, py, cw, ch, dens, sd, H) {
  const ux = px / cw, uy = py / ch;
  const bx = Math.floor(ux), by = Math.floor(uy);
  let warp = null;
  for (let y = -1; y <= 1; y++) {
    for (let x = -1; x <= 1; x++) {
      const cx = bx + x, cy = by + y;
      if (h1(cx, cy, sd + 7) > dens) continue;
      const r1x = h1(cx, cy, sd), r1y = h1(cx + 91, cy + 17, sd + 53);
      const r2x = h1(cx, cy, sd + 3), r2y = h1(cx + 91, cy + 17, sd + 3 + 53);
      let qx = px - (cx + 0.5 + (r1x - 0.5) * 0.8) * cw;
      let qy = py - (cy + 0.5 + (r1y - 0.5) * 0.8) * ch;
      const a = 0.35 + (r2x - 0.5) * 1.3, ca = Math.cos(a), sa = Math.sin(a);
      const rx = ca * qx + sa * qy, ry = -sa * qx + ca * qy;
      const Rx = cw * mix(0.26, 0.5, r2y), Ry = ch * mix(0.24, 0.46, r2y);
      if (Math.abs(rx) > Rx * 2.2 || Math.abs(ry) > Ry * 2.2) continue;
      warp ||= [fbm(px / 5.3, py / 5.3, 3, sd + 11), fbm(px / 5.3 + 7, py / 5.3 + 7, 3, sd + 14), fbm(px / 2.6, py / 2.6, 2, sd + 17)];
      qx = rx + warp[0] * Rx * 0.75;
      qy = ry + warp[1] * Ry * 0.75;
      const d = Math.hypot(qx / Rx, qy / Ry);
      if (d >= 1.25) continue;
      const k = Math.max(1 - d * d, 0);
      H = Math.max(H, k * k * (0.3 + 0.85 * r2y) * (1 + 0.25 * warp[2]));
    }
  }
  return H;
}

function hump(x, z, s) {
  const he = Math.max(Math.abs(x - HERO_C[0] - 5), Math.abs(z - HERO_C[1]));
  const k = smoothstep(21, 27, he) * smoothstep(62, 84, s);
  if (k <= 0) return 0;
  const a = smoothstep(78, 205, s);
  let H = humpLayer(x, z, 17, 11, 0.4 + 0.45 * a, 601, 0);
  H = humpLayer(x + 31, z + 31, 8, 5.5, 0.22 + 0.4 * a, 641, H);
  return H * k;
}

// Coast lines: centripetal Catmull-Rom through the control points, 14 points per span, as polylines.
function polyline(P) {
  const n = (P.length - 1) * 14, out = new Float32Array((n + 1) * 2);
  const at = (i) => {
    if (i < 0) return [2 * P[0][0] - P[1][0], 2 * P[0][1] - P[1][1]];
    if (i >= P.length) return [2 * P[P.length - 1][0] - P[P.length - 2][0], 2 * P[P.length - 1][1] - P[P.length - 2][1]];
    return P[i];
  };
  for (let i = 0; i <= n; i++) {
    const p = (P.length - 1) * (i / n);
    let k = Math.floor(p), w = p - k;
    if (w === 0 && k === P.length - 1) { k = P.length - 2; w = 1; }
    const p0 = at(k - 1), p1 = at(k), p2 = at(k + 1), p3 = at(k + 2);
    let dt0 = Math.pow((p0[0] - p1[0]) ** 2 + (p0[1] - p1[1]) ** 2, 0.25);
    let dt1 = Math.pow((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2, 0.25);
    let dt2 = Math.pow((p2[0] - p3[0]) ** 2 + (p2[1] - p3[1]) ** 2, 0.25);
    if (dt1 < 1e-4) dt1 = 1; if (dt0 < 1e-4) dt0 = dt1; if (dt2 < 1e-4) dt2 = dt1;
    for (let c = 0; c < 2; c++) {
      let t1 = (p1[c] - p0[c]) / dt0 - (p2[c] - p0[c]) / (dt0 + dt1) + (p2[c] - p1[c]) / dt1;
      let t2 = (p2[c] - p1[c]) / dt1 - (p3[c] - p1[c]) / (dt1 + dt2) + (p3[c] - p2[c]) / dt2;
      t1 *= dt1; t2 *= dt1;
      const c0 = p1[c], c1 = t1, c2 = -3 * p1[c] + 3 * p2[c] - 2 * t1 - t2, c3 = 2 * p1[c] - 2 * p2[c] + t1 + t2;
      out[i * 2 + c] = c0 + c1 * w + c2 * w * w + c3 * w * w * w;
    }
  }
  return out;
}
const SHORE_LINE = polyline(SHORE);

/** Waterline and cliff-foot polylines as (x, z) pairs, for the GPU bake of the distant relief. */
export function coastLines() {
  return { shore: SHORE_LINE, cliff: polyline(CLIFF) };
}

function inlandExact(x, z) {
  const a = SHORE_LINE, n = a.length / 2 - 1;
  let b = 1e18, g = 1;
  for (let i = 0; i < n; i++) {
    const ax = a[i * 2], az = a[i * 2 + 1], bx = a[i * 2 + 2] - ax, bz = a[i * 2 + 3] - az;
    const k = clamp(((x - ax) * bx + (z - az) * bz) / (bx * bx + bz * bz), 0, 1);
    const ex = x - ax - bx * k, ez = z - az - bz * k, d = ex * ex + ez * ez;
    if (d < b) { b = d; g = bx * (z - az) - bz * (x - ax) > 0 ? 1 : -1; }
  }
  return -Math.sqrt(b) * g;
}

function bilinear(data, n, stride, ch, u, v) {
  u = clamp(u * n - 0.5, 0, n - 1.001); v = clamp(v * n - 0.5, 0, n - 1.001);
  const i = Math.floor(u), j = Math.floor(v), a = u - i, b = v - j;
  const g = (I, J) => data[(J * n + I) * stride + ch];
  return (g(i, j) * (1 - a) + g(i + 1, j) * a) * (1 - b) + (g(i, j + 1) * (1 - a) + g(i + 1, j + 1) * a) * b;
}

/**
 * Bakes the two small lookup maps the shaders share with the CPU and writes the road height into the path.
 *   shore: R32F, SHORE_N² over SHORE_S metres  -> metres inland from the waterline (negative in the sea)
 *   pm:    RGBA32F, PM_N² over MAP_S metres    -> (distance along path, signed lateral offset, road height, bank)
 */
export function bakeTerrain(path) {
  const shore = new Float32Array(SHORE_N * SHORE_N);
  for (let j = 0; j < SHORE_N; j++) {
    const z = MAP_C[1] + ((j + 0.5) / SHORE_N - 0.5) * SHORE_S;
    for (let i = 0; i < SHORE_N; i++) {
      shore[j * SHORE_N + i] = inlandExact(MAP_C[0] + ((i + 0.5) / SHORE_N - 0.5) * SHORE_S, z);
    }
  }
  const inland = (x, z) => bilinear(shore, SHORE_N, 1, 0, (x - MAP_C[0]) / SHORE_S + 0.5, (z - MAP_C[1]) / SHORE_S + 0.5);

  const N = path.data.length / 8, d = path.data;
  const nearest = (x, z, lo, hi, stride) => {
    let best = 1e18, bi = lo;
    for (let i = lo; i <= hi; i += stride) {
      const qx = d[i * 4] - x, qz = d[i * 4 + 2] - z, q = qx * qx + qz * qz;
      if (q < best) { best = q; bi = i; }
    }
    return bi;
  };
  // (s, lateral offset, road height, bank) of the closest point of the path polyline
  const project = (x, z, out) => {
    const bi = nearest(x, z, 0, N - 1, 4);
    const lo = Math.max(bi - 4, 0), hi = Math.min(bi + 4, N - 2);
    let best = 1e18;
    for (let i = lo; i <= hi; i++) {
      const ax = d[i * 4], az = d[i * 4 + 2], abx = d[i * 4 + 4] - ax, abz = d[i * 4 + 6] - az;
      const t = clamp(((x - ax) * abx + (z - az) * abz) / (abx * abx + abz * abz), 0, 1);
      const qx = x - (ax + abx * t), qz = z - (az + abz * t), q = qx * qx + qz * qz;
      if (q < best) {
        best = q;
        const l = Math.hypot(abx, abz);
        out[0] = (i + t) * path.step;
        out[1] = (qx * abz - qz * abx) / l;
        out[2] = mix(d[i * 4 + 1], d[i * 4 + 5], t);
        out[3] = mix(d[i * 4 + 3], d[i * 4 + 7], t);
      }
    }
    return out;
  };

  const relief = (x, z, lateral) => {
    const s = inland(x, z);
    const raw = rawMacro(x, z);
    const he = Math.max(Math.abs(x - HERO_C[0]), Math.abs(z - HERO_C[1]));
    const keep = Math.max(1 - smoothstep(27, 40, he), Math.exp(-Math.pow(lateral / 9, 2)) * smoothstep(28, 56, s));
    const sh = SEAY + beachH(s) + 0.3 * gn(x / 9, z / 9, 461) * smoothstep(18, 34, s) + 0.75 * fbm(x / 38, z / 38, 3, 462) * smoothstep(18, 52, s);
    let h = mix(raw, mix(sh, raw, 0.3), (1 - keep) * smoothstep(110, 45, s));
    h = mix(h, sh, smoothstep(30, 14, s));
    const e = Math.max(Math.abs(x - MAP_C[0]), Math.abs(z - MAP_C[1])) / MAP_S;
    return mix(h, farPlain(x, z, s), smoothstep(0.36, 0.475, e));
  };

  // road height: the relief under the path, smoothed over ~17 m so the arrow rides a road, not every ripple
  const tmp = [0, 0, 0, 0];
  const line = new Float32Array(N);
  for (let i = 0; i < N; i++) line[i] = relief(d[i * 4], d[i * 4 + 2], 0);
  const R = Math.round(17 / path.step);
  for (let i = 0; i < N; i++) {
    let a = 0, w = 0;
    for (let k = -2 * R; k <= 2 * R; k++) {
      const j = clamp(i + k, 0, N - 1), g = Math.exp((-k * k) / (R * R));
      a += line[j] * g; w += g;
    }
    d[i * 4 + 1] = Math.max(a / w, SEAY + 0.015);
  }

  const pm = new Float32Array(PM_N * PM_N * 4);
  for (let j = 0; j < PM_N; j++) {
    const z = MAP_C[1] + ((j + 0.5) / PM_N - 0.5) * MAP_S;
    for (let i = 0; i < PM_N; i++) {
      project(MAP_C[0] + ((i + 0.5) / PM_N - 0.5) * MAP_S, z, tmp);
      pm.set(tmp, (j * PM_N + i) * 4);
    }
  }

  const ground = (x, z) => {
    project(x, z, tmp);
    const lateral = tmp[1], road = tmp[2];
    const s = inland(x, z);
    const r = relief(x, z, lateral);
    const flat = mix(r, road + (r - road) * 0.16, Math.exp(-Math.pow(lateral / 4.8, 2)));
    return Math.max(mix(flat, r, smoothstep(36, 20, s)) + hump(x, z, s), SEAY);
  };

  return { shore, pm, ground, inland };
}

// Relate's three overlapping surges. Sample along the coast once per frame.
// Each row stores the film edge, the furthest damp sand and how fresh the advancing foam is.
export function buildSwash() {
  const table = new Float32Array(512 * 4);
  const fract = (v) => v - Math.floor(v);
  function lobe(a, width, seed) {
    const c = a / width, base = Math.floor(c);
    let reach = 0;
    for (let k = base - 1; k <= base + 1; k++) {
      const r1 = fract(Math.sin((k + seed) * 127.1) * 43758.5453);
      const r2 = fract(Math.sin((k + seed) * 311.7) * 24634.634);
      const x = (c - (k + 0.5 + 0.45 * (r1 - 0.5))) / (0.6 + 0.4 * r2);
      reach = Math.max(reach, (0.42 + 0.58 * r2) * Math.sqrt(Math.max(0, 1 - x * x)));
    }
    return reach;
  }
  const beach = Array.from({ length: table.length / 4 }, (_, j) => {
    const z = -1010 + 2.4 * j;
    return { z, wet: Math.max(5.5 + 12.5 * lobe(z + 11, 31, 91), 4.5 + 10 * lobe(z, 19, 53)) };
  });
  return (time) => {
    const waves = [0, 1, 2].map(i => {
      const phase = (time * 0.9 + 40) / 8.6 + i * 0.36, f = fract(phase);
      const run = f < 0.3 ? Math.sin(f / 0.3 * Math.PI / 2) : Math.cos((f - 0.3) / 0.7 * Math.PI / 2) ** 1.25;
      return { run, fresh: smoothstep(0.62, 0.22, f), seed: Math.floor(phase) * 7 + i * 13 };
    });
    beach.forEach(({ z, wet }, j) => {
      let edge = 1.5, foam = 0;
      waves.forEach(({ run, fresh, seed }, i) => {
        const reach = 1.5 + (6 + 9 * lobe(z + i * 37, i === 1 ? 17 : 27, seed)) * run;
        if (reach > edge) { edge = reach; foam = fresh; }
      });
      table[j * 4] = edge;
      table[j * 4 + 1] = Math.max(wet, edge + 0.3);
      table[j * 4 + 2] = foam;
    });
    return table;
  };
}
