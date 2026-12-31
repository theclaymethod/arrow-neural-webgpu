// Procedural geometry: the take's path and clocks, the polar ground grid, and the original's
// arrowhead, dissolving trail ribbon and long-exposure light threads. No dependencies.

export const ARROW_H = 1.3;   // half-height of arrow in meters (exact match to reference)
export const ARROW_SH = 0.24; // half-height of shaft stub
export const ARROW_TH = 0.075;// half-thickness (depth)
export const PATH_N = 1024;

// Trajectory and timing of the original take (source/src/shots.js START + coast/shot.js SHORE_RUN):
// [x, z, bank°] control points and [second, metres from the hover point] keys.
const PTS = [
  [62, -210, 0], [62, -160, -6], [57, -112, -10], [46, -72, -4], [28, -42, 10], [6, -24.5, 26], [-6.4, -14.8, 50],
  [-5.4, -4.6, 58], [3.4, 1.4, 50], [15, 4.4, 44], [31, 3.0, 42], [50, -9, 38], [67, -35, 28],
  [83, -66, 16], [98, -100, 9], [108, -140, 5], [112.5, -184, 3], [113.5, -232, 1], [109.5, -284, -5],
  [99, -344, -9], [83, -408, -12], [62, -476, -12],
];
const RUN = [
  [0, -176], [0.7, -171], [1.3, -149], [2.2, -92], [2.8, -46], [3.15, -21.5], [3.4, -9.6], [3.65, -5.2],
  [4.05, -3.75], [5.0, -2.15], [5.85, -0.75], [6.12, -0.36], [6.3, 1.1], [6.48, 6.4], [6.7, 16.4], [7.2, 41],
  [7.9, 72], [8.6, 101], [9.3, 128], [9.9, 148.5], [10.4, 162], [10.9, 171.5], [11.4, 177.5], [12.0, 181.5],
  [12.8, 184.8], [13.6, 187.8], [14.2, 190.4], [14.5, 193.2], [14.75, 198.6], [15.0, 207.5], [15.5, 229],
  [16.5, 272], [18, 335], [20, 418],
];
const ORIGIN = [3.4, 1.0], V_IN = 60, V_OUT = 41, LAUNCH = 6.2, DUR = 19, V_REF = 26;
const DUST_CLOCK = [[0, 2.2], [3.4, 2.2], [3.9, 4.6], [6.0, 4.6], [6.6, 1.35], [10.5, 1.1], [11.2, 1.6], [14.2, 1.6], [15.2, 1.1], [19, 1.1]];

function pchip(k) {
  const n = k.length, x = k.map((a) => a[0]), y = k.map((a) => a[1]), d = [], m = new Array(n).fill(0);
  for (let i = 0; i < n - 1; i++) d[i] = (y[i + 1] - y[i]) / (x[i + 1] - x[i]);
  m[0] = d[0]; m[n - 1] = d[n - 2];
  for (let i = 1; i < n - 1; i++) {
    if (d[i - 1] * d[i] <= 0) continue;
    const h0 = x[i] - x[i - 1], h1 = x[i + 1] - x[i], w1 = 2 * h1 + h0, w2 = h1 + 2 * h0;
    m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i]);
  }
  return (t) => {
    t = Math.min(Math.max(t, x[0]), x[n - 1]);
    let i = 0;
    while (i < n - 2 && t > x[i + 1]) i++;
    const h = x[i + 1] - x[i], u = (t - x[i]) / h, u2 = u * u, u3 = u2 * u;
    return (2 * u3 - 3 * u2 + 1) * y[i] + (u3 - 2 * u2 + u) * h * m[i] + (-2 * u3 + 3 * u2) * y[i + 1] + (u3 - u2) * h * m[i + 1];
  };
}

// Centripetal Catmull-Rom through 3D points with an arc-length table (three.js CatmullRomCurve3 semantics).
function catmullRomArc(pts, div) {
  const l = pts.length;
  const at = (i) => (i < 0 ? pts[0].map((v, c) => 2 * v - pts[1][c]) : i >= l ? pts[l - 1].map((v, c) => 2 * v - pts[l - 2][c]) : pts[i]);
  const dsq = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2;
  const point = (t) => {
    const p = (l - 1) * t;
    let k = Math.floor(p), w = p - k;
    if (w === 0 && k === l - 1) { k = l - 2; w = 1; }
    const p0 = at(k - 1), p1 = at(k), p2 = at(k + 1), p3 = at(k + 2);
    let dt0 = Math.pow(dsq(p0, p1), 0.25), dt1 = Math.pow(dsq(p1, p2), 0.25), dt2 = Math.pow(dsq(p2, p3), 0.25);
    if (dt1 < 1e-4) dt1 = 1; if (dt0 < 1e-4) dt0 = dt1; if (dt2 < 1e-4) dt2 = dt1;
    return [0, 1, 2].map((c) => {
      let t1 = (p1[c] - p0[c]) / dt0 - (p2[c] - p0[c]) / (dt0 + dt1) + (p2[c] - p1[c]) / dt1;
      let t2 = (p2[c] - p1[c]) / dt1 - (p3[c] - p1[c]) / (dt1 + dt2) + (p3[c] - p2[c]) / dt2;
      t1 *= dt1; t2 *= dt1;
      return p1[c] + t1 * w + (-3 * p1[c] + 3 * p2[c] - 2 * t1 - t2) * w * w + (2 * p1[c] - 2 * p2[c] + t1 + t2) * w * w * w;
    });
  };
  const len = [0];
  let last = point(0);
  for (let i = 1; i <= div; i++) {
    const q = point(i / div);
    len.push(len[i - 1] + Math.hypot(q[0] - last[0], q[1] - last[1], q[2] - last[2]));
    last = q;
  }
  const pointAt = (u) => {
    const target = u * len[div];
    let lo = 0, hi = div;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (len[mid] < target) lo = mid + 1; else if (len[mid] > target) hi = mid - 1; else { hi = mid; break; }
    }
    const i = Math.max(hi, 0);
    if (i >= div || len[i] === target) return point(Math.min(i, div) / div);
    return point((i + (target - len[i]) / (len[i + 1] - len[i])) / div);
  };
  return { pointAt, length: len[div] };
}
export { pchip, catmullRomArc };

/**
 * The Gaussian-smoothed banked racing line (source/src/path.js) plus the take's clocks.
 * GPU layout, Float32Array(PATH_N * 2 * 4):
 *   [0 .. PATH_N*4)         -> (x, road height, z, bank in radians)
 *   [PATH_N*4 .. PATH_N*8)  -> (tx, world time the arrow passes here, tz, dust time the arrow passes here)
 * The road height is filled in by terrain.js once the ground is known.
 */
export function buildReferencePath() {
  const curve = catmullRomArc(PTS.map((p) => [p[0], p[2], p[1]]), 4000);
  const M = 4096, raw = [];
  for (let i = 0; i < M; i++) raw.push(curve.pointAt(i / (M - 1)));
  const sig = 5 / (curve.length / (M - 1)), rad = Math.ceil(sig * 3), soft = [];
  for (let i = 0; i < M; i++) {
    let sx = 0, sy = 0, sz = 0, sw = 0;
    const r = Math.min(rad, i, M - 1 - i);
    for (let k = -r; k <= r; k++) {
      const g = Math.exp((-k * k) / (2 * sig * sig));
      sx += raw[i + k][0] * g; sy += raw[i + k][1] * g; sz += raw[i + k][2] * g; sw += g;
    }
    soft.push([sx / sw, sy / sw, sz / sw]);
  }
  const acc = [0];
  for (let i = 1; i < M; i++) acc.push(acc[i - 1] + Math.hypot(soft[i][0] - soft[i - 1][0], soft[i][2] - soft[i - 1][2]));
  const L = acc[M - 1], step = L / (PATH_N - 1), P = [];
  let j = 0;
  for (let i = 0; i < PATH_N; i++) {
    const d = i * step;
    while (j < M - 2 && acc[j + 1] < d) j++;
    const w = Math.min(Math.max((d - acc[j]) / (acc[j + 1] - acc[j]), 0), 1);
    P.push(soft[j].map((v, c) => v + (soft[j + 1][c] - v) * w));
  }

  const data = new Float32Array(PATH_N * 2 * 4);
  let s0 = 0, best = 1e9;
  for (let i = 0; i < PATH_N; i++) {
    const a = P[Math.max(i - 1, 0)], b = P[Math.min(i + 1, PATH_N - 1)];
    const tx = b[0] - a[0], tz = b[2] - a[2], l = Math.hypot(tx, tz);
    data.set([P[i][0], 0, P[i][2], (P[i][1] * Math.PI) / 180], i * 4);
    data.set([tx / l, 0, tz / l, 0], (PATH_N + i) * 4);
    const q = Math.hypot(P[i][0] - ORIGIN[0], P[i][2] - ORIGIN[1]);
    if (q < best) { best = q; s0 = i * step; }
  }

  // s(t), then world time (slow motion while the arrow hovers) and the faster dust clock
  const keys = RUN.map(([t, m]) => [t, s0 + m]);
  const [t0, a0] = keys[0], [t1, a1] = keys[keys.length - 1], v0 = (keys[1][1] - a0) / (keys[1][0] - t0);
  keys.unshift([t0 - 1.2, a0 - 1.2 * v0]);
  keys.push([t1 + 2, a1 + 2 * V_OUT]);
  const sOf = pchip(keys);
  const DT = 1 / 240, n = Math.ceil((DUR + 0.1) / DT), W = new Float32Array(n + 1), WD = new Float32Array(n + 1);
  const v = (t) => (sOf(t + 0.02) - sOf(t - 0.02)) / 0.04;
  const rate = (t) => { let r = 0; for (let i = -2; i <= 2; i++) r += v(t + i * 0.02) / 5; return Math.min(1, Math.max(0.085, r / V_REF)); };
  const hurry = pchip(DUST_CLOCK);
  for (let i = 0; i < n; i++) {
    const q = (i + 0.5) * DT, r = rate(q);
    W[i + 1] = W[i] + r * DT;
    WD[i + 1] = WD[i] + r * hurry(q) * DT;
  }
  const clock = (T) => (t) => { const f = Math.min(Math.max(t / DT, 0), n - 1e-3), i = Math.floor(f); return T[i] + (T[i + 1] - T[i]) * (f - i); };
  const z = sOf(0);
  const born = (T, pre, channel) => {
    let k = 0;
    for (let i = 0; i < PATH_N; i++) {
      const p = i * step;
      let out;
      if (p <= z) out = ((p - z) / V_IN) * pre;
      else {
        while (k < n && sOf(k * DT) < p) k++;
        if (k >= n) out = 1e3;
        else { const a = sOf((k - 1) * DT), b = sOf(k * DT); out = T[k - 1] + (T[k] - T[k - 1]) * Math.min(Math.max((p - a) / Math.max(b - a, 1e-6), 0), 1); }
      }
      data[(PATH_N + i) * 4 + channel] = out;
    }
  };
  born(W, 1, 1);
  born(WD, hurry(0), 3);

  const flare = (t) => (t < LAUNCH ? 0.4 * Math.exp((t - LAUNCH) * 11) : 0.4 * Math.exp(-(t - LAUNCH) * 5));
  return { L, step, data, s0, sOf, worldTime: clock(W), dustTime: clock(WD), flare, launchS: sOf(LAUNCH), duration: DUR };
}

export function frameAtPath(path, s) {
  const d = path.data;
  const f = Math.min(Math.max(s / path.step, 0), PATH_N - 1.01);
  const i = Math.floor(f);
  const k = f - i;
  const g = (o, c) => d[(o + i) * 4 + c] * (1 - k) + d[(o + i + 1) * 4 + c] * k;

  const px = g(0, 0), py0 = g(0, 1), pz = g(0, 2);
  const bank = g(0, 3);
  const tx0 = g(PATH_N, 0), tz0 = g(PATH_N, 2);
  const tl = Math.hypot(tx0, tz0) || 1;
  const T = [tx0 / tl, 0, tz0 / tl];

  const S = [T[2], 0, -T[0]];
  const cb = Math.cos(bank), sb = Math.sin(bank);
  const U = [S[0] * sb, cb, S[2] * sb];
  const B = [
    T[1] * U[2] - T[2] * U[1],
    T[2] * U[0] - T[0] * U[2],
    T[0] * U[1] - T[1] * U[0],
  ];
  const P = [px, py0 + ARROW_H * cb - 0.05, pz];
  return { P, T, U, B, S, bank, ground: py0 };
}

/**
 * Polar ground grid in (angle, radius) parameters; the vertex shader fans it out around the camera,
 * dense underfoot and sparse towards the horizon.
 */
export function buildPolarGrid(nr = 520, na = 400) {
  const vertices = new Float32Array(nr * na * 2);
  const indices = new Uint32Array((nr - 1) * (na - 1) * 6);
  let ii = 0;
  for (let j = 0; j < nr; j++) {
    for (let i = 0; i < na; i++) {
      const k = (j * na + i) * 2;
      vertices[k] = (i / (na - 1)) * 2 - 1;
      vertices[k + 1] = j / (nr - 1);
      if (j < nr - 1 && i < na - 1) {
        const a = j * na + i;
        indices[ii++] = a; indices[ii++] = a + 1; indices[ii++] = a + na;
        indices[ii++] = a + 1; indices[ii++] = a + na + 1; indices[ii++] = a + na;
      }
    }
  }
  return { vertices, indices, indexCount: indices.length };
}

/**
 * EXACT port of arsrelate/arrow-over-black-sand headGeometry()!
 * 9-vertex arrow chevron polygon, extruded depth = 2*(TH-b) with bevel b = 0.014,
 * centered at z=0 in local space (x = forward along T, y = up along U, z = thickness along B).
 * Vertex layout: [px, py, pz, nx, ny, nz] (6 floats per vertex).
 */
export function buildArrowHeadMesh() {
  const SH = ARROW_SH;
  const TH = ARROW_TH;
  const e = 0.70;
  const b = 0.014;
  // Counter-clockwise outer contour in XY (tip at origin, pointing +X)
  const poly = [
    [0, 0],
    [-1.0, 1.0],
    [-1.21, 0.79],
    [-0.676, SH],
    [-e - 0.06, SH],
    [-e - 0.06, -SH],
    [-0.676, -SH],
    [-1.21, -0.79],
    [-1.0, -1.0],
  ];

  // Compute unit miter normals (outward) for beveled perimeter ring
  const n = poly.length;
  function edgeNormal(a, c) {
    const dx = c[0] - a[0], dy = c[1] - a[1];
    // For CCW winding, outward normal is (dy, -dx)
    const l = Math.hypot(dx, dy) || 1;
    return [dy / l, -dx / l];
  }
  const vNorms = poly.map((_, i) => {
    const prev = poly[(i - 1 + n) % n];
    const curr = poly[i];
    const next = poly[(i + 1) % n];
    const n0 = edgeNormal(prev, curr);
    const n1 = edgeNormal(curr, next);
    let mx = n0[0] + n1[0];
    let my = n0[1] + n1[1];
    const ml = Math.hypot(mx, my) || 1;
    mx /= ml; my /= ml;
    const dot = Math.max(0.35, mx * n0[0] + my * n0[1]);
    return { dir: [mx, my], scale: 1.0 / dot };
  });

  // 2-segment bevel inset from outer edge -> matches Three.js bevelOffset: -b, bevelThickness: b, bevelSegments: 2
  const zInner = TH - b;
  function ringAt(inset, z) {
    return poly.map((p, i) => [
      p[0] - vNorms[i].dir[0] * vNorms[i].scale * inset,
      p[1] - vNorms[i].dir[1] * vNorms[i].scale * inset,
      z,
    ]);
  }
  const rings = [
    { pts: ringAt(b,  TH),       nz: 1.0,  nr: 0.0 },
    { pts: ringAt(b * 0.29, zInner + b * 0.71), nz: 0.71, nr: 0.71 },
    { pts: ringAt(0,  zInner),   nz: 0.0,  nr: 1.0 },
    { pts: ringAt(0, -zInner),   nz: 0.0,  nr: 1.0 },
    { pts: ringAt(b * 0.29, -zInner - b * 0.71), nz: -0.71, nr: 0.71 },
    { pts: ringAt(b, -TH),       nz: -1.0, nr: 0.0 },
  ];

  const data = [];
  function pushVert(p, norm) {
    const l = Math.hypot(norm[0], norm[1], norm[2]) || 1;
    data.push(p[0], p[1], p[2], norm[0] / l, norm[1] / l, norm[2] / l);
  }
  function pushTri(a, bPt, c, na, nb, nc) {
    pushVert(a, na);
    pushVert(bPt, nb);
    pushVert(c, nc);
  }

  // Exact ear-clipping triangulation of the 9-vertex concave arrow polygon (robust & clean!)
  const capTris = [
    // Upper wing
    [0, 1, 2], [0, 2, 3],
    // Central shaft body
    [0, 3, 4], [0, 4, 5], [0, 5, 6],
    // Lower wing
    [0, 6, 7], [0, 7, 8],
  ];

  // Front (+Z) and back (-Z) flat glowing faces
  for (const [i0, i1, i2] of capTris) {
    pushTri(rings[0].pts[i0], rings[0].pts[i1], rings[0].pts[i2], [0, 0, 1], [0, 0, 1], [0, 0, 1]);
    pushTri(rings[5].pts[i0], rings[5].pts[i2], rings[5].pts[i1], [0, 0, -1], [0, 0, -1], [0, 0, -1]);
  }

  // Beveled perimeter strips & straight side walls
  for (let r = 0; r < rings.length - 1; r++) {
    const R0 = rings[r], R1 = rings[r + 1];
    for (let i = 0; i < n; i++) {
      const ni = (i + 1) % n;
      const en = edgeNormal(poly[i], poly[ni]);
      const n0 = [en[0] * R0.nr, en[1] * R0.nr, R0.nz];
      const n1 = [en[0] * R1.nr, en[1] * R1.nr, R1.nz];
      pushTri(R0.pts[i], R1.pts[i], R1.pts[ni], n0, n1, n1);
      pushTri(R0.pts[i], R1.pts[ni], R0.pts[ni], n0, n1, n0);
    }
  }

  return {
    vertices: new Float32Array(data),
    vertexCount: data.length / 6,
  };
}

/**
 * EXACT port of arsrelate/arrow-over-black-sand trailGeometry(nu=120, nv=24)!
 * Solid dissolving rectangular light-ribbon directly behind the arrow's tail stub.
 * Vertex layout: [u, v, off, k] (4 floats per vertex).
 */
export function buildTrailGeometry(nu = 120, nv = 24) {
  const verts = [];
  const idx = [];
  let base = 0;
  for (const [k, off] of [[0, -1], [0, 1], [1, -1], [1, 1]]) {
    for (let i = 0; i <= nu; i++) {
      for (let j = 0; j <= nv; j++) {
        verts.push(i / nu, (j / nv) * 2 - 1, off, k);
        if (i < nu && j < nv) {
          const q = base + i * (nv + 1) + j;
          idx.push(q, q + 1, q + nv + 1, q + 1, q + nv + 2, q + nv + 1);
        }
      }
    }
    base += (nu + 1) * (nv + 1);
  }
  return {
    vertices: new Float32Array(verts),
    indices: new Uint32Array(idx),
    indexCount: idx.length,
  };
}

/**
 * EXACT port of arsrelate/arrow-over-black-sand threadsGeometry(nu=300)!
 * 34 instanced camera-facing silk light threads streaming up to 64m behind the arrow!
 */
export function buildThreadsGeometry(nu = 300) {
  let sd = 91;
  const R = () => (sd = (sd * 16807) % 2147483647) / 2147483647;
  const T = [];
  const hero = [
    [-0.86, 0.034, 0.62, 1.0],
    [-0.73, 0.020, 0.40, 0.8],
    [0.86, 0.034, 0.62, 1.05],
    [0.72, 0.019, 0.38, 0.85],
    [0.05, 0.040, 0.50, 0.95],
    [-0.36, 0.026, 0.34, 0.8],
    [0.41, 0.028, 0.38, 0.85],
    [-0.60, 0.15, 0.085, 0.80],
    [0.0, 0.17, 0.10, 0.85],
    [0.60, 0.15, 0.085, 0.80],
  ];
  for (const [y, w, inten, len] of hero) {
    T.push([y, w > 0.1 ? 0 : (R() - 0.5) * 0.5, w, inten, len, w > 0.1 ? 0.3 : R()]);
  }
  for (let k = 0; k < 24; k++) {
    T.push([
      -0.95 + (1.9 * (k + 0.1 + 0.8 * R())) / 24,
      (R() - 0.5) * 1.7,
      0.005 + 0.011 * R() * R(),
      0.10 + 0.42 * R() * R(),
      0.35 + 0.65 * R(),
      R(),
    ]);
  }

  const pos = [];
  const idx = [];
  for (let i = 0; i <= nu; i++) {
    pos.push(i / nu, -1, i / nu, 1);
    if (i < nu) {
      const q = i * 2;
      idx.push(q, q + 1, q + 2, q + 1, q + 3, q + 2);
    }
  }
  // Instance attribute packed: [y, z, width, intensity, len, tint, 0, 0] -> two vec4s
  const instA = new Float32Array(T.length * 4);
  const instB = new Float32Array(T.length * 4);
  for (let i = 0; i < T.length; i++) {
    instA[i * 4 + 0] = T[i][0];
    instA[i * 4 + 1] = T[i][1];
    instA[i * 4 + 2] = T[i][2];
    instA[i * 4 + 3] = 0;
    instB[i * 4 + 0] = T[i][3];
    instB[i * 4 + 1] = T[i][4];
    instB[i * 4 + 2] = T[i][5];
    instB[i * 4 + 3] = 0;
  }
  return {
    vertices: new Float32Array(pos),
    indices: new Uint32Array(idx),
    indexCount: idx.length,
    instA,
    instB,
    instanceCount: T.length,
  };
}
