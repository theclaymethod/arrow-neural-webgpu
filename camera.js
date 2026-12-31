// Port of the original's camera operator (source/src/operator.js, timeline.js, coast/shot.js "main" take):
// the whole take is solved up front as the smoothest yaw/pitch that keeps the arrow at its framing keys.

import { frameAtPath, ARROW_H } from "./geometry.js";

const HZ = 120, RAD = Math.PI / 180, MU = 20, P0 = 0.5;
export const SHOT_DUR = 19;

const ARC = [[5.4, 2.5, 18.2], [3.2, 2.6, 14.6], [1.2, 3.8, 11.4], [0.5, 5.7, 9.7], [1.5, 6.5, 9.1], [3.2, 5.8, 9.1], [4.8, 4.6, 9.4], [5.7, 3.6, 10.2], [5.9, 2.9, 11.6]];
const DOLLY = [[0, 0], [1.2, 0.085], [2.2, 0.22], [3.0, 0.375], [3.7, 0.5], [4.4, 0.575], [5.3, 0.655], [6.2, 0.735], [7.0, 0.8], [8.4, 0.88], [10.9, 0.985]];
const RIG = {
  mix: [[0, 0], [5.9, 0], [7.2, 0.24], [8.4, 0.74], [9.7, 1], [19, 1]],
  ride: [[0, -14, 3.4, 5], [6.6, -13, 3.2, 5.5], [8.4, -13, 2.6, 6.8], [9.8, -9.5, 1.7, 7.4], [11.3, -3.4, 1.05, 7.4], [12.4, -2.6, 0.8, 7.0], [13.6, -4.6, 0.9, 6.4], [14.6, -6.6, 1.15, 5.8], [15.4, -9.5, 1.5, 6.2], [16.8, -12.5, 2.2, 8.2], [19, -16.5, 4.0, 11.5]],
  frame: [[0, 0.3, -0.08, 1.6], [1.6, 0.36, -0.07, 1.3], [2.3, 0.42, -0.09, 0.45], [2.78, 0.3, -0.1, 0.22], [3.03, 0.07, -0.13, 0.18], [3.28, -0.15, -0.18, 0.16], [3.55, 0.03, -0.21, 0.15], [4.0, 0.24, -0.22, 0.17], [5.0, 0.28, -0.19, 0.25],
    [5.6, 0.08, -0.1, 0.3], [6.15, -0.3, 0.02, 0.28], [6.45, -0.12, 0.06, 0.24], [6.85, 0.26, 0.02, 0.24], [7.4, 0.26, -0.1, 0.28], [8.4, 0.1, -0.1, 0.22], [9.8, -0.04, -0.1, 0.2], [11.0, -0.14, 0.06, 0.2], [12.6, -0.06, 0.1, 0.24], [14.2, 0.06, 0.06, 0.24], [14.9, 0.1, -0.02, 0.26], [15.8, 0.12, -0.1, 0.24], [17.2, 0.14, -0.14, 0.4], [20, 0.1, -0.16, 0.6]],
  fov: [[0, 38], [1.8, 39], [3.0, 45], [4.1, 37.5], [6.05, 33], [6.7, 47], [7.8, 50], [9.6, 46], [11.2, 41], [13.6, 39], [14.6, 43], [15.3, 52], [17, 46], [20, 40]],
  delay: [[0, 0], [5.9, 0.02], [6.3, 0.045], [7.2, 0.03], [9, 0.02], [14.6, 0.03], [15.2, 0.045], [16.5, 0.02], [20, 0]],
  lean: [-5, 34, 0.55], glide: 0.34, tau: 1.9, shake: 0.45,
};

// Monotone cubic Hermite (Fritsch-Carlson): no overshoot between keys.
export function pchip(k) {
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

// min Σ w(x−goal)² + μ Σ(velocity)² + λ Σ(jerk)², banded LDLᵀ.
function smoothest(goal, w, tau) {
  const n = goal.length, lam = (Math.pow(tau * HZ, 6) * MU) / (0.1 * HZ) ** 2, c = [-1, 3, -3, 1];
  const B = Array.from({ length: 4 }, () => new Float64Array(n)), x = new Float64Array(n);
  for (let i = 0; i < n; i++) { B[0][i] = w[i]; x[i] = w[i] * goal[i]; }
  for (let i = 0; i + 3 < n; i++) for (let a = 0; a < 4; a++) for (let b = a; b < 4; b++) B[b - a][i + a] += lam * c[a] * c[b];
  for (let i = 0; i + 1 < n; i++) { B[0][i] += MU; B[0][i + 1] += MU; B[1][i] -= MU; }
  const D = B[0], L = [null, B[1], B[2], B[3]];
  for (let i = 0; i < n; i++) {
    for (let k = 1; k <= 3 && i + k < n; k++) {
      const f = L[k][i] / D[i];
      for (let m = k; m <= 3 && i + m < n; m++) (m === k ? D : L[m - k])[i + k] -= f * L[m][i];
      x[i + k] -= f * x[i];
      if (k === 3 || i + k === n - 1) for (let q = 1; q <= k; q++) L[q][i] /= D[i];
    }
  }
  for (let i = n - 1; i >= 0; i--) {
    x[i] /= D[i];
    for (let k = 1; k <= 3 && i + k < n; k++) x[i] -= L[k][i] * x[i + k];
  }
  return x;
}

function gauss(a, sig) {
  const s = sig * HZ, r = Math.ceil(s * 3), n = a.length, o = new Float64Array(n);
  const g = new Float64Array(2 * r + 1);
  for (let k = -r; k <= r; k++) g[k + r] = Math.exp((-k * k) / (2 * s * s));
  for (let i = 0; i < n; i++) {
    let v = 0, w = 0;
    for (let k = -r; k <= r; k++) { v += a[Math.min(Math.max(i + k, 0), n - 1)] * g[k + r]; w += g[k + r]; }
    o[i] = v / w;
  }
  return o;
}

// Centripetal Catmull-Rom with arc-length lookup (three.js CatmullRomCurve3 + getPointAt, 200 divisions)
function arcCurve(pts) {
  const l = pts.length;
  const at = (i) => (i < 0 ? pts[0].map((v, c) => 2 * v - pts[1][c]) : i >= l ? pts[l - 1].map((v, c) => 2 * v - pts[l - 2][c]) : pts[i]);
  const point = (t) => {
    const p = (l - 1) * t;
    let k = Math.floor(p), w = p - k;
    if (w === 0 && k === l - 1) { k = l - 2; w = 1; }
    const p0 = at(k - 1), p1 = at(k), p2 = at(k + 1), p3 = at(k + 2);
    const dsq = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2;
    let dt0 = Math.pow(dsq(p0, p1), 0.25), dt1 = Math.pow(dsq(p1, p2), 0.25), dt2 = Math.pow(dsq(p2, p3), 0.25);
    if (dt1 < 1e-4) dt1 = 1; if (dt0 < 1e-4) dt0 = dt1; if (dt2 < 1e-4) dt2 = dt1;
    return [0, 1, 2].map((c) => {
      let t1 = (p1[c] - p0[c]) / dt0 - (p2[c] - p0[c]) / (dt0 + dt1) + (p2[c] - p1[c]) / dt1;
      let t2 = (p2[c] - p1[c]) / dt1 - (p3[c] - p1[c]) / (dt1 + dt2) + (p3[c] - p2[c]) / dt2;
      t1 *= dt1; t2 *= dt1;
      return p1[c] + t1 * w + (-3 * p1[c] + 3 * p2[c] - 2 * t1 - t2) * w * w + (2 * p1[c] - 2 * p2[c] + t1 + t2) * w * w * w;
    });
  };
  const DIV = 200, len = [0];
  let last = point(0);
  for (let i = 1; i <= DIV; i++) {
    const q = point(i / DIV);
    len.push(len[i - 1] + Math.hypot(q[0] - last[0], q[1] - last[1], q[2] - last[2]));
    last = q;
  }
  return (u) => {
    const target = u * len[DIV];
    let lo = 0, hi = DIV;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (len[mid] < target) lo = mid + 1; else if (len[mid] > target) hi = mid - 1; else { hi = mid; break; }
    }
    const i = Math.max(hi, 0);
    if (len[i] === target || i >= DIV) return point(i / DIV);
    return point((i + (target - len[i]) / (len[i + 1] - len[i])) / DIV);
  };
}

/**
 * Solves the camera for the whole take. `sOf(t)` is the arrow's distance along the path,
 * `ground(x, z)` the terrain height. Returns t -> { eye, yaw, pitch, roll, fov } (degrees).
 */
export function planCamera(path, sOf, ground) {
  const n = Math.ceil((SHOT_DUR + 2 * P0) * HZ) + 1, T = (i) => i / HZ - P0;
  const arc = arcCurve(ARC), dolly = pchip(DOLLY), blend = pchip(RIG.mix);
  const ride = [1, 2, 3].map((c) => pchip(RIG.ride.map((k) => [k[0], k[c]])));

  const pos = [];
  for (let i = 0; i < n; i++) {
    const t = T(i), m = Math.min(Math.max(blend(t), 0), 1);
    let a = null, b = null;
    if (m < 1) a = arc(Math.min(Math.max(dolly(t), 0), 1));
    if (m > 0) {
      const s = sOf(t);
      let tx = 0, tz = 0;
      for (let k = -6; k <= 6; k++) { const f = frameAtPath(path, s + k * 2), g = Math.exp((-k * k) / 14); tx += f.T[0] * g; tz += f.T[2] * g; }
      const tl = Math.hypot(tx, tz); tx /= tl; tz /= tl;
      const P = frameAtPath(path, s - 0.9 * ARROW_H).P, fwd = ride[0](t), left = ride[2](t);
      b = [P[0] + tx * fwd + tz * left, ride[1](t), P[2] + tz * fwd - tx * left];
    }
    pos.push(a && b ? a.map((v, c) => v + (b[c] - v) * m) : a || b);
  }
  const g = gauss(Float64Array.from(pos, (p) => ground(p[0], p[2])), 0.3);
  const X = gauss(Float64Array.from(pos, (p) => p[0]), RIG.glide);
  const Y = gauss(Float64Array.from(pos, (p, i) => p[1] + g[i]), RIG.glide);
  const Z = gauss(Float64Array.from(pos, (p) => p[2]), RIG.glide);
  const lens = pchip(RIG.fov), fov = gauss(Float64Array.from({ length: n }, (_, i) => lens(T(i))), 0.11);
  const key = (c) => pchip(RIG.frame.map((f) => [f[0], f[c]])), cx = key(1), cy = key(2), cw = key(3), delay = pchip(RIG.delay);

  const yawT = new Float64Array(n), pitT = new Float64Array(n), w = new Float64Array(n);
  let prev = 0;
  for (let i = 0; i < n; i++) {
    const t = T(i), f = frameAtPath(path, sOf(t - delay(t)) - 1.1).P;
    const dx = f[0] - X[i], dy = f[1] - Y[i], dz = f[2] - Z[i];
    const tv = Math.tan((fov[i] * RAD) / 2), pitA = Math.atan2(dy, Math.hypot(dx, dz)), pc = pitA - Math.atan(cy(t) * tv);
    let y = Math.atan2(dx, -dz) - Math.atan((cx(t) * tv * (16 / 9) * Math.cos(pitA - pc)) / Math.cos(pc));
    while (y - prev > Math.PI) y -= 2 * Math.PI;
    while (y - prev < -Math.PI) y += 2 * Math.PI;
    prev = y;
    yawT[i] = y; pitT[i] = pc; w[i] = cw(t);
  }
  const wt = (q) => w.map((x) => MU / (x * q * HZ) ** 2);
  const yaw = smoothest(yawT, wt(1), 0.085 * RIG.tau), pit = smoothest(pitT, wt(1.4), 0.12 * RIG.tau);
  const [lim, rate, sig] = RIG.lean;
  const roll = gauss(Float64Array.from({ length: n }, (_, i) => {
    const a = Math.max(i - 1, 0), b = Math.min(i + 1, n - 1);
    return lim * Math.tanh((yaw[b] - yaw[a]) / ((b - a) / HZ) / RAD / rate);
  }), sig);

  const at = (a, t) => {
    const f = Math.min(Math.max((t + P0) * HZ, 0), n - 1.001), i = Math.floor(f);
    return a[i] + (a[i + 1] - a[i]) * (f - i);
  };
  const wob = (t, f, p) => Math.sin(t * f + p) * 0.6 + Math.sin(t * f * 2.17 + p * 1.7) * 0.4;

  // Planned camera plus the operator's hand: slow breathing and the buffet of a close fast pass.
  return (t) => {
    const eye = [at(X, t), at(Y, t), at(Z, t)];
    const P = frameAtPath(path, sOf(t)).P, d = Math.hypot(eye[0] - P[0], eye[1] - P[1], eye[2] - P[2]);
    const v = Math.abs(sOf(t + 0.02) - sOf(t - 0.02)) / 0.04;
    const sh = RIG.shake * Math.max(0, 1 - d / 24) ** 2 * Math.min(v / 40, 1);
    eye[1] = Math.max(eye[1], ground(eye[0], eye[2]) + 0.6);
    return {
      eye,
      yaw: at(yaw, t) / RAD + wob(t, 41, 1) * sh * 0.3 + wob(t, 0.8, 0) * 0.1,
      pitch: at(pit, t) / RAD + wob(t, 47, 3) * sh * 0.36 + wob(t, 0.7, 2) * 0.08,
      roll: at(roll, t) + wob(t, 37, 5) * sh * 0.5 + wob(t, 0.5, 4) * 0.12,
      fov: at(fov, t),
    };
  };
}
