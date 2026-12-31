// Gust table for the dust: where along the path sand is thrown, how hard, in which direction and how much.
// Port of the original's events.js + Sand.table(), so the plume breaks in the same places as the reference take.

import { frameAtPath, PATH_N } from "./geometry.js";
import { HERO_C, smoothstep } from "./terrain.js";

export const EMIT = 1.18;
export const DUST_T0 = -3;
const KIND_SPACING = [1.55, 0.5, 0.24];
const mix = (a, b, k) => a + (b - a) * k;

function rng(seed) {
  let x = Math.imul(seed, 2654435761) >>> 0;
  return () => {
    x ^= x << 13; x >>>= 0;
    x ^= x >>> 17;
    x ^= x << 5; x >>>= 0;
    return x / 4294967296;
  };
}

function norm3(v) {
  const l = Math.hypot(v[0], v[1], v[2]) || 1;
  return [v[0] / l, v[1] / l, v[2] / l];
}

function makeEvents(path, seed, launchS) {
  const g = [];
  { const R = rng(seed * 77 + 5); for (let i = 0; i < 400; i++) g.push(R()); }
  const wave = (s) => {
    const f = Math.max(s, 0) / 4.6, i = Math.floor(f) % 399, k = f - Math.floor(f), u = k * k * (3 - 2 * k);
    const f2 = Math.max(s, 0) / 1.9, j = (Math.floor(f2) + 137) % 399, k2 = f2 - Math.floor(f2), u2 = k2 * k2 * (3 - 2 * k2);
    return 0.68 * mix(g[i], g[i + 1], u) + 0.32 * mix(g[j], g[j + 1], u2);
  };
  const add = (a, b, k) => [a[0] + b[0] * k, a[1] + b[1] * k, a[2] + b[2] * k];
  const out = [];
  KIND_SPACING.forEach((D, kind) => {
    const R = rng(seed * 1013 + kind * 71 + 3), n = Math.floor(path.L / D);
    for (let e = 0; e < n; e++) {
      const h = [R(), R(), R(), R(), R(), R(), R()];
      const sc = (e + 0.2 + 0.6 * h[0]) * D, f = frameAtPath(path, sc), side = -Math.sin(f.bank), w = wave(sc);
      const shot = Math.exp(-(((sc + EMIT - launchS - 0.5) / 2) ** 2)), turn = 0.30 + 0.85 * Math.abs(side);
      let sg = side < 0 ? -1 : 1;
      if (kind === 0 && h[6] > 0.88 && sc < launchS - 60) sg *= -0.55;
      const Q = Math.min(1.25, Math.pow(h[1], kind ? 1.4 : 2.0) * (0.10 + 1.8 * smoothstep(0.36, 0.64, w)) + 0.55 * shot);
      const up = kind === 0 ? mix(0.25, 1.7, h[3] * h[3]) : kind === 1 ? mix(0.35, 1.4, h[3]) : mix(0.2, 0.9, h[3]);
      let dir = add([0, 0, 0], f.S, sg * mix(0.32, 1, h[2]));
      dir = add(dir, [0, 1, 0], up);
      dir = norm3(add(dir, f.T, kind < 2 ? mix(-0.40, 0.20, h[4]) : mix(-0.1, 0.4, h[4])));
      const V0 = kind === 0 ? mix(4, 14, Math.sqrt(Math.min(Q, 1))) * (0.8 + 0.4 * h[4]) : kind === 1 ? mix(3, 9.5, h[2]) * (0.8 + 0.4 * h[4]) : mix(2.4, 7.6, h[1] * Math.sqrt(h[2]));
      const R0 = kind === 0 ? mix(0.12, 0.52, Q) : kind === 1 ? mix(0.045, 0.14, h[1] * h[1]) : 0.07;
      const mass = (kind === 0 ? 0.10 + 10.5 * Q * Q
        : kind === 1 ? 2.0 * (0.08 + 1.8 * h[1] * h[1]) * (0.07 + 1.25 * smoothstep(0.36, 0.66, w))
          : 2.4 * (0.10 + 1.7 * h[1] * h[1]) * (0.35 + w)) * turn * (1 + 0.9 * shot) * D;
      if (kind !== 0) {
        out.push({ kind, s: sc, n: dir, V0, R0, tint: h[5], mass, side });
        continue;
      }
      // a big gust is four unequal jets, otherwise the cloud rolls up into one even mushroom
      for (let j = 0; j < 4; j++) {
        const q = [R(), R(), R(), R(), R(), R()], s2 = sc + (q[0] - 0.5) * D * 0.95, f2 = frameAtPath(path, s2);
        let d2 = add(dir, f2.S, sg * (q[1] - 0.4) * 0.9);
        d2 = add(d2, [0, 1, 0], (q[2] - 0.5) * 0.9);
        d2 = add(d2, f2.T, (q[3] - 0.6) * 0.8);
        d2[1] = Math.max(d2[1], 0.10);
        out.push({
          kind, s: s2, n: norm3(d2), V0: V0 * (0.55 + 0.75 * q[4]), R0: R0 * mix(0.45, 0.8, q[5]),
          tint: Math.min(Math.max(h[5] + (q[2] - 0.5) * 0.8, 0), 1), mass: mass * [0.42, 0.27, 0.19, 0.12][j], side: -Math.sin(f2.bank),
        });
      }
    }
  });
  return out;
}

/**
 * Shares `count` grains between the gusts, most of them around the hero turn.
 *   events: Float32Array, 16 floats per gust -> (birth dust-time, origin xyz) (throw dir, speed)
 *           (jet radius, mass per grain, kind, tint) (path tangent x, z, spacing, d birth / d metre)
 *   ids:    Uint32Array, gust of every grain
 */
export function buildDustTable(path, inland, count, seed = 2) {
  const birth = (s) => {
    const f = Math.min(Math.max((s + EMIT) / path.step, 0), PATH_N - 1.01), i = Math.floor(f);
    const a = path.data[(PATH_N + i) * 4 + 3], b = path.data[(PATH_N + i + 1) * 4 + 3];
    return a + (b - a) * (f - i);
  };
  const end = path.dustTime(path.duration);
  const dry = (s) => {
    const p = frameAtPath(path, Math.round(s / path.step) * path.step).P;
    return Math.max(0, 1 - (1 - smoothstep(10, 19, inland(p[0], p[2]))) * 1.04);
  };
  const ev = makeEvents(path, seed, path.launchS)
    .map((e) => ({ ...e, f: frameAtPath(path, e.s), b: birth(e.s), mass: e.mass * dry(e.s) }))
    .filter((e) => e.b < end && e.b > DUST_T0 - 4 && e.mass > 0.004)
    .sort((a, b) => a.b - b.b);
  let W = 0;
  for (const e of ev) {
    const d = Math.hypot(e.f.P[0] - HERO_C[0], e.f.P[2] - HERO_C[1]) / 17;
    e.w = Math.pow(e.mass, 0.95) * (1 / (1 + d * d * 2.2) + 0.035);
    W += e.w;
  }
  const M = ev.length, events = new Float32Array(M * 16), ids = new Uint32Array(count);
  const offsets = new Uint32Array(M + 1);
  let k = 0, spread = 0;
  ev.forEach((e, i) => {
    const n = i === M - 1 ? count - k : Math.min(count - k, Math.max(24, Math.round((e.w / W) * (count - 24 * M)) + 12));
    offsets[i] = k;
    ids.fill(i, k, k + n);
    k += n;
    const o = e.f.P, S = e.f.S;
    events.set([
      e.b, o[0] + S[0] * e.side * 1.2, e.f.ground + 0.05, o[2] + S[2] * e.side * 1.2,
      e.n[0], e.n[1], e.n[2], e.V0,
      e.R0, n ? e.mass / n : 0, e.kind, e.tint,
      e.f.T[0], e.f.T[2], KIND_SPACING[e.kind], (birth(e.s + 0.2) - birth(e.s - 0.2)) / 0.4,
    ], i * 16);
    // Bound alongPath and the delay in birthOf (grains.wgsl).
    spread = Math.max(spread, Math.log(499) * 0.17 * KIND_SPACING[e.kind] * Math.abs(events[i * 16 + 15]));
  });
  offsets[M] = count;
  const first = (time) => {
    let lo = 0, hi = M;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (events[mid * 16] < time) lo = mid + 1;
      else hi = mid;
    }
    return offsets[lo];
  };
  // Skip expired sand as the camera reaches the spray. Retain absolute IDs
  // so subsampled shadows and reflections use exactly the same grains.
  const active = (time, life) => ({
    start: first(time - life - spread + Math.log(0.02) * 0.022 - 0.001),
    end: first(time + spread + 0.001),
  });
  return { events, ids, count: M, active };
}
