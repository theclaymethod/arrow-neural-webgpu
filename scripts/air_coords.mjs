// Path coordinates of the original's air grid, for scripts/distill_air.py:
//   node scripts/air_coords.mjs <dir with meta.json>  ->  <dir>/coords.bin, <dir>/arrow.json
// coords.bin: Float32 per grid column (z rows, x columns): distance along the path, signed offset
// to its side, road height, tangent x, tangent z. arrow.json: where the arrow is at each stored moment.
import { readFileSync, writeFileSync } from "node:fs";
import { buildReferencePath, PATH_N } from "../geometry.js";
import { bakeTerrain } from "../terrain.js";

const dir = process.argv[2];
const meta = JSON.parse(readFileSync(`${dir}/meta.json`, "utf8"));
const path = buildReferencePath();
bakeTerrain(path);
const d = path.data;

const [w, , depth] = meta.n;
const out = new Float32Array(w * depth * 5);
for (let k = 0; k < depth; k++) {
  const z = meta.org[2] + ((k + 0.5) / depth) * meta.size[2];
  for (let i = 0; i < w; i++) {
    const x = meta.org[0] + ((i + 0.5) / w) * meta.size[0];
    let best = 1e18;
    const o = (k * w + i) * 5;
    for (let j = 0; j < PATH_N - 1; j++) {
      const ax = d[j * 4], az = d[j * 4 + 2], abx = d[j * 4 + 4] - ax, abz = d[j * 4 + 6] - az;
      const t = Math.min(Math.max(((x - ax) * abx + (z - az) * abz) / (abx * abx + abz * abz), 0), 1);
      const qx = x - (ax + abx * t), qz = z - (az + abz * t), q = qx * qx + qz * qz;
      if (q >= best) continue;
      best = q;
      const tx = d[(PATH_N + j) * 4] * (1 - t) + d[(PATH_N + j + 1) * 4] * t;
      const tz = d[(PATH_N + j) * 4 + 2] * (1 - t) + d[(PATH_N + j + 1) * 4 + 2] * t;
      const l = Math.hypot(tx, tz);
      out[o] = (j + t) * path.step;
      out[o + 1] = (qx * abz - qz * abx) / Math.hypot(abx, abz);
      out[o + 2] = d[j * 4 + 1] * (1 - t) + d[j * 4 + 5] * t;
      out[o + 3] = tx / l;
      out[o + 4] = tz / l;
    }
  }
}
writeFileSync(`${dir}/coords.bin`, Buffer.from(out.buffer));

// The same lead-in as app.js: before the take the arrow flies in at 60 m/s while the dust clock runs 2.2x fast
const arrowAt = (dustT) => {
  if (dustT <= 0) return path.sOf(0) + (dustT / 2.2) * 60;
  let lo = 0, hi = path.duration;
  for (let i = 0; i < 30; i++) {
    const mid = (lo + hi) / 2;
    if (path.dustTime(mid) < dustT) lo = mid;
    else hi = mid;
  }
  return path.sOf(hi);
};
writeFileSync(`${dir}/arrow.json`, JSON.stringify({ step: path.step, s: meta.times.map(arrowAt) }));
