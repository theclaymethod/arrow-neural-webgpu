// Relate Studio's coast/spray.js uses two sides of a 2 cm grid and a moving
// window of droplet families. Keep both anchored to metres along the path.
import { PATH_N } from "./geometry.js";
import { smoothstep } from "./terrain.js";

export const FOOT = 1.25;
export const SHEET_ROWS = 640;
export const SHEET_COLS = 26;

export function buildSpray(path, inland, budget) {
  const scale = Math.min(1, budget / 1_048_576);
  const drops = Math.round(170_000 * scale), mist = Math.round(4_200 * scale);
  // Append wetness and speed at emission. Looking up today's speed instead
  // would make old sheets disappear at once when the arrow accelerates.
  const data = new Float32Array(PATH_N * 12);
  data.set(path.data);
  let t = 0, start = Infinity;
  for (let i = 0; i < PATH_N; i++) {
    const s = i * path.step;
    while (t < path.duration && path.sOf(t) < s + FOOT) t += 1 / 240;
    const q = Math.min(t, path.duration - 0.05);
    const speed = (path.sOf(q + 0.02) - path.sOf(q - 0.02)) / 0.04;
    const wet = 1 - smoothstep(10, 19, inland(data[i * 4], data[i * 4 + 2]));
    if (wet > 0.30) start = Math.min(start, s - path.step + FOOT);
    data.set([wet, smoothstep(7, 30, speed)], (2 * PATH_N + i) * 4);
  }

  const indices = new Uint16Array((SHEET_ROWS - 1) * (SHEET_COLS - 1) * 6);
  let k = 0;
  for (let row = 0; row < SHEET_ROWS - 1; row++) {
    for (let col = 0; col < SHEET_COLS - 1; col++) {
      const i = row * SHEET_COLS + col, j = i + SHEET_COLS;
      indices.set([i, i + 1, j, i + 1, j + 1, j], k);
      k += 6;
    }
  }
  return { data, indices, drops, mist, start };
}
