"""Distil the original's simulated air (arrow-over-black-sand, ~160 MiB of velocity frames) into the
INT8 FiLM-looped field the WebGPU dust rides on.

The original stores a 200x24x192 velocity grid for 124 moments of its dust clock. Stirred air trails the
arrow, so the field is learnt in path coordinates, where that wake stands almost still:
  x = offset to the side of the path, y = height above the road, z = distance ahead of the arrow
(x and z through asinh, to keep detail near the arrow), with the moment itself as the FiLM phase.

  .venv/bin/python scripts/distill_air.py            # needs .scratch/ref-arrow/air and node
Writes assets/flow_weights_int8.bin and assets/flow_meta.json.
"""

from __future__ import annotations

import base64
import json
import math
import subprocess
import time
import zlib
from pathlib import Path

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / ".scratch" / "ref-arrow" / "air"
WORK = ROOT / ".scratch" / "air"
ASSETS = ROOT / "assets"

HIDDEN, LOOPS = 40, 2
KEYS = ["win", "bin", "wt", "bt", "wl1", "bl1", "wl2", "bl2", "wo", "bo"]
VEL_SCALE = 12.0
SIDE_K, AHEAD_K = 2.0, 2.5
LOCAL_MIN = np.array([-14.0, -1.0, -64.0], dtype=np.float32)
LOCAL_MAX = np.array([14.0, 5.5, 8.0], dtype=np.float32)
STEPS, BATCH, SAMPLES, HELD_OUT = 14000, 16384, 6_000_000, 300_000


def init_linear(in_d: int, out_d: int, scale: float, rng: np.random.Generator):
    bound = scale * math.sqrt(6.0 / (in_d + out_d))
    w = rng.uniform(-bound, bound, size=(out_d, in_d)).astype(np.float32)
    b = np.zeros((out_d,), dtype=np.float32)
    return mx.array(w), mx.array(b)


def build_film_looped(hidden: int, loops: int, seed: int):
    """Compact FiLM-Looped Fourier MLP:
    Shared spatial recurrent block applied `loops` times with time-conditioned
    FiLM affine modulation (gamma, beta) from 4D periodic time features!
    """
    rng = np.random.default_rng(seed)
    params = {}
    # Spatial encoding: first 21 features (nx,ny,nz + 3 bands sin/cos) -> hidden
    params["win"], params["bin"] = init_linear(21, hidden, 1.0, rng)
    # Time FiLM generator: 4 periodic time features -> (gamma, beta) for each loop (2 * hidden * loops)
    # Using exact sin/cos(2pi t), sin/cos(4pi t) appended/constructed inside forward
    params["wt"], params["bt"] = init_linear(4, 2 * hidden * loops, 0.35, rng)
    # Shared looped residual core block (applied `loops` times)
    params["wl1"], params["bl1"] = init_linear(hidden, hidden, 0.7, rng)
    params["wl2"], params["bl2"] = init_linear(hidden, hidden, 0.5, rng)
    # Output head
    params["wo"], params["bo"] = init_linear(hidden, 3, 0.25, rng)
    return params


def forward_film_looped(params, x24, cos4t, hidden: int, loops: int):
    xs = x24[:, :21]
    # 4D periodic time features: sin(2pi t), cos(2pi t), sin(4pi t), cos(4pi t)
    xt = mx.concatenate([x24[:, 21:24], cos4t], axis=-1)
    h = xs @ params["win"].T + params["bin"]
    h = h * mx.sigmoid(h)

    film = xt @ params["wt"].T + params["bt"]
    for k in range(loops):
        g = 1.0 + film[:, (2 * k) * hidden : (2 * k + 1) * hidden]
        b = film[:, (2 * k + 1) * hidden : (2 * k + 2) * hidden]
        r = h * g + b
        r = r @ params["wl1"].T + params["bl1"]
        r = r * mx.sigmoid(r)
        r = r @ params["wl2"].T + params["bl2"]
        h = h + r
        h = h * mx.sigmoid(h)
    return h @ params["wo"].T + params["bo"]


def unpack():
    """meta.json + frames.u8 from the base64 pieces of the gzipped cache."""
    WORK.mkdir(parents=True, exist_ok=True)
    if (WORK / "frames.u8").exists():
        return json.loads((WORK / "meta.json").read_text())
    count = int((SOURCE / "list.js").read_text().split("n:")[1].split(",")[0])
    inflate, blob = zlib.decompressobj(31), bytearray()
    for i in range(count):
        text = (SOURCE / f"{i:02d}.js").read_text()
        blob += inflate.decompress(base64.b64decode(text[text.index('"') + 1 : text.rindex('"')]))
    blob += inflate.flush()
    n = int.from_bytes(blob[:4], "little")
    meta = json.loads(blob[4 : 4 + n].decode())
    (WORK / "meta.json").write_text(json.dumps(meta))
    (WORK / "frames.u8").write_bytes(blob[4 + n :])
    return meta


def warp(local):
    return np.stack([np.arcsinh(local[:, 0] / SIDE_K), local[:, 1], np.arcsinh(local[:, 2] / AHEAD_K)], axis=-1)


WARP_MIN = warp(LOCAL_MIN[None])[0]
WARP_MAX = warp(LOCAL_MAX[None])[0]
CENTER, HALF = 0.5 * (WARP_MIN + WARP_MAX), 0.5 * (WARP_MAX - WARP_MIN)


def features(local, phase):
    n = np.clip((warp(local) - CENTER) / HALF, -1.0, 1.0)
    th = phase[:, None] * (2.0 * math.pi)
    x = np.concatenate([n, np.sin(n * math.pi), np.cos(n * math.pi), np.sin(2 * n * math.pi), np.cos(2 * n * math.pi),
                        np.sin(4 * n * math.pi), np.cos(4 * n * math.pi), np.sin(th), np.cos(th), np.sin(2 * th)], axis=-1)
    return x.astype(np.float32), np.cos(2 * th).astype(np.float32)


def quantize(params):
    """Per-layer symmetric INT8, as app.js decodes it."""
    scales, ints, back = [], [], {}
    for k in KEYS:
        w = np.array(params[k], dtype=np.float32)
        s = float(np.abs(w).max()) / 127.0 or 1.0
        q = np.clip(np.round(w / s), -127, 127).astype(np.int8)
        scales.append(s)
        ints.append(q.reshape(-1))
        back[k] = mx.array(q.astype(np.float32) * s)
    return np.array(scales, dtype=np.float32).tobytes() + np.concatenate(ints).tobytes(), scales, back


def score(pred, true):
    err = pred - true
    return {
        "rmse_mps": float(np.sqrt(np.mean(err**2))),
        "rel_l2": float(np.linalg.norm(err) / np.linalg.norm(true)),
        "cosine_sim": float(np.sum(pred * true) / (np.linalg.norm(pred) * np.linalg.norm(true))),
        "peak_mps": float(np.abs(true).max()),
        "energy_kept": float(np.mean(pred**2) / np.mean(true**2)),
    }


def main():
    meta = unpack()
    subprocess.run(["node", str(ROOT / "scripts" / "air_coords.mjs"), str(WORK)], check=True)
    w, h, d = meta["n"]
    times = np.array(meta["times"], dtype=np.float32)
    frames = np.memmap(WORK / "frames.u8", dtype=np.uint8, mode="r").reshape(len(times), d, h, w, 3)
    coords = np.fromfile(WORK / "coords.bin", dtype=np.float32).reshape(d, w, 5)
    arrow = np.array(json.loads((WORK / "arrow.json").read_text())["s"], dtype=np.float32)

    # Dust lives low and near the path, so that is where samples go
    rng = np.random.default_rng(7)
    pc = (1.0 / (1.0 + (coords[..., 1] / 7.0) ** 2) + 0.05).reshape(-1)
    py = np.exp(-np.arange(h) * (meta["size"][1] / h) / 2.5) + 0.1
    col = rng.choice(d * w, SAMPLES, p=pc / pc.sum())
    yi = rng.choice(h, SAMPLES, p=py / py.sum())
    fi = rng.integers(0, len(times), SAMPLES)
    zi, xi = col // w, col % w
    c = coords[zi, xi]
    y = meta["org"][1] + (yi + 0.5) / h * meta["size"][1]
    local = np.stack([c[:, 1], y - c[:, 2], c[:, 0] - arrow[fi]], axis=-1)
    phase = 0.5 * (times[fi] - times[0]) / (times[-1] - times[0])

    raw = np.empty((SAMPLES, 3), dtype=np.float32)
    for f in np.unique(fi):
        m = fi == f
        raw[m] = frames[f][zi[m], yi[m], xi[m]]
    q = (raw - 128.0) / 127.0
    world = q * np.abs(q) * meta["vmax"]
    tx, tz = c[:, 3], c[:, 4]
    vel = np.stack([world[:, 0] * tz - world[:, 2] * tx, world[:, 1], world[:, 0] * tx + world[:, 2] * tz], axis=-1).astype(np.float32)
    print(f"samples {SAMPLES:,}  height above road {local[:, 1].min():.2f}..{local[:, 1].max():.2f}  "
          f"ahead {local[:, 2].min():.1f}..{local[:, 2].max():.1f}  rms {np.sqrt(np.mean(vel**2)):.3f} m/s  peak {np.abs(vel).max():.1f}")

    x, c4 = features(local, phase)
    xv, cv, vv = mx.array(x[:HELD_OUT]), mx.array(c4[:HELD_OUT]), vel[:HELD_OUT]
    xt, ct, yt = mx.array(x[HELD_OUT:]), mx.array(c4[HELD_OUT:]), mx.array(vel[HELD_OUT:] / VEL_SCALE)

    params = build_film_looped(HIDDEN, LOOPS, 42)
    fn = lambda p, a, b: forward_film_looped(p, a, b, HIDDEN, LOOPS)
    opt = optim.AdamW(learning_rate=optim.cosine_decay(3e-3, STEPS, end=6e-5), weight_decay=1e-6)
    loss_and_grad = mx.value_and_grad(lambda p, a, b, t: mx.mean((fn(p, a, b) - t) ** 2))
    started, n = time.perf_counter(), xt.shape[0]
    for step in range(STEPS):
        idx = mx.array(rng.integers(0, n, BATCH))
        loss, grads = loss_and_grad(params, xt[idx], ct[idx], yt[idx])
        opt.update(params, grads)
        mx.eval(params, opt.state, loss)
        if step % 2000 == 0 or step == STEPS - 1:
            print(f"  step {step + 1:5d}/{STEPS}  loss {float(loss):.6f}")
    seconds = time.perf_counter() - started

    blob, scales, restored = quantize(params)
    exact = score(np.array(fn(params, xv, cv)) * VEL_SCALE, vv)
    int8 = score(np.array(fn(restored, xv, cv)) * VEL_SCALE, vv)
    print("f32 ", exact)
    print("int8", int8)

    (ASSETS / "flow_weights_int8.bin").write_bytes(blob)
    offsets, at = {}, 0
    for k in KEYS:
        shape = list(params[k].shape)
        offsets[k] = {"offset": at, "size": int(np.prod(shape)), "shape": shape}
        at += offsets[k]["size"]
    source_bytes = int((SOURCE / "list.js").read_text().split("size:")[1].split("}")[0])
    out = {
        "winner": f"film_loop_{HIDDEN}x{LOOPS}",
        "kind": "film_looped",
        "config": {"hidden": HIDDEN, "loops": LOOPS},
        "n_params": at,
        "trained_on": "air frames of arsrelate/arrow-over-black-sand, in path coordinates",
        "source_bytes": source_bytes,
        "source_grid": meta["n"],
        "source_frames": len(times),
        "coords": {"side_k": SIDE_K, "ahead_k": AHEAD_K, "center": CENTER.tolist(), "half": HALF.tolist()},
        "time_range": [float(times[0]), float(times[-1])],
        "box_org": meta["org"],
        "box_size": meta["size"],
        "vel_scale": VEL_SCALE,
        "train_seconds": seconds,
        "keys": KEYS,
        "offsets": offsets,
        "quantization": "int8_per_layer",
        "int8_scales": scales,
        "bytes_int8": len(blob),
        "kib_int8": len(blob) / 1024,
        "compression_ratio_int8_vs_160mib": 160 * 1024 * 1024 / len(blob),
        "metrics_f32": exact,
        "metrics_int8": int8,
    }
    (ASSETS / "flow_meta.json").write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {len(blob):,} B ({len(blob) / 1024:.2f} KiB), {out['compression_ratio_int8_vs_160mib']:,.0f}x smaller than 160 MiB, {seconds:.0f}s")


if __name__ == "__main__":
    main()
