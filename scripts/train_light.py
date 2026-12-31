"""Distill volume transport and azimuthal vortex speed into a portable INT8 field."""
from pathlib import Path
import json
import numpy as np

root = Path(__file__).resolve().parents[1]
scratch = root / '.scratch'
scratch.mkdir(exist_ok=True)
rng = np.random.default_rng(1957)


def unit(n):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def dot(a, b):
    return np.einsum('ij,ij->i', a, b)


def trace(p, d, light, paths):
    """Backward random flights inside a unit ball. Next-event estimate at each vertex.
    Phase function (1 + 0.72 cos(theta)) / 4pi. Sun radiance scaled by 4pi.
    """
    n = len(p)
    radiance = np.zeros(n)
    for _ in range(paths):
        x = p.copy()
        view = np.broadcast_to([0., 0., 1.], p.shape)
        throughput = np.ones(n)
        for bounce in range(5):
            s = dot(x, light)
            exit_distance = np.sqrt(np.maximum(0, s*s + 1 - dot(x, x))) - s
            radiance += throughput * (1 - .72*dot(view, light)) * np.exp(-d*exit_distance)
            if bounce == 4:
                break
            # Isotropic direction proposal, exact free path sampling, albedo 0.58.
            w = unit(n)
            x += w * (rng.exponential(size=n)/d)[:, None]
            throughput *= .58 * (1 - .72*dot(view, w)) * (dot(x, x) < 1)
            view = -w
            x[throughput == 0] = 0
    return radiance / paths


def samples(n, paths):
    p = unit(n) * rng.uniform(size=(n, 1)) ** (1/3)
    light = unit(n)
    d = rng.uniform(.25, 6, n)
    r2 = dot(p, p)
    mu = dot(p, light)
    x = np.stack((r2, mu, d/6, mu*d/6, p[:, 2], light[:, 2],
                  r2*r2, mu*mu), axis=1)
    y = trace(p, d, light, paths)
    return x, y, np.column_stack((p, d, light, y))


x, y, _ = samples(32768, 96)
xt, yt, reference = samples(2048, 512)
# A single ReLU hidden layer with Adam and a fixed, bounded training budget.
params = [rng.normal(0, .35, (8, 32)), rng.normal(0, .15, 32),
          rng.normal(0, .2, 32), np.zeros(1)]
m = [np.zeros_like(a) for a in params]
v = [np.zeros_like(a) for a in params]
for step in range(1, 9601):
    idx = rng.integers(0, len(x), 512)
    a, b, c, e = params
    h = np.maximum(0, x[idx] @ a + b)
    delta = (h @ c + e - y[idx])/len(idx)
    dh = delta[:, None] * c * (h > 0)
    grads = [x[idx].T @ dh, dh.sum(0), h.T @ delta, delta.sum(keepdims=True)]
    for i, g in enumerate(grads):
        m[i] = .9*m[i] + .1*g
        v[i] = .999*v[i] + .001*g*g
        params[i] -= (.006 if step < 8200 else .001)*m[i]/(np.sqrt(v[i])+1e-8)

# Fit a compact radial ReLU network to Lamb-Oseen angular velocity.
r = np.linspace(.00001, 1, 2000)
knots = np.arange(16)/16
design = np.column_stack((np.maximum(r[:, None]-knots, 0), np.ones(len(r))))
flow = np.linalg.lstsq(design, -np.expm1(-6*r)/(6*r), rcond=None)[0]
scales, packed, approx = [], [], []
for layer in [params[0].T, params[1], params[2], flow[:-1]]:
    scale = np.float32(np.abs(layer).max()/127)
    q = np.rint(layer/scale).astype(np.int8)
    scales.append(scale)
    packed.append(q.tobytes())
    approx.append(q.astype(float)*scale)
# Four per-layer scales, two scalar offsets and two alignment words.
header = np.array([*scales, params[3][0], flow[-1], 0, 0], dtype='<f4')
blob = header.tobytes() + b''.join(packed)
(root/'assets'/'field.bin').write_bytes(blob)
a, b, c, w = approx
pred = np.clip(np.maximum(0, xt @ a.T + b) @ c + header[4], 0, 2)
mse = np.mean((pred - yt)**2)
report = dict(bytes=len(blob), training_points=len(x), held_out_points=len(yt),
              reference_paths=512, mse=mse, psnr_peak=2, psnr_db=10*np.log10(4/mse),
              vortex_rmse=np.sqrt(np.mean((design @ np.r_[w, header[5]] + np.expm1(-6*r)/(6*r))**2)))
print(json.dumps(report, indent=2))
(scratch/'training.json').write_text(json.dumps(report, indent=2))
np.savez(scratch/'reference.npz', features=xt, target=yt, prediction=pred)
reference.astype('<f4').tofile(scratch/'reference.bin')
