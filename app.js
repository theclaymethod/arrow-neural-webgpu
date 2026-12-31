// Arrow over Black Sand on WebGPU. Two packed fields drive air motion and dust lighting.

import {
  ARROW_H,
  buildArrowHeadMesh,
  buildGrid,
  buildReferencePath,
  buildThreadsGeometry,
  buildTrailGeometry,
  frameAtPath,
} from "./geometry.js";
import { bakeTerrain, buildSwash, coastLines, SEAY, PM_N, SHORE_N } from "./terrain.js";
import { planCamera } from "./camera.js";
import { buildSpray, FOOT, SHEET_COLS } from "./spray.js";
import { buildDustTable, DUST_T0 } from "./dust.js";

const DEFAULT_PARTICLE_COUNT = 1_048_576;
const RAD = Math.PI / 180;
const NEAR = 0.1;
const SHUTTER = 1 / 50;
const TAIL = 0.85;
const SIM_STEP = 0.04;
const DUST_LIFE = 7.7;

// Light of the arrow and its trail as line segments: [back, up] -> [back, up] in half-heights, strength
const LAMPS = [
  [0.05, 0.05, 1.1, 0.9, 1], [0.05, -0.05, 1.1, -0.9, 1], [0.1, 0, 2.2, 0, 1],
  [2.2, 0, 4.8, 0, 0.66], [4.8, 0, 9, 0, 0.40], [9, 0, 15, 0, 0.22],
];

// Deep shadow maps of the dust (cells x, y, layers, tiles per atlas row); lit.wgsl holds the same numbers
const VOLUMES = [
  { entry: "vs_volC", n: [288, 162, 48], tiles: 8 },
  { entry: "vs_volH", n: [256, 256, 32], tiles: 8 },
  { entry: "vs_volS", n: [640, 128, 16], tiles: 4 },
];
const VOL_EVERY = 4;
const MIST_EVERY = 14;
const BLOOM_LEVELS = 7;

const clamp = (x, a, b) => Math.min(Math.max(x, a), b);

const vec3 = {
  add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  scale: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ],
  len: (a) => Math.hypot(a[0], a[1], a[2]),
  norm: (a) => {
    const l = Math.hypot(a[0], a[1], a[2]) || 1;
    return [a[0] / l, a[1] / l, a[2] / l];
  },
};

function mat4Mul(a, b, out) {
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      let s = 0;
      for (let k = 0; k < 4; k++) s += a[k * 4 + r] * b[c * 4 + k];
      out[c * 4 + r] = s;
    }
  }
  return out;
}

function mat4Invert(m, out) {
  const a00 = m[0], a01 = m[1], a02 = m[2], a03 = m[3];
  const a10 = m[4], a11 = m[5], a12 = m[6], a13 = m[7];
  const a20 = m[8], a21 = m[9], a22 = m[10], a23 = m[11];
  const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];

  const b00 = a00 * a11 - a01 * a10;
  const b01 = a00 * a12 - a02 * a10;
  const b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11;
  const b04 = a01 * a13 - a03 * a11;
  const b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30;
  const b07 = a20 * a32 - a22 * a30;
  const b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31;
  const b10 = a21 * a33 - a23 * a31;
  const b11 = a22 * a33 - a23 * a32;

  let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (!det) return out.fill(0);
  det = 1.0 / det;

  out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * det;
  out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * det;
  out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * det;
  out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * det;
  out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * det;
  out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * det;
  out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * det;
  out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * det;
  out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * det;
  out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * det;
  out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
  out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
  out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
  out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
  out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
  out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
  return out;
}

// ---------- Decode per-layer symmetric INT8 weights (5,123 B = 5.00 KiB) -> Float32Array ----------
function decodeInt8Weights(buffer, meta) {
  const keys = meta.keys;
  const headerBytes = keys.length * 4;
  const scales = new Float32Array(buffer, 0, keys.length);
  const qBytes = new Int8Array(buffer, headerBytes);
  const rawF32 = new Float32Array(meta.n_params);
  let src = 0;
  for (let i = 0; i < keys.length; i++) {
    const info = meta.offsets[keys[i]];
    const s = scales[i];
    const dst = info.offset;
    for (let j = 0; j < info.size; j++) {
      rawF32[dst + j] = qBytes[src + j] * s;
    }
    src += info.size;
  }
  return rawF32;
}

function packNeuralUniforms(rawF32, meta) {
  const offs = meta.offsets;
  const H = meta.config.hidden; // 40
  const K = meta.config.loops;  // 2
  const hv = H / 4;             // 10 vec4
  const filmDim = 2 * H * K;    // 160 floats = 40 vec4

  const buf = new Float32Array((H * 6 + hv + H * hv + hv + H * hv + hv + 3 * hv + 1) * 4);

  for (let r = 0; r < H; r++) {
    const start = offs.win.offset + r * 21;
    buf.set(rawF32.subarray(start, start + 21), r * 24);
  }
  let offset = H * 24;
  for (const name of ["bin", "wl1", "bl1", "wl2", "bl2", "wo", "bo"]) {
    const part = offs[name];
    buf.set(rawF32.subarray(part.offset, part.offset + part.size), offset);
    offset += part.size;
  }

  const wt = rawF32.slice(offs.wt.offset, offs.wt.offset + filmDim * 4);
  const bt = rawF32.slice(offs.bt.offset, offs.bt.offset + filmDim);
  return { spatialUniforms: buf, wt, bt, filmDim };
}

function computeFilmUniform(wt, bt, out, phase01) {
  const th = phase01 * Math.PI * 2;
  const x0 = Math.sin(th), x1 = Math.cos(th), x2 = Math.sin(2 * th), x3 = Math.cos(2 * th);
  for (let i = 0; i < out.length; i++) {
    const row = i * 4;
    out[i] = wt[row] * x0 + wt[row + 1] * x1 + wt[row + 2] * x2 + wt[row + 3] * x3 + bt[i];
  }
}

// Reversed, infinite projection: depth = NEAR / distance.
const projection = new Float32Array(16);
projection[11] = -1;
projection[14] = NEAR;
const view = new Float32Array(16);

// Camera pose as the original applies it: rotation order YXZ with (pitch, -yaw, -roll)
function viewProjection({eye, yaw, pitch, roll}, tanHalf, aspect, out) {
  const a = Math.cos(pitch), b = Math.sin(pitch), c = Math.cos(-yaw), d = Math.sin(-yaw), e = Math.cos(-roll), f = Math.sin(-roll);
  const right = [c * e + d * f * b, a * f, c * f * b - d * e];
  const up = [d * e * b - c * f, a * e, d * f + c * e * b];
  const back = [a * d, -b, a * c];
  view.set([
    right[0], up[0], back[0], 0,
    right[1], up[1], back[1], 0,
    right[2], up[2], back[2], 0,
    -vec3.dot(right, eye), -vec3.dot(up, eye), -vec3.dot(back, eye), 1,
  ]);
  projection[0] = 1 / tanHalf / aspect;
  projection[5] = 1 / tanHalf;
  mat4Mul(projection, view, out);
  return vec3.scale(back, -1);
}

function projectPoint(m, p) {
  const w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
  return [(m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12]) / w, (m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13]) / w];
}

function showFallback(msg) {
  document.getElementById("loading-status").hidden = true;
  document.getElementById("webgpu-fallback").hidden = false;
  document.getElementById("controls").hidden = true;
  document.querySelector(".scene-title").hidden = true;
  if (msg) document.getElementById("fallback-reason").textContent = msg;
}

async function init() {
  if (!navigator.gpu) {
    showFallback("This browser does not expose navigator.gpu. Use a WebGPU-capable browser and device.");
    return;
  }

  const adapter = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) {
    showFallback("No compatible WebGPU adapter was found on this device.");
    return;
  }

  const device = await adapter.requestDevice({
    requiredLimits: {
      maxStorageBufferBindingSize: Math.min(adapter.limits.maxStorageBufferBindingSize, 256 * 1024 * 1024),
    },
  });
  let failed = false;
  function stop(message) {
    if (failed) return;
    failed = true;
    showFallback(message);
  }
  device.lost.then(() => stop("GPU connection lost. Reload to resume."));
  device.onuncapturederror = (ev) => {
    console.error(ev.error);
    stop(ev.error.message);
  };

  const canvas = document.getElementById("gpu-canvas");
  const context = canvas.getContext("webgpu");
  if (!context) {
    showFallback("Unable to acquire a WebGPU canvas context.");
    return;
  }

  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: "opaque" });

  const params = new URLSearchParams(location.search);
  const particleCount = Math.max(
    65_536,
    Math.min(4_194_304, parseInt(params.get("particles") || String(DEFAULT_PARTICLE_COUNT), 10) || DEFAULT_PARTICLE_COUNT)
  );

  const SHADERS = ["common", "atmos", "lit", "grains", "field", "scene", "dust", "particles", "curl", "bake", "post", "spray"];
  const [meta, rawInt8Buf, lightWeights, ...sources] = await Promise.all([
    fetch("./assets/flow_meta.json").then((r) => r.json()),
    fetch("./assets/flow_weights_int8.bin").then((r) => r.arrayBuffer()),
    fetch("./assets/field.bin").then((r) => r.arrayBuffer()),
    ...SHADERS.map((name) => fetch(`./shaders/${name}.wgsl`).then((r) => r.text())),
  ]);
  if (lightWeights.byteLength !== 368) throw new Error("Unexpected dust lighting model size");
  const wgsl = Object.fromEntries(SHADERS.map((name, i) => [name, sources[i]]));

  // A module is several files joined; errors are reported against the file they are in
  async function shaderModule(...parts) {
    const module = device.createShaderModule({ code: parts.map((p) => wgsl[p]).join("\n") });
    const info = await module.getCompilationInfo();
    for (const m of info.messages) {
      if (m.type !== "error") continue;
      let line = m.lineNum, file = parts[0];
      for (const p of parts) {
        const n = wgsl[p].split("\n").length;
        file = p;
        if (line <= n) break;
        line -= n;
      }
      throw Error(`shaders/${file}.wgsl:${line}: ${m.message}`);
    }
    return module;
  }
  const [sceneMod, dustMod, simMod, curlMod, bakeMod, postMod, sprayMod] = await Promise.all([
    shaderModule("common", "atmos", "lit", "scene"),
    shaderModule("common", "atmos", "lit", "grains", "field", "dust"),
    shaderModule("common", "grains", "particles"),
    shaderModule("common", "curl"),
    shaderModule("common", "bake"),
    shaderModule("common", "post"),
    shaderModule("common", "atmos", "lit", "spray"),
  ]);

  const rawF32 = decodeInt8Weights(rawInt8Buf, meta);
  const { spatialUniforms, wt, bt, filmDim } = packNeuralUniforms(rawF32, meta);

  const path = buildReferencePath();
  const terrain = bakeTerrain(path);
  const camera = planCamera(path, path.sOf, terrain.ground);
  const spray = buildSpray(path, terrain.inland, particleCount);
  const sandCount = particleCount - spray.drops - spray.mist;
  const dust = buildDustTable(path, terrain.inland, sandCount);
  const coast = coastLines();

  const { STORAGE, UNIFORM, COPY_DST, VERTEX, INDEX } = GPUBufferUsage;
  const bufferFrom = (data, usage) => {
    const buffer = device.createBuffer({ size: data.byteLength, usage: usage | COPY_DST });
    device.queue.writeBuffer(buffer, 0, data);
    return buffer;
  };
  const coastData = new Float32Array(coast.shore.length + coast.cliff.length);
  coastData.set(coast.shore, 0);
  coastData.set(coast.cliff, coast.shore.length);

  const pathBuf = bufferFrom(spray.data, STORAGE);
  const gustBuf = bufferFrom(dust.events, STORAGE);
  const gustOfBuf = bufferFrom(dust.ids, STORAGE);
  const coastBuf = bufferFrom(coastData, STORAGE);
  const weightsBuf = bufferFrom(spatialUniforms, UNIFORM);
  const particleBuf = device.createBuffer({ size: sandCount * 16, usage: STORAGE });
  const sceneData = new Float32Array(156);
  const sceneBuffer = () => device.createBuffer({ size: sceneData.byteLength, usage: UNIFORM | COPY_DST });
  const sceneBuf = sceneBuffer(), mirrorBuf = sceneBuffer();
  const swash = buildSwash();
  const swashBuf = bufferFrom(swash(0), STORAGE);
  // Separate aligned slots keep the dust substeps independent within one submission.
  const simData = new Float32Array(40 + filmDim);
  const film = simData.subarray(40);
  const alignment = device.limits.minUniformBufferOffsetAlignment;
  const stride = Math.ceil(simData.byteLength / alignment) * alignment;
  const simBuf = device.createBuffer({ size: stride * Math.ceil(DUST_LIFE / SIM_STEP), usage: UNIFORM | COPY_DST });

  const ATTACH = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
  const UPLOAD = GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST;
  const makeTexture = (w, h, format, usage = ATTACH, mipLevelCount = 1) => {
    const texture = device.createTexture({ size: [w, h], format, usage, mipLevelCount });
    return { texture, view: texture.createView(), format, width: w, height: h };
  };
  const blank = makeTexture(1, 1, "rgba16float");
  const blankDepth = makeTexture(1, 1, "depth32float");

  const pmTex = makeTexture(PM_N, PM_N, "rgba32float", UPLOAD);
  device.queue.writeTexture({ texture: pmTex.texture }, terrain.pm, { bytesPerRow: PM_N * 16 }, [PM_N, PM_N]);
  const shoreTex = makeTexture(SHORE_N, SHORE_N, "r32float", UPLOAD);
  device.queue.writeTexture({ texture: shoreTex.texture }, terrain.shore, { bytesPerRow: SHORE_N * 4 }, [SHORE_N, SHORE_N]);

  // ---------- one-off bakes: ground, ripple detail, distant coast, eddy field ----------
  const FRAG = GPUShaderStage.FRAGMENT;
  const bakeLayout = device.createBindGroupLayout({
    entries: [
      ...[0, 1, 2, 3].map((binding) => ({ binding, visibility: FRAG, texture: { sampleType: "unfilterable-float" } })),
      { binding: 4, visibility: FRAG, buffer: { type: "read-only-storage" } },
      { binding: 5, visibility: FRAG, buffer: { type: "uniform" } },
    ],
  });
  const bakePipeLayout = device.createPipelineLayout({ bindGroupLayouts: [bakeLayout] });
  const bakePipes = {};
  function bake(entryPoint, target, { from = blank, also = blank, mip = 0 } = {}) {
    const key = `${entryPoint}:${target.format}`;
    bakePipes[key] ??= device.createRenderPipeline({
      layout: bakePipeLayout,
      vertex: { module: bakeMod, entryPoint: "vs_bake" },
      fragment: { module: bakeMod, entryPoint, targets: [{ format: target.format }] },
    });
    const sizeBuf = bufferFrom(new Float32Array([target.width >> mip, coast.shore.length / 2, coast.cliff.length / 2, 0]), UNIFORM);
    const source = mip > 0 ? from.texture.createView({ baseMipLevel: mip - 1, mipLevelCount: 1 }) : from.view;
    const group = device.createBindGroup({
      layout: bakeLayout,
      entries: [
        { binding: 0, resource: pmTex.view },
        { binding: 1, resource: shoreTex.view },
        { binding: 2, resource: source },
        { binding: 3, resource: also.view },
        { binding: 4, resource: { buffer: coastBuf } },
        { binding: 5, resource: { buffer: sizeBuf } },
      ],
    });
    const enc = device.createCommandEncoder();
    const pass = enc.beginRenderPass({
      colorAttachments: [{ view: target.texture.createView({ baseMipLevel: mip, mipLevelCount: 1 }), loadOp: "clear", storeOp: "store" }],
    });
    pass.setPipeline(bakePipes[key]);
    pass.setBindGroup(0, group);
    pass.draw(3);
    pass.end();
    device.queue.submit([enc.finish()]);
    sizeBuf.destroy();
  }

  const HERO_MIPS = 12;
  const groundTex = makeTexture(1024, 1024, "r32float");
  const macroTex = makeTexture(1024, 1024, "rgba32float");
  const heroHTex = makeTexture(2048, 2048, "r32float");
  const heroTex = makeTexture(2048, 2048, "rgba16float", ATTACH, HERO_MIPS);
  const linesTex = makeTexture(1024, 1024, "rgba32float");
  const formTex = makeTexture(2048, 2048, "rgba32float");
  const farTex = makeTexture(2048, 2048, "rgba16float");
  bake("fs_ground", groundTex);
  bake("fs_macro", macroTex, { from: groundTex });
  bake("fs_heroH", heroHTex, { from: macroTex });
  bake("fs_hero", heroTex, { from: heroHTex });
  for (let mip = 1; mip < HERO_MIPS; mip++) bake("fs_down", heroTex, { from: heroTex, mip });
  bake("fs_lines", linesTex);
  bake("fs_farForm", formTex, { from: linesTex });
  bake("fs_far", farTex, { from: formTex, also: linesTex });

  const curlTex = device.createTexture({
    size: [64, 64, 64],
    dimension: "3d",
    format: "rgba16float",
    usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.TEXTURE_BINDING,
  });
  {
    const pipe = device.createComputePipeline({ layout: "auto", compute: { module: curlMod, entryPoint: "cs_curl" } });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipe);
    pass.setBindGroup(0, device.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: [{ binding: 0, resource: curlTex.createView() }] }));
    pass.dispatchWorkgroups(16, 16, 16);
    pass.end();
    device.queue.submit([enc.finish()]);
  }
  await device.queue.onSubmittedWorkDone();
  coastBuf.destroy();
  for (const t of [groundTex, linesTex, formTex]) t.texture.destroy();

  // ---------- dust simulation ----------
  const COMPUTE = GPUShaderStage.COMPUTE;
  const simLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: COMPUTE, buffer: { type: "uniform", hasDynamicOffset: true } },
      { binding: 1, visibility: COMPUTE, buffer: { type: "storage" } },
      { binding: 2, visibility: COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 3, visibility: COMPUTE, buffer: { type: "read-only-storage" } },
      { binding: 4, visibility: COMPUTE, texture: { sampleType: "unfilterable-float" } },
      { binding: 5, visibility: COMPUTE, buffer: { type: "uniform" } },
      { binding: 7, visibility: COMPUTE, texture: { sampleType: "float", viewDimension: "3d" } },
      { binding: 8, visibility: COMPUTE, sampler: { type: "filtering" } },
      { binding: 9, visibility: COMPUTE, texture: { sampleType: "unfilterable-float" } },
      { binding: 10, visibility: COMPUTE, buffer: { type: "read-only-storage" } },
    ],
  });
  const stepPipe = device.createComputePipeline({
    layout: device.createPipelineLayout({ bindGroupLayouts: [simLayout] }),
    compute: { module: simMod, entryPoint: "cs_step" },
  });
  const windSampler = device.createSampler({ magFilter: "linear", minFilter: "linear", addressModeU: "repeat", addressModeV: "repeat", addressModeW: "repeat" });
  const simGroup = device.createBindGroup({
    layout: simLayout,
    entries: [
      { binding: 0, resource: { buffer: simBuf, size: simData.byteLength } },
      { binding: 1, resource: { buffer: particleBuf } },
      { binding: 2, resource: { buffer: gustBuf } },
      { binding: 3, resource: { buffer: gustOfBuf } },
      { binding: 4, resource: macroTex.view },
      { binding: 5, resource: { buffer: weightsBuf } },
      { binding: 7, resource: curlTex.createView() },
      { binding: 8, resource: windSampler },
      { binding: 9, resource: pmTex.view },
      { binding: 10, resource: { buffer: pathBuf } },
    ],
  });

  // ---------- resources every lit pass shares ----------
  const volumes = VOLUMES.map((v) => {
    const w = v.n[0] * v.tiles, h = v.n[1] * Math.ceil(v.n[2] / v.tiles);
    // Four consecutive prefix sums share one texel, preserving the R16 atlas footprint.
    const sum = makeTexture(w / 4, h, "rgba16float", GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING);
    return { ...v, raw: makeTexture(w, h, "r16float"), sum };
  });

  const VF = GPUShaderStage.VERTEX | FRAG;
  const sampled = (binding, sampleType = "float") => ({ binding, visibility: VF, texture: { sampleType } });
  const stored = (binding) => ({ binding, visibility: VF, buffer: { type: "read-only-storage" } });
  const litLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: VF, buffer: { type: "uniform" } },
      stored(1),
      sampled(2, "unfilterable-float"),
      sampled(3, "unfilterable-float"),
      sampled(4, "unfilterable-float"),
      sampled(5),
      sampled(6, "unfilterable-float"),
      sampled(7),
      { binding: 8, visibility: VF, sampler: { type: "filtering" } },
      stored(9),
      stored(10),
      sampled(11),
      sampled(12),
      sampled(13),
      stored(14),
    ],
  });
  const litBindings = (cameraBuffer) => device.createBindGroup({
    layout: litLayout,
    entries: [
      { binding: 0, resource: { buffer: cameraBuffer } },
      { binding: 1, resource: { buffer: pathBuf } },
      { binding: 2, resource: pmTex.view },
      { binding: 3, resource: shoreTex.view },
      { binding: 4, resource: macroTex.view },
      { binding: 5, resource: heroTex.view },
      { binding: 6, resource: heroHTex.view },
      { binding: 7, resource: farTex.view },
      { binding: 8, resource: device.createSampler({ magFilter: "linear", minFilter: "linear", mipmapFilter: "linear", maxAnisotropy: 8 }) },
      { binding: 9, resource: { buffer: particleBuf } },
      { binding: 10, resource: { buffer: gustBuf } },
      { binding: 11, resource: volumes[0].sum.view },
      { binding: 12, resource: volumes[1].sum.view },
      { binding: 13, resource: volumes[2].sum.view },
      { binding: 14, resource: { buffer: gustOfBuf } },
    ],
  });
  const litGroup = litBindings(sceneBuf), mirrorGroup = litBindings(mirrorBuf);
  const waterLayout = device.createBindGroupLayout({ entries: [sampled(0), sampled(1), stored(2), sampled(3)] });
  const waterPipeLayout = device.createPipelineLayout({ bindGroupLayouts: [litLayout, waterLayout] });
  const litPipeLayout = device.createPipelineLayout({ bindGroupLayouts: [litLayout] });
  const depthLayout = device.createBindGroupLayout({ entries: [{ binding: 0, visibility: VF, texture: { sampleType: "depth" } }] });
  const lightLayout = device.createBindGroupLayout({
    entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: "uniform" } }],
  });
  const lightGroup = device.createBindGroup({
    layout: lightLayout,
    entries: [{ binding: 0, resource: { buffer: bufferFrom(lightWeights, UNIFORM) } }],
  });
  const dustPipeLayout = device.createPipelineLayout({ bindGroupLayouts: [litLayout, depthLayout, lightLayout] });

  // ---------- geometry ----------
  const mesh = (geo) => ({
    ...geo,
    vb: bufferFrom(geo.vertices, VERTEX),
    ib: geo.indices ? bufferFrom(geo.indices, INDEX) : null,
  });
  const groundGeo = mesh(buildGrid(640, 448));
  const coastGeo = mesh(buildGrid(180, 192));
  const silhouetteGeo = mesh(buildGrid(48, 48, -1));
  const stackGeo = mesh(buildGrid(96, 96, -1));
  const arrowGeo = mesh(buildArrowHeadMesh());
  const trailGeo = mesh(buildTrailGeometry(120, 24));
  const threadsGeo = mesh(buildThreadsGeometry(300));
  const threadsA = bufferFrom(threadsGeo.instA, VERTEX);
  const threadsB = bufferFrom(threadsGeo.instB, VERTEX);
  // A grain is a quad of four corners out of the shaders' six, so its vertex stage runs four times, not six
  const quadIB = bufferFrom(new Uint32Array([0, 1, 2, 2, 1, 5]), INDEX);

  // ---------- scene pipelines ----------
  const BACKDROP = { depthWriteEnabled: true, depthCompare: "always" };
  const SOLID = { depthWriteEnabled: true, depthCompare: "greater" };
  const GLOW = { depthWriteEnabled: false, depthCompare: "greater-equal" };
  const premultiplied = {
    color: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
    alpha: { srcFactor: "one", dstFactor: "one-minus-src-alpha", operation: "add" },
  };
  const additive = {
    color: { srcFactor: "one", dstFactor: "one", operation: "add" },
    alpha: { srcFactor: "one", dstFactor: "one", operation: "add" },
  };
  const attribute = (shaderLocation, format, stepMode = "vertex") => ({
    arrayStride: { float32x2: 8, float32x4: 16 }[format],
    stepMode,
    attributes: [{ shaderLocation, offset: 0, format }],
  });
  const scenePipe = (vertex, fragment, buffers, depth, blend, layout = litPipeLayout) =>
    device.createRenderPipeline({
      layout,
      vertex: { module: sceneMod, entryPoint: vertex, buffers },
      fragment: { module: sceneMod, entryPoint: fragment, targets: [{ format: "rgba16float", blend }] },
      primitive: { topology: "triangle-list", cullMode: "none" },
      depthStencil: { format: "depth32float", ...depth },
    });
  const skyPipe = scenePipe("vs_sky", "fs_sky", [], BACKDROP, undefined, waterPipeLayout);
  const terrainPipe = scenePipe("vs_terrain", "fs_terrain", [attribute(0, "float32x2")], SOLID, undefined, waterPipeLayout);
  const coastPipe = scenePipe("vs_terrain", "fs_coast", [attribute(0, "float32x2")], SOLID);
  const stackPipe = scenePipe("vs_stack", "fs_stack", [attribute(0, "float32x2")], SOLID);
  const arrowPipe = scenePipe(
    "vs_arrow",
    "fs_arrow",
    [{ arrayStride: 24, attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }, { shaderLocation: 1, offset: 12, format: "float32x3" }] }],
    SOLID
  );
  const trailPipe = scenePipe("vs_trail", "fs_trail", [attribute(0, "float32x4")], GLOW, premultiplied);
  const threadsPipe = scenePipe(
    "vs_threads",
    "fs_threads",
    [attribute(0, "float32x2"), attribute(1, "float32x4", "instance"), attribute(2, "float32x4", "instance")],
    GLOW,
    premultiplied
  );

  // Resolve the sheet against the focused scene, then add drops with their
  // own shutter footprints. The mirror draws the same geometry before water.
  const sheetIB = bufferFrom(spray.indices, INDEX);
  const dropBuf = device.createBuffer({ size: spray.drops * 32, usage: STORAGE });
  const sprayStep = device.createComputePipeline({
    layout: "auto", compute: { module: sprayMod, entryPoint: "cs_spray" },
  });
  const windBindings = [
    { binding: 1, resource: curlTex.createView() },
    { binding: 2, resource: windSampler },
  ];
  const sprayInputs = device.createBindGroup({
    layout: sprayStep.getBindGroupLayout(0),
    entries: [
      { binding: 0, resource: { buffer: sceneBuf } },
      { binding: 1, resource: { buffer: pathBuf } },
      { binding: 15, resource: { buffer: dropBuf } },
    ],
  });
  const sprayWind = device.createBindGroup({ layout: sprayStep.getBindGroupLayout(1), entries: windBindings });
  const sprayLayout = device.createBindGroupLayout({ entries: [
    sampled(0),
    { binding: 1, visibility: VF, texture: { viewDimension: "3d" } },
    { binding: 2, visibility: VF, sampler: { type: "filtering" } },
    stored(3),
  ] });
  const sprayPipeLayout = device.createPipelineLayout({ bindGroupLayouts: [litLayout, sprayLayout] });
  const sprayPipe = (name, constants = {}) => device.createRenderPipeline({
    layout: sprayPipeLayout,
    vertex: { module: sprayMod, entryPoint: "vs_" + name, constants },
    fragment: { module: sprayMod, entryPoint: "fs_" + name, targets: [{ format: "rgba16float", blend: premultiplied }] },
    depthStencil: { format: "depth32float", ...GLOW },
  });
  const sheetPipe = sprayPipe("sheet", { COLS: SHEET_COLS });
  const dropPipe = sprayPipe("drop");
  const spumePipe = sprayPipe("spume");

  // ---------- dust pipelines ----------
  const dustPipe = (vertex, fragment) =>
    device.createRenderPipeline({
      layout: dustPipeLayout,
      vertex: { module: dustMod, entryPoint: vertex },
      fragment: {
        module: dustMod,
        entryPoint: fragment,
        targets: [{ format: "rgba16float", blend: additive }, { format: "r16float", blend: additive }],
      },
      primitive: { topology: "triangle-list" },
    });
  const plumePipe = device.createRenderPipeline({
    layout: dustPipeLayout,
    vertex: { module: dustMod, entryPoint: "vs_plume" },
    fragment: { module: dustMod, entryPoint: "fs_plume", targets: [{ format: "rgba16float", blend: premultiplied }] },
    depthStencil: { format: "depth32float", ...GLOW },
  });
  const grainPipe = dustPipe("vs_dust", "fs_dust");
  const mistPipe = dustPipe("vs_mist", "fs_mist");
  for (const v of volumes) {
    v.splat = device.createRenderPipeline({
      layout: litPipeLayout,
      vertex: { module: dustMod, entryPoint: v.entry },
      fragment: { module: dustMod, entryPoint: "fs_vol", targets: [{ format: "r16float", blend: additive }] },
      primitive: { topology: "triangle-list" },
    });
  }

  // ---------- post ----------
  const linearSamp = device.createSampler({ magFilter: "linear", minFilter: "linear" });
  const postLayout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: FRAG, sampler: { type: "filtering" } },
      ...[1, 2, 3, 4, 5].map((binding) => ({ binding, visibility: FRAG, texture: { sampleType: "float" } })),
      { binding: 6, visibility: FRAG, texture: { sampleType: "depth" } },
      { binding: 7, visibility: FRAG, buffer: { type: "uniform" } },
      { binding: 8, visibility: FRAG, buffer: { type: "uniform" } },
    ],
  });
  const postPipeLayout = device.createPipelineLayout({ bindGroupLayouts: [postLayout] });
  const postPipe = (entryPoint, targetFormat, blend) =>
    device.createRenderPipeline({
      layout: postPipeLayout,
      vertex: { module: postMod, entryPoint: "vs_full" },
      fragment: { module: postMod, entryPoint, targets: [{ format: targetFormat, blend }] },
      primitive: { topology: "triangle-list" },
    });
  const sumPipe = device.createComputePipeline({
    layout: "auto",
    compute: { module: postMod, entryPoint: "accumulate" },
  });
  const motionPipe = postPipe("fs_motion", "rgba16float");
  const dofPipe = postPipe("fs_dof", "rgba16float");
  const dustOverPipe = postPipe("fs_dust", "rgba16float");
  const downPipe = postPipe("fs_down", "rgba16float");
  const upPipe = postPipe("fs_up", "rgba16float", additive);
  const finalPipe = postPipe("fs_final", format);

  const postParams = (values = []) => {
    const buffer = device.createBuffer({ size: 32, usage: UNIFORM | COPY_DST });
    const data = new Float32Array(8);
    const set = (v) => {
      data.fill(0);
      data.set(v);
      device.queue.writeBuffer(buffer, 0, data);
    };
    set(values);
    return { buffer, set };
  };
  const postGroup = (textures, depth, parameters) =>
    device.createBindGroup({
      layout: postLayout,
      entries: [
        { binding: 0, resource: linearSamp },
        ...[0, 1, 2, 3, 4].map((i) => ({ binding: i + 1, resource: (textures[i] ?? blank).view })),
        { binding: 6, resource: (depth ?? blankDepth).view },
        { binding: 7, resource: { buffer: parameters.buffer } },
        { binding: 8, resource: { buffer: sceneBuf } },
      ],
    });
  for (const v of volumes) {
    const params = postParams([...v.n, v.tiles, v.raw.width, v.raw.height]);
    v.sumGroup = device.createBindGroup({
      layout: sumPipe.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: linearSamp },
        { binding: 1, resource: v.raw.view },
        { binding: 7, resource: { buffer: params.buffer } },
        { binding: 9, resource: v.sum.view },
      ],
    });
  }
  const motionParams = postParams();
  const dofParams = postParams();
  const dustOverParams = postParams();
  const finalParams = postParams();

  let width = 0, height = 0;
  let targets = null, dirty = true;

  function allocateTargets() {
    if (!canvas.clientWidth || !canvas.clientHeight) return false;
    const dpr = Math.min(devicePixelRatio, 2, device.limits.maxTextureDimension2D / Math.max(canvas.clientWidth, canvas.clientHeight));
    const w = Math.max(1, Math.floor(canvas.clientWidth * dpr));
    const h = Math.max(1, Math.floor(canvas.clientHeight * dpr));
    if (w === width && h === height) return true;
    dirty = true;
    width = w;
    height = h;
    canvas.width = w;
    canvas.height = h;

    if (targets) {
      for (const t of targets.textures) t.texture.destroy();
      for (const p of targets.params) p.buffer.destroy();
    }
    const textures = [], bloomParams = [];
    const make = (tw, th, fmt) => {
      const t = makeTexture(Math.max(1, tw), Math.max(1, th), fmt);
      textures.push(t);
      return t;
    };
    const paramsFor = (values) => {
      const p = postParams(values);
      bloomParams.push(p);
      return p;
    };
    const hdrA = make(w, h, "rgba16float"), hdrB = make(w, h, "rgba16float");
    const depth = make(w, h, "depth32float");
    const coast = make(w >> 1, h >> 1, "rgba16float");
    const reflection = make(w >> 1, h >> 1, "rgba16float");
    const sprayMirror = make(w >> 1, h >> 1, "rgba16float");
    const mirrorDepth = make(w >> 1, h >> 1, "depth32float");
    const grainLight = make(w, h, "rgba16float"), grainDepth = make(w, h, "r16float");
    const mistLight = make(w >> 2, h >> 2, "rgba16float"), mistDepth = make(w >> 2, h >> 2, "r16float");
    const bloom = Array.from({ length: BLOOM_LEVELS }, (_, i) => make(w >> (i + 1), h >> (i + 1), "rgba16float"));

    targets = {
      textures,
      params: bloomParams,
      hdrA, hdrB, depth, grainLight, grainDepth, mistLight, mistDepth, bloom,
      coast, reflection, sprayMirror, mirrorDepth,
      sprayGroup: device.createBindGroup({ layout: sprayLayout, entries: [
        { binding: 0, resource: hdrA.view }, ...windBindings, { binding: 3, resource: { buffer: dropBuf } },
      ] }),
      waterGroup: device.createBindGroup({
        layout: waterLayout,
        entries: [
          { binding: 0, resource: coast.view }, { binding: 1, resource: reflection.view },
          { binding: 2, resource: { buffer: swashBuf } }, { binding: 3, resource: sprayMirror.view },
        ],
      }),
      depthGroup: device.createBindGroup({ layout: depthLayout, entries: [{ binding: 0, resource: depth.view }] }),
      motion: postGroup([hdrA], depth, motionParams),
      dof: postGroup([hdrB], depth, dofParams),
      dustOver: postGroup([hdrA, grainLight, grainDepth, mistLight, mistDepth], null, dustOverParams),
      down: bloom.map((level, i) => {
        const from = i === 0 ? hdrB : bloom[i - 1];
        return postGroup([from], null, paramsFor([1 / from.width, 1 / from.height, i === 0 ? 1 : 0, 0]));
      }),
      up: bloom.slice(0, -1).map((level, i) => {
        const from = bloom[i + 1];
        return postGroup([from], null, paramsFor([1 / from.width, 1 / from.height, 0, 0.62]));
      }),
      final: postGroup([hdrB, bloom[0]], null, finalParams),
    };
    return true;
  }

  // ---------- scene state ----------
  const state = {
    playing: !matchMedia('(prefers-reduced-motion: reduce)').matches,
    take: 1,
    flowMode: 0,
    neuralLight: true,
    timeScale: 1.0,
    time: 4.5,
    freeCam: false,
    orbitYaw: 0,
    orbitPitch: 0,
    orbitDist: 0,
    flyOffset: [0, 0, 0],
    manualDrive: false,
  };
  let lastView = { eye: [2, 5, 10], target: [0, 1, 0] };

  const arrowPoint = (s, back, up) => {
    const f = frameAtPath(path, s - back * ARROW_H);
    return vec3.add(f.P, vec3.scale(f.U, up * ARROW_H));
  };

  // Extra takes as offsets from the arrow: along the path, sideways, height, aim along the path, lens in degrees
  const TAKES = { 2: [-3.5, -10.5, 2.3, -2.5, 40], 3: [6.2, -2.8, 1.45, -2.0, 46], 4: [-12.0, -9.0, 8.2, -2.0, 46] };

  function lookFrom(eye, target, fovDeg) {
    eye[1] = Math.max(eye[1], terrain.ground(eye[0], eye[2]) + 0.45);
    const d = vec3.sub(target, eye);
    return { eye, target, yaw: Math.atan2(d[0], -d[2]), pitch: Math.atan2(d[1], Math.hypot(d[0], d[2])), roll: 0, fov: fovDeg * RAD };
  }

  function poseAt(t) {
    const s = path.sOf(t);
    if (state.freeCam) {
      const target = vec3.add(frameAtPath(path, s).P, state.flyOffset);
      const cp = Math.cos(state.orbitPitch);
      return lookFrom(
        [
          target[0] + Math.sin(state.orbitYaw) * cp * state.orbitDist,
          target[1] + Math.sin(state.orbitPitch) * state.orbitDist,
          target[2] + Math.cos(state.orbitYaw) * cp * state.orbitDist,
        ],
        target,
        40
      );
    }
    if (state.take === 1) {
      const c = camera(t);
      return { eye: c.eye, target: arrowPoint(s, 0.8, 0), yaw: c.yaw * RAD, pitch: c.pitch * RAD, roll: c.roll * RAD, fov: c.fov * RAD };
    }
    const { P, T, B } = frameAtPath(path, s);
    const [along, side, lift, aim, fov] = TAKES[state.take];
    const eye = vec3.add(vec3.add(vec3.add(P, vec3.scale(T, along)), vec3.scale(B, side)), [0, lift + Math.sin(t * 0.5) * 0.08, 0]);
    return lookFrom(eye, vec3.add(P, vec3.scale(T, aim)), fov);
  }

  const currentVP = new Float32Array(16);
  const inverseVP = sceneData.subarray(16, 32);
  const previousVP = sceneData.subarray(32, 48);
  const mirror = sceneData.subarray(136, 152);
  function viewAt(t, out) {
    const pose = poseAt(t);
    // Preserve enough horizontal field of view for the banked turn on phones.
    const tanHalf = Math.tan(pose.fov / 2) * Math.max(1, 1.25 * height / width);
    const forward = viewProjection(pose, tanHalf, width / height, out);
    return { pose, tanHalf, forward };
  }

  const phaseAt = (t) => (((t * 0.28) % 1) + 1) % 1;

  function writeScene(t, dustStep) {
    const s = path.sOf(t);
    const now = viewAt(t, currentVP);
    viewAt(t - SHUTTER, previousVP);
    lastView = { eye: now.pose.eye, target: now.pose.target };
    const frame = frameAtPath(path, s - 0.9 * ARROW_H);
    const tip = arrowPoint(s, 0.85, -0.72), body = arrowPoint(s, 0.8, 0.05);
    const aspect = width / height;
    const down = -now.forward[1];
    // the ground fan opens to a full circle when the camera looks down at its own feet
    const fan = Math.min(
      Math.max(0.85 + 2.3 * clamp((down - 0.62) / 0.2, 0, 1), Math.atan(Math.hypot(now.tanHalf, now.tanHalf * aspect)) * 1.55 + Math.abs(down) * 0.7),
      Math.PI
    );
    const focus = clamp(vec3.len(vec3.sub(arrowPoint(s, 0.8, 0), now.pose.eye)), 2.2, 60);
    const d = sceneData;
    d.set(currentVP, 0);
    mat4Invert(currentVP, inverseVP);
    d.set([...now.pose.eye, t], 48);
    d.set([...frame.P, phaseAt(t)], 52);
    d.set([...frame.T, dustStep], 56);
    d.set([...frame.B, Number(state.neuralLight)], 60);
    d.set([...frame.U, particleCount], 64);
    d.set([width, height, s, path.step], 68);
    d.set([1 + path.flare(t), TAIL, Math.atan2(now.forward[0], -now.forward[2]), fan], 72);
    d.set([...tip, path.worldTime(t)], 76);
    d.set([...body, path.dustTime(t)], 80);
    d.set([focus, now.tanHalf, path.launchS, (path.sOf(t + 0.02) - path.sOf(t - 0.02)) / 0.04], 84);
    LAMPS.forEach(([b0, u0, b1, u1, strength], i) => {
      d.set([...arrowPoint(s, b0, u0), strength], 88 + i * 4);
      d.set([...arrowPoint(s, b1, u1), 0], 112 + i * 4);
    });
    // Reflect the camera about the local water film. Overscan keeps the
    // reflection in frame when the waves bend it in from beyond the screen.
    const plane = clamp(frame.ground, SEAY, SEAY + 1);
    mat4Mul(currentVP, [1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 1, 0, 0, 2 * plane, 0, 1], mirror);
    for (let i = 0; i < 16; i++) if (i % 4 < 2) mirror[i] *= 0.8;
    d.set([path.worldTime(t) - path.worldTime(t - SHUTTER), 0, FOOT, s >= spray.start ? spray.mist : 0], 152);
    device.queue.writeBuffer(sceneBuf, 0, d);
    device.queue.writeBuffer(swashBuf, 0, swash(path.worldTime(t)));
    d.set(mirror, 0);
    d[153] = 1;
    d[49] = 2 * plane - d[49];
    d[68] = targets.reflection.width;
    d[69] = targets.reflection.height;
    d[85] /= 0.8;
    device.queue.writeBuffer(mirrorBuf, 0, d);

    const a1 = projectPoint(currentVP, body);
    const a0 = projectPoint(previousVP, arrowPoint(path.sOf(t - SHUTTER), 0.8, 0.05));
    return { focus, aspect, arrowMove: [(a1[0] - a0[0]) * 0.5, (a0[1] - a1[1]) * 0.5] };
  }

  // ---------- dust clock ----------
  // Before the take starts the arrow flies in at 60 m/s while the dust clock runs 2.2x fast
  const LEAD_IN = 2.2;
  const LEAD_SPEED = 60;
  function arrowAtDust(dustT) {
    if (dustT <= 0) return { s: path.sOf(0) + (dustT / LEAD_IN) * LEAD_SPEED, t: dustT / LEAD_IN };
    let lo = 0, hi = path.duration;
    for (let i = 0; i < 30; i++) {
      const mid = (lo + hi) / 2;
      if (path.dustTime(mid) < dustT) lo = mid;
      else hi = mid;
    }
    return { s: path.sOf(hi), t: hi };
  }

  // The network's clock: its FiLM phase runs over half a period across the moments the original stored
  const [airStart, airEnd] = meta.time_range;
  const airPhase = (dustT) => 0.5 * clamp((dustT - airStart) / (airEnd - airStart), 0, 1);

  simData.set([...meta.coords.center, meta.coords.side_k], 24);
  simData.set([...meta.coords.half, meta.coords.ahead_k], 28);
  simData.set(meta.box_org, 32);
  simData.set(meta.box_size, 36);
  function stepDust(enc, offset, t0, t1) {
    const { start, end } = dust.active(t1, DUST_LIFE);
    if (start === end) return;
    const at = arrowAtDust(t1);
    const frame = frameAtPath(path, at.s - 0.9 * ARROW_H);
    const speed = (arrowAtDust(t1 + 0.02).s - arrowAtDust(t1 - 0.02).s) / 0.04;
    simData.set([...frame.P, phaseAt(at.t)], 0);
    simData.set([...frame.T, t0], 4);
    simData.set([...frame.B, t1], 8);
    simData.set([...frame.U, state.flowMode], 12);
    simData.set([end, clamp(speed / 26, 0.3, 1), start, 0], 16);
    simData.set([at.s, path.step, 0, 0], 20);
    computeFilmUniform(wt, bt, film, airPhase(t1));
    device.queue.writeBuffer(simBuf, offset, simData);
    const pass = enc.beginComputePass();
    pass.setPipeline(stepPipe);
    pass.setBindGroup(0, simGroup, [offset]);
    pass.dispatchWorkgroups(Math.ceil((end - start) / 256));
    pass.end();
  }

  // Grains keep no history beyond their position, so any moment of the take can be reached by replaying
  // the last few seconds of the dust clock: a grain older than that has settled or faded.
  let dustClock = null;
  function advanceDust(enc, target, replayStep) {
    let from = dustClock, t0 = dustClock, step = SIM_STEP;
    if (from === null || target < from - 1e-6 || target - from > DUST_LIFE) {
      from = Math.max(DUST_T0 - 0.5, target - DUST_LIFE);
      t0 = -1e9;
      step = replayStep;
    }
    const span = target - from;
    dustClock = target;
    if (span <= 1e-7) return 0;
    const n = Math.ceil(span / step);
    for (let i = 1; i <= n; i++) {
      const t1 = from + (span * i) / n;
      stepDust(enc, (i - 1) * stride, t0, t1);
      t0 = t1;
    }
    return span;
  }

  // ---------- frame ----------
  function fullscreen(enc, target, pipeline, group, loadOp = "clear") {
    const pass = enc.beginRenderPass({ colorAttachments: [{ view: target, loadOp, storeOp: "store", clearValue: [0, 0, 0, 0] }] });
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.draw(3);
    pass.end();
  }
  const cleared = (t) => ({ view: t.view, loadOp: "clear", storeOp: "store", clearValue: [0, 0, 0, 0] });

  function drawArrow(scene) {
    scene.setPipeline(arrowPipe);
    scene.setVertexBuffer(0, arrowGeo.vb);
    scene.draw(arrowGeo.vertexCount);
    scene.setPipeline(trailPipe);
    scene.setVertexBuffer(0, trailGeo.vb);
    scene.setIndexBuffer(trailGeo.ib, "uint32");
    scene.drawIndexed(trailGeo.indexCount);
    scene.setPipeline(threadsPipe);
    scene.setVertexBuffer(0, threadsGeo.vb);
    scene.setVertexBuffer(1, threadsA);
    scene.setVertexBuffer(2, threadsB);
    scene.setIndexBuffer(threadsGeo.ib, "uint32");
    scene.drawIndexed(threadsGeo.indexCount, threadsGeo.instanceCount);
  }

  function drawSpray(pass, g, mirror) {
    pass.setBindGroup(0, mirror ? mirrorGroup : litGroup);
    pass.setBindGroup(1, g.sprayGroup);
    pass.setPipeline(sheetPipe);
    pass.setIndexBuffer(sheetIB, "uint16");
    pass.drawIndexed(spray.indices.length, 2);
    pass.setIndexBuffer(quadIB, "uint32");
    pass.setPipeline(spumePipe);
    pass.drawIndexed(6, spray.mist);
    pass.setPipeline(dropPipe);
    pass.drawIndexed(6, mirror ? Math.round(spray.drops * 0.22) : spray.drops);
  }

  function drawSand(pass, range, stride = 1) {
    const start = Math.floor(range.start / stride);
    const end = Math.min(Math.floor(sandCount / stride), Math.ceil(range.end / stride));
    if (end > start) pass.drawIndexed(6, end - start, 0, 0, start);
  }

  function drawReflections(enc, g, spraying, grains) {
    const beginMirror = (target) => {
      const pass = enc.beginRenderPass({
        colorAttachments: [cleared(target)],
        depthStencilAttachment: { view: g.mirrorDepth.view, depthLoadOp: "clear", depthStoreOp: "discard", depthClearValue: 0 },
      });
      pass.setBindGroup(0, mirrorGroup);
      return pass;
    };
    // Separate coast and foreground so that distant cliffs can smear
    // vertically in the swell without losing the fine threads near the lens.
    const coast = beginMirror(g.coast);
    coast.setPipeline(coastPipe);
    coast.setVertexBuffer(0, coastGeo.vb);
    coast.setIndexBuffer(coastGeo.ib, "uint32");
    coast.drawIndexed(coastGeo.indexCount);
    coast.setPipeline(stackPipe);
    coast.setVertexBuffer(0, silhouetteGeo.vb);
    coast.setIndexBuffer(silhouetteGeo.ib, "uint32");
    coast.drawIndexed(silhouetteGeo.indexCount, 7);
    coast.end();

    const glow = beginMirror(g.reflection);
    drawArrow(glow);
    glow.setPipeline(plumePipe);
    glow.setBindGroup(1, g.depthGroup);
    glow.setBindGroup(2, lightGroup);
    glow.setIndexBuffer(quadIB, "uint32");
    drawSand(glow, grains, 8);
    glow.end();

    // The spray is close to the film. Resolve it separately so its short
    // reflection can occlude the ribbon and sky behind it.
    if (spraying) {
      const reflected = beginMirror(g.sprayMirror);
      drawSpray(reflected, g, true);
      reflected.end();
    }
  }

  let frameNo = 0;
  function drawFrame(t, replayStep) {
    const enc = device.createCommandEncoder();
    const lens = writeScene(t, advanceDust(enc, path.dustTime(t), replayStep));
    motionParams.set([lens.arrowMove[0], lens.arrowMove[1], frameNo]);
    dofParams.set([lens.focus, lens.aspect, 0.045, 0.0075, frameNo * 2.4]);
    finalParams.set([lens.aspect, frameNo, 1.10, 0.62, 0.45, 1.0, 0.022, 1.0]);

    const g = targets;

    const airborne = dust.active(path.dustTime(t), DUST_LIFE);
    const visible = dust.active(path.dustTime(t), 4.7);
    for (const v of volumes) {
      const pass = enc.beginRenderPass({ colorAttachments: [cleared(v.raw)] });
      pass.setPipeline(v.splat);
      pass.setBindGroup(0, litGroup);
      pass.setIndexBuffer(quadIB, "uint32");
      drawSand(pass, airborne, VOL_EVERY);
      pass.end();
    }
    const sums = enc.beginComputePass();
    sums.setPipeline(sumPipe);
    for (const v of volumes) {
      sums.setBindGroup(0, v.sumGroup);
      sums.dispatchWorkgroups(Math.ceil(v.n[0] / 8), Math.ceil(v.n[1] / 8));
    }
    sums.end();

    const spraying = path.sOf(t) >= spray.start;
    if (spraying) {
      const pass = enc.beginComputePass();
      pass.setPipeline(sprayStep);
      pass.setBindGroup(0, sprayInputs);
      pass.setBindGroup(1, sprayWind);
      pass.dispatchWorkgroups(Math.ceil(spray.drops / 128));
      pass.end();
    }
    drawReflections(enc, g, spraying, visible);
    const scene = enc.beginRenderPass({
      colorAttachments: [cleared(g.hdrA)],
      depthStencilAttachment: { view: g.depth.view, depthLoadOp: "clear", depthStoreOp: "store", depthClearValue: 0.0 },
    });
    scene.setBindGroup(0, litGroup);
    scene.setBindGroup(1, g.waterGroup);
    scene.setPipeline(skyPipe);
    scene.draw(3);
    scene.setPipeline(terrainPipe);
    scene.setVertexBuffer(0, groundGeo.vb);
    scene.setIndexBuffer(groundGeo.ib, "uint32");
    scene.drawIndexed(groundGeo.indexCount);
    scene.setPipeline(stackPipe);
    scene.setVertexBuffer(0, stackGeo.vb);
    scene.setIndexBuffer(stackGeo.ib, "uint32");
    scene.drawIndexed(stackGeo.indexCount, 7);
    drawArrow(scene);
    scene.end();

    function drawDust(pipe, light, depth, range, stride) {
      const pass = enc.beginRenderPass({ colorAttachments: [cleared(light), cleared(depth)] });
      pass.setPipeline(pipe);
      pass.setBindGroup(0, litGroup);
      pass.setBindGroup(1, g.depthGroup);
      pass.setBindGroup(2, lightGroup);
      pass.setIndexBuffer(quadIB, "uint32");
      drawSand(pass, range, stride);
      pass.end();
    }
    drawDust(grainPipe, g.grainLight, g.grainDepth, visible, 1);
    drawDust(mistPipe, g.mistLight, g.mistDepth, airborne, MIST_EVERY);

    fullscreen(enc, g.hdrB.view, motionPipe, g.motion);
    fullscreen(enc, g.hdrA.view, dofPipe, g.dof);
    fullscreen(enc, g.hdrB.view, dustOverPipe, g.dustOver);
    if (spraying) {
      const water = enc.beginRenderPass({
        colorAttachments: [{ view: g.hdrB.view, loadOp: "load", storeOp: "store" }],
        depthStencilAttachment: { view: g.depth.view, depthLoadOp: "load", depthStoreOp: "discard" },
      });
      drawSpray(water, g, false);
      water.end();
    }
    g.bloom.forEach((level, i) => fullscreen(enc, level.view, downPipe, g.down[i]));
    for (let i = BLOOM_LEVELS - 2; i >= 0; i--) fullscreen(enc, g.bloom[i].view, upPipe, g.up[i], "load");
    fullscreen(enc, context.getCurrentTexture().createView(), finalPipe, g.final);

    device.queue.submit([enc.finish()]);
    if (state.playing) frameNo++;
  }

  // ---------- UI ----------
  const btnPlay = document.getElementById("btn-play");
  const takeBtns = [...document.querySelectorAll("[data-take]")];
  const btnNeural = document.getElementById("btn-flow-neural");
  const btnAnalytic = document.getElementById("btn-flow-analytic");
  const btnLight = document.getElementById("btn-light");
  const speedSlider = document.getElementById("speed-slider");
  const speedVal = document.getElementById("speed-value");

  function syncUI() {
    dirty = true;
    btnPlay.textContent = state.playing ? "Pause" : "Play";
    btnPlay.setAttribute("aria-pressed", String(!state.playing));
    for (const b of takeBtns) {
      const active = !state.freeCam && Number(b.dataset.take) === state.take;
      b.classList.toggle("active", active);
      b.setAttribute("aria-pressed", String(active));
    }
    btnNeural.classList.toggle("active", state.flowMode === 0);
    btnNeural.setAttribute("aria-pressed", String(state.flowMode === 0));
    btnAnalytic.classList.toggle("active", state.flowMode === 1);
    btnAnalytic.setAttribute("aria-pressed", String(state.flowMode === 1));
    btnLight.classList.toggle("active", state.neuralLight);
    btnLight.setAttribute("aria-pressed", String(state.neuralLight));
    speedSlider.value = String(state.timeScale);
    speedVal.textContent = `${state.timeScale.toFixed(2)}×`;
    wake();
  }

  function setTake(take) {
    state.take = take;
    state.freeCam = false;
    state.flyOffset = [0, 0, 0];
    syncUI();
  }

  function enterFreeCam() {
    dirty = true;
    if (state.freeCam) {
      wake();
      return;
    }
    const off = vec3.sub(lastView.eye, lastView.target);
    state.orbitDist = Math.max(vec3.len(off), 0.1);
    state.orbitYaw = Math.atan2(off[0], off[2]);
    state.orbitPitch = Math.asin(clamp(off[1] / state.orbitDist, -0.98, 0.98));
    state.flyOffset = vec3.sub(lastView.target, frameAtPath(path, path.sOf(state.time)).P);
    state.freeCam = true;
    syncUI();
  }

  btnPlay.addEventListener("click", () => { state.playing = !state.playing; syncUI(); });
  for (const b of takeBtns) b.addEventListener("click", () => setTake(Number(b.dataset.take)));
  btnLight.addEventListener("click", () => { state.neuralLight = !state.neuralLight; syncUI(); });
  btnNeural.addEventListener("click", () => { state.flowMode = 0; syncUI(); });
  btnAnalytic.addEventListener("click", () => { state.flowMode = 1; syncUI(); });
  speedSlider.addEventListener("input", () => { state.timeScale = parseFloat(speedSlider.value); syncUI(); });

  const pointers = new Map();
  let pinchDist = 0;
  const pinchSpan = () => {
    const [a, b] = [...pointers.values()];
    return Math.hypot(b.x - a.x, b.y - a.y);
  };
  canvas.onpointerdown = (e) => {
    if (e.pointerType === "mouse" && e.button !== 0) return;
    canvas.setPointerCapture(e.pointerId);
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (pointers.size === 2) pinchDist = pinchSpan();
  };
  canvas.onpointermove = (e) => {
    const prev = pointers.get(e.pointerId);
    if (!prev) return;
    const dx = e.clientX - prev.x;
    const dy = e.clientY - prev.y;
    prev.x = e.clientX;
    prev.y = e.clientY;
    enterFreeCam();
    if (pointers.size === 2) {
      const span = pinchSpan();
      if (pinchDist > 0 && span > 0) {
        state.orbitDist = clamp(state.orbitDist * (pinchDist / span), 2.5, 60.0);
      }
      pinchDist = span;
      return;
    }
    state.orbitYaw -= dx * 0.0055;
    state.orbitPitch = clamp(state.orbitPitch + dy * 0.0045, -0.35, 1.25);
  };
  const releasePointer = (e) => {
    pointers.delete(e.pointerId);
    if (pointers.size < 2) pinchDist = 0;
  };
  canvas.onpointerup = releasePointer;
  canvas.onpointercancel = releasePointer;
  canvas.ondblclick = () => setTake(state.take);
  canvas.addEventListener("wheel", (e) => {
    e.preventDefault();
    enterFreeCam();
    state.orbitDist = clamp(state.orbitDist * (1 + e.deltaY * 0.0012), 2.5, 60.0);
  }, { passive: false });

  const keysHeld = new Set();
  window.addEventListener("keydown", (e) => {
    if (e.metaKey || e.ctrlKey || e.altKey || e.repeat) return;
    const tag = e.target?.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
    if (e.code === "Space" && tag === "BUTTON") return;
    if (e.code === "Space") { e.preventDefault(); state.playing = !state.playing; syncUI(); }
    if (e.key >= "1" && e.key <= "4") setTake(Number(e.key));
    if (e.key === "r" || e.key === "R") setTake(state.take);
    if (FLY[e.code]) { keysHeld.add(e.code); wake(); }
  });
  window.addEventListener("blur", () => keysHeld.clear());
  window.addEventListener("keyup", (e) => keysHeld.delete(e.code));

  const FLY = { KeyW: [1, 0, 0], KeyS: [-1, 0, 0], KeyD: [0, 1, 0], KeyA: [0, -1, 0], KeyE: [0, 0, 1], KeyQ: [0, 0, -1] };
  function fly(dt) {
    const forward = vec3.norm(vec3.sub(lastView.target, lastView.eye));
    const right = vec3.norm(vec3.cross(forward, [0, 1, 0]));
    for (const [code, [f, r, u]] of Object.entries(FLY)) {
      if (!keysHeld.has(code)) continue;
      enterFreeCam();
      const move = vec3.add(vec3.add(vec3.scale(forward, f), vec3.scale(right, r)), [0, u, 0]);
      state.flyOffset = vec3.add(state.flyOffset, vec3.scale(move, 7.0 * dt));
    }
  }

  // ---------- frame loop ----------
  let lastNow = performance.now();
  let frameCount = 0;
  let fpsSmooth = 60;
  let rafId = 0;
  const frameTimes = [];
  const loadingStatus = document.getElementById("loading-status");

  function wake() {
    if (rafId || state.manualDrive || failed || document.hidden) return;
    if (!state.playing && !dirty && !keysHeld.size) return;
    lastNow = performance.now();
    rafId = requestAnimationFrame(renderFrame);
  }

  window.addEventListener("resize", () => { dirty = true; wake(); });
  document.addEventListener("visibilitychange", () => {
    if (document.hidden) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    } else {
      dirty = true;
      wake();
    }
  });

  function renderFrame(now) {
    rafId = 0;
    if (state.manualDrive || failed || document.hidden) return;
    if (!allocateTargets()) return;
    if (!state.playing && !dirty && !keysHeld.size) return;
    const rawDt = clamp((now - lastNow) * 0.001, 0.001, 0.05);
    lastNow = now;
    frameTimes.push(rawDt * 1000);
    if (frameTimes.length > 60) frameTimes.shift();
    fpsSmooth = fpsSmooth * 0.9 + (1 / rawDt) * 0.1;

    if (state.playing) state.time += rawDt * state.timeScale;
    if (state.time >= path.duration) state.time %= path.duration;
    if (keysHeld.size) fly(rawDt);
    drawFrame(state.time, SIM_STEP * 2.5);
    if (frameCount === 0) loadingStatus.hidden = true;
    dirty = false;
    frameCount++;
    if (state.playing || dirty || keysHeld.size) rafId = requestAnimationFrame(renderFrame);
  }

  async function renderExact(t) {
    allocateTargets();
    state.time = t;
    frameNo = Math.round(t * 30);
    drawFrame(t, SIM_STEP);
    loadingStatus.hidden = true;
    await device.queue.onSubmittedWorkDone();
  }

  window.__arrowApp = {
    ready: true,
    particleCount,
    flowMeta: {
      winner: meta.winner,
      quantization: meta.quantization,
      bytesInt8: meta.bytes_int8,
      kibInt8: meta.kib_int8,
      cosineInt8: meta.metrics_int8.cosine_sim,
      relL2Int8: meta.metrics_int8.rel_l2,
      compressionVs160MiB: meta.compression_ratio_int8_vs_160mib,
    },
    getStats: () => {
      const sorted = [...frameTimes].sort((a, b) => a - b);
      const medMs = sorted.length ? sorted[Math.floor(sorted.length / 2)] : 16.67;
      return {
        fpsSmooth: Math.round(fpsSmooth * 10) / 10,
        fpsMedian: Math.round((1000 / Math.max(medMs, 0.1)) * 10) / 10,
        frameMsMedian: Math.round(medMs * 100) / 100,
        frameCount,
        refTime: state.time,
        take: state.take,
        neuralLight: state.neuralLight,
        lightBytes: lightWeights.byteLength,
        flowMode: state.flowMode === 0 ? "neural" : "analytic",
        particleCount,
        canvasSize: [width, height],
      };
    },
    setTake,
    setFlowMode: (m) => { state.flowMode = m === "analytic" ? 1 : 0; syncUI(); },
    setPlaying: (p) => { state.playing = !!p; syncUI(); },
    setTimeScale: (s) => { state.timeScale = s; syncUI(); },
    resetFrameStats: () => { frameTimes.length = 0; },
    // Frame-exact stepping for the synchronized comparison video
    prepareDeterministic: async (tStart) => {
      state.manualDrive = true;
      setTake(1);
      dustClock = null;
      await renderExact(tStart);
    },
    renderAtTime: renderExact,
  };

  syncUI();
}

init().catch((err) => {
  console.error(err);
  showFallback(`WebGPU initialization error: ${err?.message || err}`);
});
