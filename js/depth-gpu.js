// Depth Anything V2 Small, written directly as WebGPU compute shaders.
//
// Why not a ready-made runtime: the usual ones ship 20+ MB of WebAssembly that recent iOS
// versions kill for using too much memory. This is the same network, checked against the
// reference, in one file. Input: an RGBA image of (gw*14) x (gh*14). Output: relative inverse
// depth at (gw*8) x (gh*8). Bigger means closer.

import { parseWeights, expandF16, expandF32, resizePositions, toHalf } from './weights.js';

const DIM = 384;
const HEADS = 6;
const HEAD_DIM = 64;
const TAPS = [2, 5, 8, 11];
const TAP_WIDTH = [48, 96, 192, 384];
const FEATURES = 64;

export class DepthGPU {
  static async create(weightsBuffer, { gpu = globalThis.navigator?.gpu, half = true, slices = 4 } = {}) {
    if (!gpu) throw new Error('This browser has no WebGPU');
    const adapter = await gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) throw new Error('No WebGPU adapter');
    const f16 = half && adapter.features.has('shader-f16');
    const device = await adapter.requestDevice({ requiredFeatures: f16 ? ['shader-f16'] : [] });
    const engine = new DepthGPU(device, f16, slices);
    engine.info = adapter.info ? [adapter.info.vendor, adapter.info.architecture].filter(Boolean).join(' ') : '';
    engine.#loadWeights(parseWeights(weightsBuffer));
    return engine;
  }

  constructor(device, f16, slices) {
    this.device = device;
    this.f16 = f16;
    this.slices = slices;
    this.lost = false;
    device.lost.then((e) => { this.lost = true; this.onlost?.(e); });
    this.w = new Map();
    this.pipelines = new Map();
    this.bytes = f16 ? 2 : 4;
  }

  // ---- weights --------------------------------------------------------------------------------

  #upload(array) {
    const size = Math.ceil(array.byteLength / 16) * 16;
    const b = this.device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, mappedAtCreation: true });
    new array.constructor(b.getMappedRange(), 0, array.length).set(array);
    b.unmap();
    return b;
  }

  #loadWeights(file) {
    const expand = this.f16 ? expandF16 : expandF32;
    const Arr = this.f16 ? Uint16Array : Float32Array;
    const plain = (name) => this.w.set(name, this.#upload(expand(file.get(name))));
    // OIHW -> [oc/4][ic/4][ky][kx][4 out][4 in]
    const conv = (name) => {
      const t = file.get(`${name}.w`);
      const [oc, ic, kh, kw] = t.shape;
      const src = expand(t);
      const dst = new Arr(oc * ic * kh * kw);
      let p = 0;
      for (let o4 = 0; o4 < oc; o4 += 4) for (let i4 = 0; i4 < ic; i4 += 4) {
        for (let k = 0; k < kh * kw; k++) for (let o = 0; o < 4; o++) for (let i = 0; i < 4; i++) {
          dst[p++] = src[((o4 + o) * ic + i4 + i) * kh * kw + k];
        }
      }
      this.w.set(`${name}.w`, this.#upload(dst));
      if (file.has(`${name}.b`)) plain(`${name}.b`);
    };
    // OIHW -> [ky][kx][oc/4][ic/4][4 out][4 in]
    const deconv = (name) => {
      const t = file.get(`${name}.w`);
      const [oc, ic, kh, kw] = t.shape;
      const src = expand(t);
      const dst = new Arr(oc * ic * kh * kw);
      let p = 0;
      for (let k = 0; k < kh * kw; k++) for (let o4 = 0; o4 < oc; o4 += 4) for (let i4 = 0; i4 < ic; i4 += 4) {
        for (let o = 0; o < 4; o++) for (let i = 0; i < 4; i++) dst[p++] = src[((o4 + o) * ic + i4 + i) * kh * kw + k];
      }
      this.w.set(`${name}.w`, this.#upload(dst));
      plain(`${name}.b`);
    };
    const linear = (name) => { plain(`${name}.w`); plain(`${name}.b`); };

    linear('patch');
    this.positions = { grid: expandF32(file.get('pos')), cls: expandF32(file.get('cls')).slice(), posCls: expandF32(file.get('poscls')).slice(), bias: expandF32(file.get('patch.b')).slice() }; // copies, so the file itself can go
    for (let b = 0; b < 12; b++) {
      linear(`b${b}.n1`); linear(`b${b}.qkv`); linear(`b${b}.proj`); plain(`b${b}.g1`);
      linear(`b${b}.n2`); linear(`b${b}.fc1`); linear(`b${b}.fc2`); plain(`b${b}.g2`);
    }
    linear('norm');
    for (let i = 0; i < 4; i++) { linear(`proj${i}`); conv(`rn${i + 1}`); }
    deconv('up0'); deconv('up1'); conv('down3');
    for (const r of [1, 2, 3, 4]) {
      for (const u of r === 4 ? [2] : [1, 2]) { conv(`f${r}.u${u}.c1`); conv(`f${r}.u${u}.c2`); }
      linear(`f${r}.out`);
    }
    conv('out1'); conv('out2'); linear('out3');
  }

  // ---- graph ----------------------------------------------------------------------------------

  /** Lay the network out for a grid of gw x gh patches. Call again when the phone rotates. */
  async setGrid(gw, gh) {
    if (this.gw === gw && this.gh === gh) return;
    for (const b of this.buffers ?? []) b.destroy();
    this.buffers = [];
    this.gw = gw;
    this.gh = gh;
    this.width = gw * 14;
    this.height = gh * 14;
    this.outWidth = gw * 8;
    this.outHeight = gh * 8;
    this.ops = [];
    const S = this.#shaders();
    const w = (n) => this.w.get(n);
    const N = gw * gh + 1;
    const rows = Math.ceil(N / 4) * 4;
    const D4 = DIM / 4;

    const px = this.#buffer(this.width * this.height * 4, GPUBufferUsage.COPY_DST);
    this.input = px;
    const patches = this.#vec4(rows * 147);
    let x = this.#vec4(rows * D4);
    let y = this.#vec4(rows * D4);
    const normed = this.#vec4(rows * D4);
    const qkv = this.#vec4(rows * D4 * 3);
    const att = this.#vec4(HEADS * rows * (rows / 4));
    const prob = this.#vec4(HEADS * rows * (rows / 4));
    const mixed = this.#vec4(rows * D4);
    const mlp = this.#vec4(rows * D4 * 4);

    // Row 0 is the class token; the patch projection writes only its bias there, so cancel that.
    const pos = new Float32Array(rows * DIM);
    pos.set(resizePositions(this.positions.grid, DIM, gw, gh), DIM);
    for (let i = 0; i < DIM; i++) pos[i] = this.positions.cls[i] + this.positions.posCls[i] - this.positions.bias[i];
    const posBuf = this.#upload(this.f16 ? Uint16Array.from(pos, toHalf) : pos);
    this.buffers.push(posBuf);

    this.#op(S.prep(gw, gh), [px, patches], [gw * gh * 147, 1, 1]);
    this.#op(S.linear({ rows, K4: 147, M4: D4, residual: true }), [patches, w('patch.w'), w('patch.b'), posBuf, x], S.linearSize(rows, D4));

    const taps = [];
    for (let b = 0; b < 12; b++) {
      const p = `b${b}`;
      this.#op(S.norm({ rows }), [x, w(`${p}.n1.w`), w(`${p}.n1.b`), normed], [rows, 1, 1]);
      this.#op(S.linear({ rows, K4: D4, M4: D4 * 3 }), [normed, w(`${p}.qkv.w`), w(`${p}.qkv.b`), qkv], S.linearSize(rows, D4 * 3));
      this.#op(S.scores({ rows }), [qkv, att], [rows / 4, rows / 8, HEADS]);
      this.#op(S.softmax({ rows, N }), [att, prob], [HEADS * rows, 1, 1]);
      this.#op(S.mix({ rows, N }), [prob, qkv, mixed], [rows / 4, HEAD_DIM / 8, HEADS]);
      this.#op(S.linear({ rows, K4: D4, M4: D4, residual: true, gamma: true }),
        [mixed, w(`${p}.proj.w`), w(`${p}.proj.b`), x, w(`${p}.g1`), y], S.linearSize(rows, D4));
      this.#op(S.norm({ rows }), [y, w(`${p}.n2.w`), w(`${p}.n2.b`), normed], [rows, 1, 1]);
      this.#op(S.linear({ rows, K4: D4, M4: D4 * 4, gelu: true }), [normed, w(`${p}.fc1.w`), w(`${p}.fc1.b`), mlp], S.linearSize(rows, D4 * 4));
      this.#op(S.linear({ rows, K4: D4 * 4, M4: D4, residual: true, gamma: true }),
        [mlp, w(`${p}.fc2.w`), w(`${p}.fc2.b`), y, w(`${p}.g2`), x], S.linearSize(rows, D4));
      const t = TAPS.indexOf(b);
      if (t >= 0) {
        const c = TAP_WIDTH[t];
        const tokens = this.#vec4(gw * gh * D4);
        const out = this.#vec4(gw * gh * (c / 4));
        this.#op(S.norm({ rows: gw * gh, skip: 1 }), [x, w('norm.w'), w('norm.b'), tokens], [gw * gh, 1, 1]);
        this.#op(S.linear({ rows: gw * gh, K4: D4, M4: c / 4 }), [tokens, w(`proj${t}.w`), w(`proj${t}.b`), out], S.linearSize(gw * gh, c / 4));
        taps.push(out);
      }
    }

    // Decoder: four scales, merged coarse to fine.
    const image = (W, H, C) => ({ W, H, C, b: this.#vec4(W * H * (C / 4)) });
    const deconv = (src, k, name) => {
      const o = image(src.W * k, src.H * k, src.C);
      this.#op(S.deconv({ W: src.W, H: src.H, C4: src.C / 4, k }), [src.b, w(`${name}.w`), w(`${name}.b`), o.b], [Math.ceil((o.W * o.H)), src.C / 4, 1]);
      return o;
    };
    const conv = (src, C, name, opt = {}) => {
      const stride = opt.stride ?? 1;
      const o = image(Math.floor((src.W - 1) / stride) + 1, Math.floor((src.H - 1) / stride) + 1, C);
      const bias = opt.bias !== false;
      const binds = [src.b, w(`${name}.w`)];
      if (bias) binds.push(w(`${name}.b`));
      if (opt.add) binds.push(opt.add.b);
      binds.push(o.b);
      const code = S.conv({ W: src.W, H: src.H, OW: o.W, OH: o.H, I4: src.C / 4, O4: C / 4, stride, bias, add: !!opt.add, pre: !!opt.pre, post: !!opt.post });
      this.#op(code, binds, stride === 1 ? [Math.ceil(o.W / 4), o.H, C / 4] : [o.W, o.H, C / 4]);
      return o;
    };
    const residualUnit = (src, name) => conv(conv(src, FEATURES, `${name}.c1`, { pre: true }), FEATURES, `${name}.c2`, { pre: true, add: src });
    const pointwise = (src, name) => {
      const o = image(src.W, src.H, src.C);
      this.#op(S.linear({ rows: src.W * src.H, K4: src.C / 4, M4: src.C / 4 }), [src.b, w(`${name}.w`), w(`${name}.b`), o.b], S.linearSize(src.W * src.H, src.C / 4));
      return o;
    };
    const upsample = (src, W, H, add) => {
      const o = image(W, H, src.C);
      this.#op(S.upsample({ SW: src.W, SH: src.H, W, H, C4: src.C / 4, add: !!add }), add ? [src.b, add.b, o.b] : [src.b, o.b], [W * H, src.C / 4, 1]);
      return o;
    };

    const base = taps.map((b, i) => ({ W: gw, H: gh, C: TAP_WIDTH[i], b }));
    const l1 = conv(deconv(base[0], 4, 'up0'), FEATURES, 'rn1', { bias: false });
    const l2 = conv(deconv(base[1], 2, 'up1'), FEATURES, 'rn2', { bias: false });
    const l3 = conv(base[2], FEATURES, 'rn3', { bias: false });
    const l4 = conv(conv(base[3], 384, 'down3', { stride: 2 }), FEATURES, 'rn4', { bias: false });

    // The 1x1 projection commutes with bilinear upsampling, so it runs at the smaller size.
    let path = pointwise(residualUnit(l4, 'f4.u2'), 'f4.out');
    for (const [level, name] of [[l3, 'f3'], [l2, 'f2'], [l1, 'f1']]) {
      const merged = upsample(path, level.W, level.H, residualUnit(level, `${name}.u1`));
      path = pointwise(residualUnit(merged, `${name}.u2`), `${name}.out`);
    }
    const fine = conv(upsample(path, gw * 8, gh * 8), 32, 'out1');
    const last = conv(fine, 32, 'out2', { post: true });
    const outSize = gw * 8 * gh * 8 * 4;
    const depth = this.#buffer(outSize, GPUBufferUsage.COPY_SRC);
    this.#op(S.final({ count: gw * 8 * gh * 8 }), [last.b, w('out3.w'), w('out3.b'), depth], [gw * 8 * gh * 8, 1, 1]);
    this.output = depth;
    this.staging = this.device.createBuffer({ size: outSize, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
    this.buffers.push(this.staging);

    // Compile once per distinct shader.
    const unique = [...new Set(this.ops.map((o) => o.code))].filter((c) => !this.pipelines.has(c));
    await Promise.all(unique.map(async (code) => {
      const module = this.device.createShaderModule({ code });
      this.pipelines.set(code, await this.device.createComputePipelineAsync({ layout: 'auto', compute: { module, entryPoint: 'main' } }));
    }));
    for (const op of this.ops) {
      op.pipeline = this.pipelines.get(op.code);
      op.group = this.device.createBindGroup({
        layout: op.pipeline.getBindGroupLayout(0),
        entries: op.binds.map((buffer, binding) => ({ binding, resource: { buffer } })),
      });
    }
  }

  #buffer(size, usage = 0) {
    const b = this.device.createBuffer({ size, usage: GPUBufferUsage.STORAGE | usage });
    this.buffers.push(b);
    return b;
  }

  #vec4(count) { return this.#buffer(count * 4 * this.bytes, GPUBufferUsage.COPY_SRC); }

  #op(shader, binds, size) {
    const [sx, sy, sz] = shader.group;
    this.ops.push({ code: shader.code, binds, size: [Math.ceil(size[0] / sx), Math.ceil(size[1] / sy), Math.ceil(size[2] / sz)] });
  }

  // ---- run ------------------------------------------------------------------------------------

  /**
   * One frame. The work goes to the GPU in a few pieces and each waits for the one before it:
   * iOS stalls when several are queued, and the gaps let the camera view keep drawing.
   */
  async run(rgba) {
    const { device, ops, slices } = this;
    device.queue.writeBuffer(this.input, 0, rgba);
    const step = Math.ceil(ops.length / slices);
    for (let s = 0; s < ops.length; s += step) {
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      for (const op of ops.slice(s, s + step)) {
        pass.setPipeline(op.pipeline);
        pass.setBindGroup(0, op.group);
        pass.dispatchWorkgroups(...op.size);
      }
      pass.end();
      const last = s + step >= ops.length;
      if (last) encoder.copyBufferToBuffer(this.output, 0, this.staging, 0, this.staging.size);
      device.queue.submit([encoder.finish()]);
      if (!last) await device.queue.onSubmittedWorkDone();
    }
    await this.staging.mapAsync(GPUMapMode.READ);
    const out = new Float32Array(this.staging.getMappedRange().slice(0));
    this.staging.unmap();
    return out;
  }

  destroy() { this.device.destroy(); }

  // ---- shaders --------------------------------------------------------------------------------

  #shaders() {
    const F = this.f16 ? 'f16' : 'f32';
    const head = `${this.f16 ? 'enable f16;\n' : ''}alias F = ${F};\nalias V = vec4<${F}>;\nalias M = mat4x4<${F}>;\n`;
    const bind = (names, types = {}) => names.map((n, i) => `@group(0) @binding(${i}) var<storage, ${i === names.length - 1 ? 'read_write' : 'read'}> ${n}: array<${types[n] ?? 'V'}>;`).join('\n');
    const shader = (names, group, body, types) => ({
      group,
      code: `${head}${bind(names, types)}\n@compute @workgroup_size(${group.join(', ')})\nfn main(@builtin(global_invocation_id) g: vec3<u32>) {\n${body}\n}\n`,
    });
    const range = (n, f) => Array.from({ length: n }, (_, i) => f(i)).join('\n');

    return {
      // RGBA bytes -> normalised patches, one row of 588 values per patch
      prep: (gw, gh) => shader(['px', 'o'], [64, 1, 1], `
  if (g.x >= ${gw * gh * 147}u) { return; }
  let cell = g.x / 147u;
  let k = (g.x % 147u) * 4u;
  let origin = (cell / ${gw}u) * ${14 * gw * 14}u + (cell % ${gw}u) * 14u;
  var mean = vec3<f32>(0.485, 0.456, 0.406);
  var dev = vec3<f32>(0.229, 0.224, 0.225);
  var v: vec4<f32>;
  for (var s = 0u; s < 4u; s++) {
    let e = k + s;
    let c = e / 196u;
    let r = e % 196u;
    let p = unpack4x8unorm(px[origin + (r / 14u) * ${gw * 14}u + r % 14u]);
    v[s] = (p[c] - mean[c]) / dev[c];
  }
  o[g.x + 147u] = V(v);`, { px: 'u32' }),

      // Matrix product with a fixed weight matrix, four rows by eight outputs at a time
      linearSize: (rows, M4) => [Math.ceil(rows / 4), Math.ceil(M4 / 2), 1],
      linear: ({ rows, K4, M4, residual, gamma, gelu }) => {
        const names = ['a', 'w', 'b', ...(residual ? ['r'] : []), ...(gamma ? ['s'] : []), 'o'];
        const wrap = (i, j) => {
          let e = `(s${i}${j} + b[c + ${j}u])`;
          if (gelu) e = `gelu(${e})`;
          if (gamma) e = `${e} * s[c + ${j}u]`;
          if (residual) e = `r[(row + ${i}u) * ${M4}u + c + ${j}u] + ${e}`;
          return e;
        };
        const s = shader(names, [8, 8, 1], `
  let row = g.x * 4u;
  let c = g.y * 2u;
  if (row >= ${rows}u || c >= ${M4}u) { return; }
${range(4, (i) => `  let a${i} = min(row + ${i}u, ${rows - 1}u) * ${K4}u;`)}
${range(8, (i) => `  let w${i} = min(c * 4u + ${i}u, ${M4 * 4 - 1}u) * ${K4}u;`)}
${range(4, (i) => `  var s${i}0 = V(0); var s${i}1 = V(0);`)}
  for (var k = 0u; k < ${K4}u; k++) {
    let m0 = M(w[w0 + k], w[w1 + k], w[w2 + k], w[w3 + k]);
    let m1 = M(w[w4 + k], w[w5 + k], w[w6 + k], w[w7 + k]);
${range(4, (i) => `    let x${i} = a[a${i} + k]; s${i}0 += x${i} * m0; s${i}1 += x${i} * m1;`)}
  }
${range(4, (i) => `  if (row + ${i}u < ${rows}u) {
    o[(row + ${i}u) * ${M4}u + c] = ${wrap(i, 0)};
    if (c + 1u < ${M4}u) { o[(row + ${i}u) * ${M4}u + c + 1u] = ${wrap(i, 1)}; }
  }`)}`);
        if (gelu) {
          s.code = s.code.replace('@compute', `fn gelu(v: V) -> V {
  let x = vec4<f32>(v);
  let z = abs(x) * 0.7071067811865476;
  let t = 1.0 / (1.0 + 0.3275911 * z);
  let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-z * z);
  return V(0.5 * x * (1.0 + sign(x) * y));
}
@compute`);
        }
        return s;
      },

      norm: ({ rows, skip = 0 }) => shader(['x', 'w', 'b', 'o'], [32, 1, 1], `
  if (g.x >= ${rows}u) { return; }
  let i = (g.x + ${skip}u) * ${DIM / 4}u;
  let j = g.x * ${DIM / 4}u;
  var mean = 0.0;
  for (var k = 0u; k < ${DIM / 4}u; k++) { mean += dot(vec4<f32>(x[i + k]), vec4<f32>(1.0)); }
  mean /= ${DIM}.0;
  var v = 0.0;
  for (var k = 0u; k < ${DIM / 4}u; k++) { let d = vec4<f32>(x[i + k]) - mean; v += dot(d, d); }
  let s = inverseSqrt(v / ${DIM}.0 + 1e-6);
  for (var k = 0u; k < ${DIM / 4}u; k++) { o[j + k] = V((vec4<f32>(x[i + k]) - mean) * s) * w[k] + b[k]; }`),

      // Attention scores: query rows against key rows, per head
      scores: ({ rows }) => {
        const D = DIM / 4;
        const H4 = HEAD_DIM / 4;
        return shader(['q', 'o'], [8, 8, 1], `
  let row = g.x * 4u;
  let c = g.y * 2u;
  if (row >= ${rows}u || c >= ${rows / 4}u) { return; }
  let h = g.z * ${H4}u;
${range(4, (i) => `  let a${i} = (row + ${i}u) * ${D * 3}u + h;`)}
${range(8, (i) => `  let w${i} = min(c * 4u + ${i}u, ${rows - 1}u) * ${D * 3}u + ${D}u + h;`)}
${range(4, (i) => `  var s${i}0 = V(0); var s${i}1 = V(0);`)}
  for (var k = 0u; k < ${H4}u; k++) {
    let m0 = M(q[w0 + k], q[w1 + k], q[w2 + k], q[w3 + k]);
    let m1 = M(q[w4 + k], q[w5 + k], q[w6 + k], q[w7 + k]);
${range(4, (i) => `    let x${i} = q[a${i} + k] * F(0.125); s${i}0 += x${i} * m0; s${i}1 += x${i} * m1;`)}
  }
  let base = g.z * ${rows * (rows / 4)}u + c;
${range(4, (i) => `  o[base + (row + ${i}u) * ${rows / 4}u] = s${i}0;
  if (c + 1u < ${rows / 4}u) { o[base + (row + ${i}u) * ${rows / 4}u + 1u] = s${i}1; }`)}`);
      },

      softmax: ({ rows, N }) => shader(['x', 'o'], [64, 1, 1], `
  if (g.x >= ${HEADS * rows}u || g.x % ${rows}u >= ${N}u) { return; }
  let i = g.x * ${rows / 4}u;
  let full = ${Math.floor(N / 4)}u;
  let tail = vec4<f32>(${[0, 1, 2, 3].map((k) => (Math.floor(N / 4) * 4 + k < N ? '1.0' : '0.0')).join(', ')});
  var top = -1e9;
  for (var k = 0u; k < full; k++) { let v = vec4<f32>(x[i + k]); top = max(top, max(max(v.x, v.y), max(v.z, v.w))); }
  ${N % 4 ? 'let last = vec4<f32>(x[i + full]); let lm = mix(vec4<f32>(-1e9), last, tail); top = max(top, max(max(lm.x, lm.y), max(lm.z, lm.w)));' : ''}
  var sum = 0.0;
  for (var k = 0u; k < full; k++) { sum += dot(exp(vec4<f32>(x[i + k]) - top), vec4<f32>(1.0)); }
  ${N % 4 ? 'sum += dot(exp(last - top) * tail, vec4<f32>(1.0));' : ''}
  let inv = 1.0 / sum;
  for (var k = 0u; k < full; k++) { o[i + k] = V(exp(vec4<f32>(x[i + k]) - top) * inv); }
  ${N % 4 ? 'o[i + full] = V(exp(last - top) * tail * inv);' : ''}`),

      // Probabilities times values
      mix: ({ rows, N }) => {
        const D = DIM / 4;
        const H4 = HEAD_DIM / 4;
        const last = rows - 1;
        return shader(['p', 'q', 'o'], [8, 4, 1], `
  let row = g.x * 4u;
  let c = g.y * 2u + g.z * ${H4}u;
  if (row >= ${rows}u || g.y >= ${H4 / 2}u) { return; }
  let base = (g.z * ${rows}u + row) * ${rows / 4}u;
${range(4, (i) => `  var s${i}0 = V(0); var s${i}1 = V(0);`)}
  for (var k = 0u; k < ${Math.ceil(N / 4)}u; k++) {
    let v = k * ${4 * D * 3}u + ${2 * D}u + c;
    let m0 = M(q[v], q[v + ${D * 3}u], q[v + ${D * 6}u], q[v + ${D * 9}u]);
    let m1 = M(q[v + 1u], q[v + ${D * 3 + 1}u], q[v + ${D * 6 + 1}u], q[v + ${D * 9 + 1}u]);
${range(4, (i) => `    let x${i} = p[base + ${i * (rows / 4)}u + k]; s${i}0 += m0 * x${i}; s${i}1 += m1 * x${i};`)}
  }
${range(4, (i) => `  if (row + ${i}u <= ${last}u) { let d = (row + ${i}u) * ${D}u + c; o[d] = s${i}0; o[d + 1u] = s${i}1; }`)}`);
      },

      deconv: ({ W, H, C4, k }) => shader(['x', 'w', 'b', 'o'], [32, 2, 1], `
  if (g.x >= ${W * H * k * k}u || g.y >= ${C4}u) { return; }
  let ox = g.x % ${W * k}u;
  let oy = g.x / ${W * k}u;
  let s = ((oy / ${k}u) * ${W}u + ox / ${k}u) * ${C4}u;
  let t = (((oy % ${k}u) * ${k}u + ox % ${k}u) * ${C4}u + g.y) * ${C4 * 4}u;
  var a = b[g.y];
  for (var i = 0u; i < ${C4}u; i++) {
    let j = t + i * 4u;
    a += x[s + i] * M(w[j], w[j + 1u], w[j + 2u], w[j + 3u]);
  }
  o[g.x * ${C4}u + g.y] = a;`),

      // 3x3 convolution. Stride 1 handles four neighbouring pixels per invocation.
      conv: ({ W, H, OW, OH, I4, O4, stride, bias, add, pre, post }) => {
        const names = ['x', 'w', ...(bias ? ['b'] : []), ...(add ? ['r'] : []), 'o'];
        const read = (e) => (pre ? `max(${e}, V(0))` : e);
        const finish = (v, x) => {
          let e = bias ? `${v} + b[g.z]` : v;
          if (post) e = `max(${e}, V(0))`;
          if (add) e = `${e} + r[(g.y * ${OW}u + ${x}) * ${O4}u + g.z]`;
          return e;
        };
        if (stride !== 1) {
          return shader(names, [4, 4, 4], `
  if (g.x >= ${OW}u || g.y >= ${OH}u || g.z >= ${O4}u) { return; }
  var a = V(0);
  for (var ky = 0u; ky < 3u; ky++) { for (var kx = 0u; kx < 3u; kx++) {
    let px = i32(g.x * ${stride}u + kx) - 1;
    let py = i32(g.y * ${stride}u + ky) - 1;
    if (px < 0 || py < 0 || px >= ${W} || py >= ${H}) { continue; }
    let s = (u32(py) * ${W}u + u32(px)) * ${I4}u;
    for (var i = 0u; i < ${I4}u; i++) {
      let j = ((g.z * ${I4}u + i) * 9u + ky * 3u + kx) * 4u;
      a += ${read('x[s + i]')} * M(w[j], w[j + 1u], w[j + 2u], w[j + 3u]);
    }
  } }
  o[(g.y * ${OW}u + g.x) * ${O4}u + g.z] = ${finish('a', 'g.x')};`);
        }
        return shader(names, [4, 4, 4], `
  let x0 = g.x * 4u;
  if (x0 >= ${W}u || g.y >= ${H}u || g.z >= ${O4}u) { return; }
${range(6, (i) => `  let cx${i} = i32(x0) + ${i - 1}; let f${i} = select(F(0), F(1), cx${i} >= 0 && cx${i} < ${W}); let p${i} = u32(clamp(cx${i}, 0, ${W - 1})) * ${I4}u;`)}
${range(4, (i) => `  var a${i} = V(0);`)}
  for (var ky = 0u; ky < 3u; ky++) {
    let cy = i32(g.y + ky) - 1;
    if (cy < 0 || cy >= ${H}) { continue; }
    let line = u32(cy) * ${W * I4}u;
    let wy = g.z * ${I4 * 36}u + ky * 12u;
    for (var i = 0u; i < ${I4}u; i++) {
      let j = wy + i * 36u;
      let m0 = M(w[j], w[j + 1u], w[j + 2u], w[j + 3u]);
      let m1 = M(w[j + 4u], w[j + 5u], w[j + 6u], w[j + 7u]);
      let m2 = M(w[j + 8u], w[j + 9u], w[j + 10u], w[j + 11u]);
${range(6, (i) => `      let v${i} = ${read(`x[line + p${i} + i]`)} * f${i};`)}
${range(4, (i) => `      a${i} += v${i} * m0 + v${i + 1} * m1 + v${i + 2} * m2;`)}
    }
  }
${range(4, (i) => `  if (x0 + ${i}u < ${W}u) { o[(g.y * ${W}u + x0 + ${i}u) * ${O4}u + g.z] = ${finish(`a${i}`, `x0 + ${i}u`)}; }`)}`);
      },

      upsample: ({ SW, SH, W, H, C4, add }) => shader(['x', ...(add ? ['r'] : []), 'o'], [32, 2, 1], `
  if (g.x >= ${W * H}u || g.y >= ${C4}u) { return; }
  let p = vec2<f32>(f32(g.x % ${W}u), f32(g.x / ${W}u)) * vec2<f32>(${(SW - 1) / (W - 1)}, ${(SH - 1) / (H - 1)});
  let i = min(vec2<u32>(p), vec2<u32>(${SW - 1}u, ${SH - 1}u));
  let j = min(i + 1u, vec2<u32>(${SW - 1}u, ${SH - 1}u));
  let f = vec2<F>(p - vec2<f32>(i));
  let t = mix(x[(i.y * ${SW}u + i.x) * ${C4}u + g.y], x[(i.y * ${SW}u + j.x) * ${C4}u + g.y], f.x);
  let b = mix(x[(j.y * ${SW}u + i.x) * ${C4}u + g.y], x[(j.y * ${SW}u + j.x) * ${C4}u + g.y], f.x);
  o[g.x * ${C4}u + g.y] = mix(t, b, f.y)${add ? ` + r[g.x * ${C4}u + g.y]` : ''};`),

      final: ({ count }) => shader(['x', 'w', 'b', 'o'], [64, 1, 1], `
  if (g.x >= ${count}u) { return; }
  var a = f32(b[0].x);
  for (var i = 0u; i < 8u; i++) { a += dot(vec4<f32>(x[g.x * 8u + i]), vec4<f32>(w[i])); }
  o[g.x] = max(a, 0.0);`, { o: 'f32' }),
    };
  }
}
