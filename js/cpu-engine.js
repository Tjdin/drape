// Depth Anything V2 Small on the processor, for browsers without WebGPU. Same network and weights as
// depth-gpu.js, with the arithmetic in kernels.wasm. Several times slower, so it works on a smaller picture.

import { parseWeights, expandF32, resizePositions } from './weights.js';

const DIM = 384;
const TAPS = [2, 5, 8, 11];
const TAP_WIDTH = [48, 96, 192, 384];
const FEATURES = 64;

export class CpuEngine {
  static async create(weightsBuffer, wasm) {
    const file = parseWeights(weightsBuffer);
    const memory = new WebAssembly.Memory({ initial: 1024, maximum: 4096 });       // 64 MB to start
    const { instance } = await WebAssembly.instantiate(wasm, { env: { memory } });
    return new CpuEngine(file, memory, instance.exports);
  }

  constructor(file, memory, kernels) {
    this.memory = memory;
    this.k = kernels;
    this.top = 1 << 20;                                          // the first megabyte is the compiler's
    this.w = new Map();
    this.#load(file);
    this.floor = this.top;
  }

  #take(bytes) {
    const at = this.top;
    this.top = Math.ceil((at + bytes) / 16) * 16;
    const missing = this.top - this.memory.buffer.byteLength;
    if (missing > 0) this.memory.grow(Math.ceil(missing / 65536));
    return at;
  }

  #floats(values) {
    const at = this.#take(values.length * 4);
    new Float32Array(this.memory.buffer, at, values.length).set(values);
    return at;
  }

  #load(file) {
    const vector = (name) => this.w.set(name, this.#floats(expandF32(file.get(name))));
    // `order` puts convolution weights in the order the kernel reads pixels: row, column, channel.
    const linear = (name) => {
      const t = file.get(`${name}.w`);
      let { data, scale } = t;
      if (t.kind !== 'q8') {
        const f = expandF32(t);
        data = new Int8Array(t.count);
        scale = new Float32Array(t.rows);
        for (let r = 0; r < t.rows; r++) {
          let m = 0;
          for (let c = 0; c < t.cols; c++) m = Math.max(m, Math.abs(f[r * t.cols + c]));
          scale[r] = m / 127 || 1;
          for (let c = 0; c < t.cols; c++) data[r * t.cols + c] = Math.round(f[r * t.cols + c] / scale[r]);
        }
      }
      const at = this.#take(t.count);
      new Int8Array(this.memory.buffer, at, t.count).set(data);
      this.w.set(`${name}.w`, at);
      this.w.set(`${name}.s`, this.#floats(scale));
      vector(`${name}.b`);
    };
    const conv = (name) => {
      const t = file.get(`${name}.w`);
      const [O, I] = t.shape;
      const f = expandF32(t);
      const out = new Float32Array(t.count);
      for (let o = 0; o < O; o++) for (let i = 0; i < I; i++) for (let p = 0; p < 9; p++) {
        out[(o >> 3) * 72 * I + (p * I + i) * 8 + (o & 7)] = f[(o * I + i) * 9 + p];
      }
      this.w.set(`${name}.w`, this.#floats(out));
      if (file.has(`${name}.b`)) vector(`${name}.b`);
    };
    // A k-fold enlargement is a fully connected layer from one pixel to k x k pixels.
    const enlarge = (name) => {
      const t = file.get(`${name}.w`);
      const [O, I, k] = t.shape;
      const f = expandF32(t);
      const data = new Int8Array(t.count);
      const scale = new Float32Array(O * k * k);
      const bias = new Float32Array(O * k * k);
      const b = expandF32(file.get(`${name}.b`));
      for (let p = 0; p < k * k; p++) for (let o = 0; o < O; o++) {
        const r = p * O + o;
        let m = 0;
        for (let i = 0; i < I; i++) m = Math.max(m, Math.abs(f[(o * I + i) * k * k + p]));
        scale[r] = m / 127 || 1;
        bias[r] = b[o];
        for (let i = 0; i < I; i++) data[r * I + i] = Math.round(f[(o * I + i) * k * k + p] / scale[r]);
      }
      const at = this.#take(t.count);
      new Int8Array(this.memory.buffer, at, t.count).set(data);
      this.w.set(`${name}.w`, at);
      this.w.set(`${name}.s`, this.#floats(scale));
      this.w.set(`${name}.b`, this.#floats(bias));
    };

    linear('patch');
    this.positions = { grid: expandF32(file.get('pos')), cls: expandF32(file.get('cls')), posCls: expandF32(file.get('poscls')) };
    for (let b = 0; b < 12; b++) {
      for (const n of ['n1', 'n2']) { vector(`b${b}.${n}.w`); vector(`b${b}.${n}.b`); }
      linear(`b${b}.qkv`); linear(`b${b}.proj`); linear(`b${b}.fc1`); linear(`b${b}.fc2`);
      vector(`b${b}.g1`); vector(`b${b}.g2`);
    }
    vector('norm.w'); vector('norm.b');
    for (let i = 0; i < 4; i++) { linear(`proj${i}`); conv(`rn${i + 1}`); }
    enlarge('up0'); enlarge('up1'); conv('down3');
    for (const r of [1, 2, 3, 4]) {
      for (const u of r === 4 ? [2] : [1, 2]) { conv(`f${r}.u${u}.c1`); conv(`f${r}.u${u}.c2`); }
      linear(`f${r}.out`);
    }
    conv('out1'); conv('out2');
    this.last = { w: expandF32(file.get('out3.w')), b: expandF32(file.get('out3.b')) };
  }

  setGrid(gw, gh) {
    if (this.gw === gw && this.gh === gh) return;
    this.gw = gw; this.gh = gh;
    this.width = gw * 14; this.height = gh * 14;
    this.outWidth = gw * 8; this.outHeight = gh * 8;
    this.top = this.floor;                                       // reuse the working space
    const N = gw * gh + 1;
    const W = Math.ceil(N / 8) * 8;
    const f = (n) => this.#take(n * 4);
    this.at = {
      px: this.#take(this.width * this.height * 4),
      patches: f(gw * gh * 588), x: f(N * DIM), y: f(N * DIM), normed: f(N * DIM), qkv: f(N * DIM * 3), mlp: f(N * DIM * 4),
      room: f(512 * 8), pack: f((Math.max(N, 64) + 8) * 512), score: f(N * W), line: f(Math.max(gw * 8 * 9 * FEATURES, gw * 9 * DIM)),
    };
    const pos = new Float32Array(N * DIM);
    pos.set(resizePositions(this.positions.grid, DIM, gw, gh), DIM);
    this.at.pos = this.#floats(pos);
    const image = (w, h, c) => ({ W: w, H: h, C: c, at: f(w * h * c) });
    const F = FEATURES;
    this.im = {
      taps: TAP_WIDTH.map((c) => image(gw, gh, c)),
      big0: image(gw * 4, gh * 4, 48), big1: image(gw * 2, gh * 2, 96), small3: image(Math.ceil(gw / 2), Math.ceil(gh / 2), DIM),
      l1: image(gw * 4, gh * 4, F), l2: image(gw * 2, gh * 2, F), l3: image(gw, gh, F), l4: image(Math.ceil(gw / 2), Math.ceil(gh / 2), F),
      t: f(gw * 4 * gh * 4 * F), out: image(gw * 8, gh * 8, F), fine: image(gw * 8, gh * 8, 32), last: image(gw * 8, gh * 8, 32),
      paths: [image(gw * 4, gh * 4, F), image(gw * 2, gh * 2, F), image(gw, gh, F), image(Math.ceil(gw / 2), Math.ceil(gh / 2), F)],
    };
  }

  /** @returns relative inverse depth, outWidth x outHeight */
  run(rgba) {
    const { k, at, im, gw, gh, memory } = this;
    const w = (n) => this.w.get(n);
    const N = gw * gh + 1;
    const dense = (x, stride, name, rows, K, M, o) => k.linear(x, stride, w(`${name}.w`), w(`${name}.s`), w(`${name}.b`), rows, K, M, o, M, at.room);
    new Uint8Array(memory.buffer, at.px, rgba.length).set(rgba);
    k.patches(at.px, gw, gh, at.patches);
    dense(at.patches, 588, 'patch', N - 1, 588, DIM, at.x + DIM * 4);
    k.addTo(at.x + DIM * 4, at.pos + DIM * 4, (N - 1) * DIM);
    const cls = new Float32Array(memory.buffer, at.x, DIM);
    for (let i = 0; i < DIM; i++) cls[i] = this.positions.cls[i] + this.positions.posCls[i];
    for (let b = 0; b < 12; b++) {
      const p = `b${b}`;
      k.norm(at.x, N, DIM, w(`${p}.n1.w`), w(`${p}.n1.b`), at.normed);
      dense(at.normed, DIM, `${p}.qkv`, N, DIM, DIM * 3, at.qkv);
      k.attention(at.qkv, N, at.y, at.pack, at.score);
      dense(at.y, DIM, `${p}.proj`, N, DIM, DIM, at.normed);
      k.addScaled(at.x, at.normed, w(`${p}.g1`), N, DIM);
      k.norm(at.x, N, DIM, w(`${p}.n2.w`), w(`${p}.n2.b`), at.normed);
      dense(at.normed, DIM, `${p}.fc1`, N, DIM, DIM * 4, at.mlp);
      k.gelu(at.mlp, N * DIM * 4);
      dense(at.mlp, DIM * 4, `${p}.fc2`, N, DIM * 4, DIM, at.normed);
      k.addScaled(at.x, at.normed, w(`${p}.g2`), N, DIM);
      const t = TAPS.indexOf(b);
      if (t >= 0) {
        k.norm(at.x + DIM * 4, N - 1, DIM, w('norm.w'), w('norm.b'), at.normed);
        dense(at.normed, DIM, `proj${t}`, N - 1, DIM, TAP_WIDTH[t], im.taps[t].at);
      }
    }

    const enlarge = (src, by, name, dst) => {
      const O = src.C;
      const M = O * by * by;
      const tmp = at.mlp;                                        // rows of k*k*C numbers, then laid out as pixels
      for (let y = 0; y < src.H; y++) {
        dense(src.at + y * src.W * O * 4, O, name, src.W, O, M, tmp);
        const from = new Float32Array(memory.buffer, tmp, src.W * M);
        const to = new Float32Array(memory.buffer, dst.at + y * by * dst.W * O * 4, by * dst.W * O);
        for (let x = 0; x < src.W; x++) for (let r = 0; r < by; r++) to.set(from.subarray(x * M + r * by * O, x * M + (r + 1) * by * O), (r * dst.W + x * by) * O);
      }
    };
    const conv = (src, name, O, dst, { stride = 1, pre = 0 } = {}) => k.conv(src.at, src.W, src.H, src.C, w(`${name}.w`), w(`${name}.b`) ?? 0, O, stride, pre, dst, at.line);
    const residual = (src, name) => {                            // src += conv(relu(conv(relu(src))))
      conv(src, `${name}.c1`, FEATURES, im.t, { pre: 1 });
      const t2 = im.out.at;
      k.conv(im.t, src.W, src.H, FEATURES, w(`${name}.c2.w`), w(`${name}.c2.b`), FEATURES, 1, 1, t2, at.line);
      k.addTo(src.at, t2, src.W * src.H * FEATURES);
    };
    enlarge(im.taps[0], 4, 'up0', im.big0);
    enlarge(im.taps[1], 2, 'up1', im.big1);
    conv(im.big0, 'rn1', FEATURES, im.l1.at);
    conv(im.big1, 'rn2', FEATURES, im.l2.at);
    conv(im.taps[2], 'rn3', FEATURES, im.l3.at);
    conv(im.taps[3], 'down3', DIM, im.small3.at, { stride: 2 });
    conv(im.small3, 'rn4', FEATURES, im.l4.at);
    residual(im.l4, 'f4.u2');
    let path = im.paths[3];
    dense(im.l4.at, FEATURES, 'f4.out', im.l4.W * im.l4.H, FEATURES, FEATURES, path.at);
    for (const [level, name, to] of [[im.l3, 'f3', im.paths[2]], [im.l2, 'f2', im.paths[1]], [im.l1, 'f1', im.paths[0]]]) {
      residual(level, `${name}.u1`);
      k.upsample(path.at, path.W, path.H, FEATURES, level.W, level.H, level.at, 1);
      residual(level, `${name}.u2`);
      dense(level.at, FEATURES, `${name}.out`, level.W * level.H, FEATURES, FEATURES, to.at);
      path = to;
    }
    k.upsample(path.at, path.W, path.H, FEATURES, im.out.W, im.out.H, im.out.at, 0);
    conv(im.out, 'out1', 32, im.fine.at);
    conv(im.fine, 'out2', 32, im.last.at);
    const n = this.outWidth * this.outHeight;
    const f = new Float32Array(memory.buffer, im.last.at, n * 32);
    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      let s = this.last.b[0];
      for (let c = 0; c < 32; c++) s += Math.max(0, f[i * 32 + c]) * this.last.w[c];
      out[i] = Math.max(0, s);
    }
    return out;
  }
}
