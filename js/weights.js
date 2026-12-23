// Reads the packed model file made by tools/pack_weights.py.

export function parseWeights(buffer) {
  const head = new DataView(buffer);
  const magic = String.fromCharCode(...new Uint8Array(buffer, 0, 4));
  if (magic !== 'DRP1') throw new Error('Model file is damaged');
  const headerLength = head.getUint32(4, true);
  const base = 12 + headerLength;
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 12, headerLength)));
  const byName = new Map();
  for (const t of header.tensors) {
    const count = t.s.reduce((a, b) => a * b, 1);
    const rows = t.s[0];
    byName.set(t.n, {
      name: t.n, kind: t.t, shape: t.s, count, rows, cols: count / rows,
      data: t.t === 'q8' ? new Int8Array(buffer, base + t.o, count)
        : t.t === 'f16' ? new Uint16Array(buffer, base + t.o, count)
          : new Float32Array(buffer, base + t.o, count),
      scale: t.t === 'q8' ? new Float32Array(buffer, base + t.so, rows) : null,
    });
  }
  return {
    get(name) {
      const t = byName.get(name);
      if (!t) throw new Error(`Model file has no "${name}"`);
      return t;
    },
    has: (name) => byName.has(name),
  };
}

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/** One float32 to the bits of a half float, rounding to nearest. */
export function toHalf(value) {
  f32[0] = value;
  const x = u32[0];
  const sign = (x >>> 16) & 0x8000;
  let mantissa = x & 0x7fffff;
  const exponent = (x >>> 23) & 0xff;
  if (exponent === 0xff) return sign | 0x7c00 | (mantissa ? 0x200 : 0);
  let e = exponent - 112;
  if (e >= 31) return sign | 0x7c00;
  if (e <= 0) {
    if (e < -10) return sign;
    mantissa |= 0x800000;
    const shift = 14 - e;
    return sign | ((mantissa + (1 << (shift - 1))) >>> shift);
  }
  const h = (e << 10) | (mantissa >>> 13);
  return sign | (h + ((mantissa >>> 12) & 1));
}

export function fromHalf(h) {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 31;
  const m = h & 1023;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

/** Expand a tensor to float32. */
export function expandF32(t) {
  if (t.kind === 'f32') return t.data;
  const out = new Float32Array(t.count);
  if (t.kind === 'f16') {
    for (let i = 0; i < t.count; i++) out[i] = fromHalf(t.data[i]);
  } else {
    const { rows, cols, data, scale } = t;
    for (let r = 0, i = 0; r < rows; r++) {
      const s = scale[r];
      for (let c = 0; c < cols; c++, i++) out[i] = data[i] * s;
    }
  }
  return out;
}

/** Expand a tensor to half-float bits. */
export function expandF16(t) {
  if (t.kind === 'f16') return t.data;
  const out = new Uint16Array(t.count);
  if (t.kind === 'f32') {
    for (let i = 0; i < t.count; i++) out[i] = toHalf(t.data[i]);
  } else {
    const { rows, cols, data, scale } = t;
    const table = new Uint16Array(256);
    for (let r = 0, i = 0; r < rows; r++) {
      const s = scale[r];
      table[0] = 0;
      for (let q = 1; q < 128; q++) {
        const h = toHalf(q * s);
        table[q] = h;
        table[256 - q] = h | 0x8000;
      }
      for (let c = 0; c < cols; c++, i++) out[i] = table[data[i] & 255];
    }
  }
  return out;
}

/** The position grid the model was trained with (37 x 37), resized to this app's patch grid. */
export function resizePositions(positions, dim, gw, gh) {
  const n = 37;
  const cubic = (t) => {
    const A = -0.75;
    const w = [0, 0, 0, 0];
    const d = [1 + t, t, 1 - t, 2 - t];
    for (let i = 0; i < 4; i++) {
      const x = d[i];
      w[i] = x <= 1 ? (A + 2) * x * x * x - (A + 3) * x * x + 1 : A * x * x * x - 5 * A * x * x + 8 * A * x - 4 * A;
    }
    return w;
  };
  const axis = (out) => Array.from({ length: out }, (_, i) => {
    const s = ((i + 0.5) * n) / out - 0.5;
    const f = Math.floor(s);
    return { w: cubic(s - f), i: [-1, 0, 1, 2].map((k) => Math.min(n - 1, Math.max(0, f + k))) };
  });
  const X = axis(gw);
  const Y = axis(gh);
  const out = new Float32Array(gw * gh * dim);
  for (let y = 0; y < gh; y++) {
    for (let x = 0; x < gw; x++) {
      const o = (y * gw + x) * dim;
      for (let a = 0; a < 4; a++) {
        for (let b = 0; b < 4; b++) {
          const w = Y[y].w[a] * X[x].w[b];
          const p = (Y[y].i[a] * n + X[x].i[b]) * dim;
          for (let c = 0; c < dim; c++) out[o + c] += w * positions[p + c];
        }
      }
    }
  }
  return out;
}
