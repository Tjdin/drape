// The room, as a volume. Every depth map is blended into a grid of small cells that store the
// distance to the nearest surface; the mesh is then read back out of that grid. Averaging many
// imperfect depth maps this way gives one steady surface.
//
// World axes: y up, metres. Runs in a worker (see map-worker.js), but has no browser code in it.

export const N = 16;                                            // cells per chunk side
const NN = N * N;
const NNN = N * N * N;
const P = N + 2;                                                // padded block used for meshing
const PP = P * P;
const MAX_WEIGHT = 40;
const SEEN = 1.2;                                               // weight before a cell counts

const keyOf = (x, y, z) => (x + 512) * 1048576 + (y + 512) * 1024 + (z + 512);

export class Mapper {
  constructor({ voxel = 0.05 } = {}) {
    this.voxel = voxel;
    this.size = voxel * N;
    this.block = new Float32Array(P * PP);
    this.blockW = new Float32Array(P * PP);
    this.cell = new Int32Array(P * PP);
    this.reset();
  }

  reset() {
    this.chunks = new Map();
    this.dirty = new Set();
    this.balls = [];
    this.floor = null;
    this.quads = 0;
  }

  // ---- depth in ---------------------------------------------------------------------------------

  /**
   * Blend one depth map in.
   * @param f { z: Float32Array metres (0 = unknown), rgb: Uint8Array, w, h, fx, fy, cx, cy, R, t, time, trust }
   *          R, t take world points into the camera (x right, y down, z forward).
   */
  integrate(f) {
    const { z, rgb, w, h, fx, fy, cx, cy, R, t, time = 0, trust = 1 } = f;
    const { size, voxel } = this;
    const near = 0.25;
    const far = f.far ?? 5;
    const band = (d) => 0.09 + 0.045 * d;

    // Which chunks does this view's surface pass through?
    const touch = new Set();
    const ox = -(R[0] * t[0] + R[3] * t[1] + R[6] * t[2]);
    const oy = -(R[1] * t[0] + R[4] * t[1] + R[7] * t[2]);
    const oz = -(R[2] * t[0] + R[5] * t[1] + R[8] * t[2]);
    for (let v = 2; v < h; v += 4) for (let u = 2; u < w; u += 4) {
      const d = z[v * w + u];
      if (!(d > near && d < far)) continue;
      const a = (u - cx) / fx;
      const b = (v - cy) / fy;
      const dx = R[0] * a + R[3] * b + R[6];
      const dy = R[1] * a + R[4] * b + R[7];
      const dz = R[2] * a + R[5] * b + R[8];
      const e = band(d) + voxel;
      for (let s = -e; s <= e + 1e-6; s += e / 2) {
        const q = d + s;
        touch.add(keyOf(Math.floor((ox + dx * q) / size), Math.floor((oy + dy * q) / size), Math.floor((oz + dz * q) / size)));
      }
    }
    // Existing chunks between the camera and the surface get cleared where we can now see through them.
    for (const [key, c] of this.chunks) {
      if (touch.has(key)) continue;
      const X = (c.x + 0.5) * size;
      const Y = (c.y + 0.5) * size;
      const Z = (c.z + 0.5) * size;
      const qz = R[6] * X + R[7] * Y + R[8] * Z + t[2];
      if (qz < 0.1 || qz > far) continue;
      const u = Math.round((fx * (R[0] * X + R[1] * Y + R[2] * Z + t[0])) / qz + cx);
      const v = Math.round((fy * (R[3] * X + R[4] * Y + R[5] * Z + t[1])) / qz + cy);
      if (u < 0 || v < 0 || u >= w || v >= h) continue;
      if (z[v * w + u] > qz) touch.add(key);
    }

    for (const key of touch) {
      let c = this.chunks.get(key);
      if (!c) {
        if (this.chunks.size > 3000) continue;
        const x = Math.floor(key / 1048576) - 512;
        const y = (Math.floor(key / 1024) & 1023) - 512;
        const zc = (key & 1023) - 512;
        c = { key, x, y, z: zc, d: new Float32Array(NNN).fill(1), w: new Float32Array(NNN), c: new Uint8Array(NNN * 3), born: new Float32Array(NNN), hist: null, quads: 0 };
        this.chunks.set(key, c);
      }
      if (this.#blend(c, z, rgb, w, h, fx, fy, cx, cy, R, t, near, far, band, trust)) {
        c.time = time;
        // Neighbours share faces with this chunk.
        for (let a = -1; a <= 0; a++) for (let b = -1; b <= 0; b++) for (let e = -1; e <= 0; e++) this.dirty.add(keyOf(c.x + a, c.y + b, c.z + e));
        this.dirty.add(keyOf(c.x + 1, c.y, c.z)); this.dirty.add(keyOf(c.x, c.y + 1, c.z)); this.dirty.add(keyOf(c.x, c.y, c.z + 1));
      }
    }
    return touch.size;
  }

  #blend(c, z, rgb, w, h, fx, fy, cx, cy, R, t, near, far, band, trust) {
    const { voxel } = this;
    const { d: D, w: W, c: C } = c;
    const X0 = (c.x * N + 0.5) * voxel;
    const Y0 = (c.y * N + 0.5) * voxel;
    const Z0 = (c.z * N + 0.5) * voxel;
    let changed = false;
    for (let k = 0, i = 0; k < N; k++) {
      const Z = Z0 + k * voxel;
      for (let j = 0; j < N; j++) {
        const Y = Y0 + j * voxel;
        let px = R[0] * X0 + R[1] * Y + R[2] * Z + t[0];
        let py = R[3] * X0 + R[4] * Y + R[5] * Z + t[1];
        let pz = R[6] * X0 + R[7] * Y + R[8] * Z + t[2];
        for (let q = 0; q < N; q++, i++, px += R[0] * voxel, py += R[3] * voxel, pz += R[6] * voxel) {
          if (pz < near) continue;
          const u = (fx * px) / pz + cx + 0.5;
          const v = (fy * py) / pz + cy + 0.5;
          if (!(u >= 0 && v >= 0 && u < w && v < h)) continue;
          const o = (v | 0) * w + (u | 0);
          const depth = z[o];
          if (!(depth > near)) continue;
          const e = band(Math.min(depth, far));
          const s = depth - pz;
          if (s < -e) continue;
          if (depth > far && s < e) continue;
          const value = s > e ? 1 : s / e;
          // Near views are sharper than far ones; seeing straight through something counts for less.
          const wt = (trust * (value === 1 ? 0.5 : 1)) / (0.4 + 0.35 * pz * pz);
          const old = W[i];
          const sum = old + wt;
          D[i] = (D[i] * old + value * wt) / sum;
          W[i] = Math.min(MAX_WEIGHT, sum);
          changed = true;
          if (s < e * 0.6 && s > -e * 0.6) {
            const a = Math.min(1, wt / Math.min(sum, 6));
            const p = i * 3;
            const r = o * 3;
            C[p] += (rgb[r] - C[p]) * a;
            C[p + 1] += (rgb[r + 1] - C[p + 1]) * a;
            C[p + 2] += (rgb[r + 2] - C[p + 2]) * a;
          }
        }
      }
    }
    return changed;
  }

  // ---- mesh out -----------------------------------------------------------------------------------

  /** Rebuild the chunks that changed. At most `limit` per call, oldest changes first. */
  remesh(limit = 60, time = 0) {
    const out = [];
    for (const key of this.dirty) {
      if (out.length >= limit) break;
      this.dirty.delete(key);
      const c = this.chunks.get(key);
      if (c) out.push(this.#mesh(c, time));
    }
    return out;
  }

  /** Surface nets: one vertex per cell the surface crosses, one quad per grid edge it crosses. */
  #mesh(c, time) {
    const { block: B, blockW: BW, cell, voxel } = this;
    this.#gather(c);
    cell.fill(-1);
    const pos = [];
    const nor = [];
    const col = [];
    const age = [];
    const ox = (c.x * N - 0.5) * voxel;
    const oy = (c.y * N - 0.5) * voxel;
    const oz = (c.z * N - 0.5) * voxel;
    const near = this.near ??= new Array(8);
    for (let k = 0; k < P - 1; k++) for (let j = 0; j < P - 1; j++) for (let i = 0; i < P - 1; i++) {
      const o = k * PP + j * P + i;
      const v0 = B[o]; const v1 = B[o + 1]; const v2 = B[o + P]; const v3 = B[o + P + 1];
      const v4 = B[o + PP]; const v5 = B[o + PP + 1]; const v6 = B[o + PP + P]; const v7 = B[o + PP + P + 1];
      const inside = (v0 < 0) + (v1 < 0) + (v2 < 0) + (v3 < 0) + (v4 < 0) + (v5 < 0) + (v6 < 0) + (v7 < 0);
      if (inside === 0 || inside === 8) continue;
      if (BW[o] < SEEN || BW[o + 1] < SEEN || BW[o + P] < SEEN || BW[o + P + 1] < SEEN || BW[o + PP] < SEEN || BW[o + PP + 1] < SEEN || BW[o + PP + P] < SEEN || BW[o + PP + P + 1] < SEEN) continue;
      let x = 0; let y = 0; let z = 0; let n = 0;
      const cut = (a, b, ax, ay, az, bx, by, bz) => {
        if ((a < 0) === (b < 0)) return;
        const f = a / (a - b);
        x += ax + (bx - ax) * f; y += ay + (by - ay) * f; z += az + (bz - az) * f; n++;
      };
      cut(v0, v1, 0, 0, 0, 1, 0, 0); cut(v2, v3, 0, 1, 0, 1, 1, 0); cut(v4, v5, 0, 0, 1, 1, 0, 1); cut(v6, v7, 0, 1, 1, 1, 1, 1);
      cut(v0, v2, 0, 0, 0, 0, 1, 0); cut(v1, v3, 1, 0, 0, 1, 1, 0); cut(v4, v6, 0, 0, 1, 0, 1, 1); cut(v5, v7, 1, 0, 1, 1, 1, 1);
      cut(v0, v4, 0, 0, 0, 0, 0, 1); cut(v1, v5, 1, 0, 0, 1, 0, 1); cut(v2, v6, 0, 1, 0, 0, 1, 1); cut(v3, v7, 1, 1, 0, 1, 1, 1);
      cell[o] = pos.length / 3;
      pos.push(ox + (i + x / n) * voxel, oy + (j + y / n) * voxel, oz + (k + z / n) * voxel);
      const gx = v1 + v3 + v5 + v7 - v0 - v2 - v4 - v6;
      const gy = v2 + v3 + v6 + v7 - v0 - v1 - v4 - v5;
      const gz = v4 + v5 + v6 + v7 - v0 - v1 - v2 - v3;
      const l = 1 / (Math.hypot(gx, gy, gz) + 1e-9);
      nor.push(gx * l, gy * l, gz * l);
      // colour and age live on the cell nearest the vertex, inside this chunk or next door
      const ci = Math.min(N, Math.max(1, i + Math.round(x / n))) - 1;
      const cj = Math.min(N, Math.max(1, j + Math.round(y / n))) - 1;
      const ck = Math.min(N, Math.max(1, k + Math.round(z / n))) - 1;
      const q = ck * NN + cj * N + ci;
      if (!c.born[q]) c.born[q] = time || 1e-3;
      col.push(c.c[q * 3], c.c[q * 3 + 1], c.c[q * 3 + 2]);
      age.push(c.born[q]);
    }
    const quads = [];
    const face = (a, b, d, e, flip) => {
      if (a < 0 || b < 0 || d < 0 || e < 0) return;
      if (flip) quads.push(a, e, d, b); else quads.push(a, b, d, e);
    };
    for (let k = 1; k <= N; k++) for (let j = 1; j <= N; j++) for (let i = 1; i <= N; i++) {
      const o = k * PP + j * P + i;
      const a = B[o] < 0;
      if ((B[o + 1] < 0) !== a) face(cell[o - P - PP], cell[o - PP], cell[o], cell[o - P], !a);
      if ((B[o + P] < 0) !== a) face(cell[o - 1 - PP], cell[o - 1], cell[o], cell[o - PP], !a);
      if ((B[o + PP] < 0) !== a) face(cell[o - 1 - P], cell[o - P], cell[o], cell[o - 1], !a);
    }
    const count = quads.length;                                  // four corners per quad
    const position = new Float32Array(count * 3);
    const normal = new Int8Array(count * 4);
    const color = new Uint8Array(count * 4);
    const born = new Float32Array(count);
    const hist = new Map();
    for (let q = 0; q < count; q++) {
      const v = quads[q];
      position[q * 3] = pos[v * 3]; position[q * 3 + 1] = pos[v * 3 + 1]; position[q * 3 + 2] = pos[v * 3 + 2];
      normal[q * 4] = nor[v * 3] * 127; normal[q * 4 + 1] = nor[v * 3 + 1] * 127; normal[q * 4 + 2] = nor[v * 3 + 2] * 127;
      color[q * 4] = col[v * 3]; color[q * 4 + 1] = col[v * 3 + 1]; color[q * 4 + 2] = col[v * 3 + 2]; color[q * 4 + 3] = 255;
      born[q] = age[v];
      if (nor[v * 3 + 1] > 0.94) { const y = Math.round(pos[v * 3 + 1] / 0.04); hist.set(y, (hist.get(y) ?? 0) + 1); }
    }
    this.quads += count / 4 - c.quads;
    c.quads = count / 4;
    c.hist = hist;
    return { key: c.key, position, normal, color, born, quads: count / 4, center: [(c.x + 0.5) * this.size, (c.y + 0.5) * this.size, (c.z + 0.5) * this.size] };
  }

  /** Copy a chunk plus a one-cell border into the padded block. */
  #gather(c) {
    const { block: B, blockW: BW } = this;
    B.fill(1); BW.fill(0);
    for (let dz = -1; dz <= 1; dz++) for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
      const q = dx || dy || dz ? this.chunks.get(keyOf(c.x + dx, c.y + dy, c.z + dz)) : c;
      if (!q) continue;
      const x0 = dx < 0 ? N - 1 : 0; const x1 = dx > 0 ? 1 : N;
      const y0 = dy < 0 ? N - 1 : 0; const y1 = dy > 0 ? 1 : N;
      const z0 = dz < 0 ? N - 1 : 0; const z1 = dz > 0 ? 1 : N;
      for (let z = z0; z < z1; z++) for (let y = y0; y < y1; y++) {
        let s = z * NN + y * N + x0;
        let o = (z + 1 + dz * N) * PP + (y + 1 + dy * N) * P + x0 + 1 + dx * N;
        for (let x = x0; x < x1; x++, s++, o++) { B[o] = q.d[s]; BW[o] = q.w[s]; }
      }
    }
  }

  // ---- asking the volume questions --------------------------------------------------------------------

  /** Signed distance at a point, in units of the blending band (positive = open air). null = never seen. */
  sample(x, y, z) {
    const { voxel } = this;
    const gx = x / voxel - 0.5;
    const gy = y / voxel - 0.5;
    const gz = z / voxel - 0.5;
    const ix = Math.floor(gx);
    const iy = Math.floor(gy);
    const iz = Math.floor(gz);
    const fx = gx - ix;
    const fy = gy - iy;
    const fz = gz - iz;
    let s = 0;
    let total = 0;
    for (let k = 0; k < 2; k++) for (let j = 0; j < 2; j++) for (let i = 0; i < 2; i++) {
      const a = ix + i; const b = iy + j; const e = iz + k;
      const c = this.#chunkAt(a >> 4, b >> 4, e >> 4);
      if (!c) continue;
      const q = (e & 15) * NN + (b & 15) * N + (a & 15);
      if (c.w[q] < SEEN) continue;
      const w = (i ? fx : 1 - fx) * (j ? fy : 1 - fy) * (k ? fz : 1 - fz);
      s += w * c.d[q];
      total += w;
    }
    return total > 0.5 ? s / total : null;
  }

  #chunkAt(x, y, z) {
    if (this.lastChunk && this.lx === x && this.ly === y && this.lz === z && this.chunks.has(this.lastChunk.key)) return this.lastChunk;
    const c = this.chunks.get(keyOf(x, y, z));
    if (c) { this.lastChunk = c; this.lx = x; this.ly = y; this.lz = z; }
    return c;
  }

  gradient(x, y, z, r = this.voxel) {
    const v = (a, b, c) => this.sample(a, b, c);
    const c = v(x, y, z) ?? 0;
    const g = [
      (v(x + r, y, z) ?? c) - (v(x - r, y, z) ?? c),
      (v(x, y + r, z) ?? c) - (v(x, y - r, z) ?? c),
      (v(x, y, z + r) ?? c) - (v(x, y, z - r) ?? c),
    ];
    const l = Math.hypot(...g);
    return l > 1e-6 ? g.map((q) => q / l) : [0, 1, 0];
  }

  /** First surface along a ray: { point, normal, distance } or null. */
  raycast(o, d, far = 8, start = 0.15) {
    const step = this.voxel * 0.6;
    let before = null;
    for (let s = start; s < far; s += step) {
      const v = this.sample(o[0] + d[0] * s, o[1] + d[1] * s, o[2] + d[2] * s);
      if (v !== null && before !== null && before > 0 && v <= 0) {
        const q = s - step * (v / (v - before));
        const point = [o[0] + d[0] * q, o[1] + d[1] * q, o[2] + d[2] * q];
        return { point, normal: this.gradient(...point, this.voxel * 1.6), distance: q };
      }
      before = v;
    }
    return null;
  }

  /**
   * Where would something stand if you put it here? Looks at a hand-sized patch around the hit so
   * one bumpy cell doesn't tip it over, then snaps nearly level to level and nearly upright to upright.
   */
  surface(o, d, far = 8) {
    const hit = this.raycast(o, d, far);
    if (!hit) return null;
    const n = hit.normal;
    const a = Math.abs(n[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    const u = unit(cross(a, n));
    const v = cross(n, u);
    const pts = [hit.point];
    for (let k = 0; k < 16; k++) {
      const q = (k * Math.PI) / 8;
      const r = k & 1 ? 0.07 : 0.14;
      const c = Math.cos(q) * r;
      const s = Math.sin(q) * r;
      const from = [0, 1, 2].map((i) => hit.point[i] + u[i] * c + v[i] * s + n[i] * 0.12);
      const h = this.raycast(from, n.map((x) => -x), 0.26, 0);
      if (h) pts.push(h.point);
    }
    let normal = n;
    if (pts.length >= 7) normal = planeNormal(pts, n) ?? n;
    let kind = 'slope';
    if (normal[1] > 0.88) { kind = 'level'; normal = [0, 1, 0]; } else if (normal[1] < -0.88) { kind = 'ceiling'; normal = [0, -1, 0]; } else if (Math.abs(normal[1]) < 0.36) {
      kind = 'wall';
      normal = unit([normal[0], 0, normal[2]]);
    }
    // Middle of the patch along the normal, at the exact spot that was tapped.
    const along = pts.map((p) => p[0] * normal[0] + p[1] * normal[1] + p[2] * normal[2]).sort((x, y) => x - y);
    const level = along[along.length >> 1];
    const here = hit.point[0] * normal[0] + hit.point[1] * normal[1] + hit.point[2] * normal[2];
    const point = hit.point.map((p, i) => p + normal[i] * (level - here));
    return { point, normal, kind, distance: hit.distance };
  }

  /** Height of the lowest large level surface, or null. */
  findFloor() {
    const all = new Map();
    let total = 0;
    for (const c of this.chunks.values()) if (c.hist) for (const [y, n] of c.hist) { all.set(y, (all.get(y) ?? 0) + n); total += n; }
    if (total < 400) return this.floor;
    const levels = [...all.keys()].sort((a, b) => a - b);
    let best = 0;
    const mass = (y) => (all.get(y - 1) ?? 0) + (all.get(y) ?? 0) + (all.get(y + 1) ?? 0);
    for (const y of levels) best = Math.max(best, mass(y));
    for (const y of levels) {
      if (mass(y) < best * 0.3) continue;
      let peak = y;
      while (mass(peak + 1) > mass(peak)) peak++;
      this.floor = peak * 0.04;
      break;
    }
    return this.floor;
  }

  // ---- balls ------------------------------------------------------------------------------------------------

  addBall(ball) { this.balls.push({ spin: [0, 0, 0, 1], rest: 0, ...ball }); if (this.balls.length > 24) this.balls.shift(); }

  /** Move the balls and bounce them off the scanned surface. */
  stepBalls(dt) {
    const steps = Math.min(12, Math.max(1, Math.ceil(dt / 0.008)));
    const h = Math.min(dt, 0.1) / steps;
    for (let s = 0; s < steps; s++) {
      for (const b of this.balls) {
        if (b.rest > 40) continue;
        b.v[1] -= 9.81 * h;
        for (let i = 0; i < 3; i++) b.p[i] += b.v[i] * h;
        let touching = false;
        const probe = this.#push(b.p, b.r);
        if (probe) {
          touching = true;
          const { n, depth } = probe;
          for (let i = 0; i < 3; i++) b.p[i] += n[i] * depth;
          this.#bounce(b, n, h);
        } else if (this.floor !== null && b.p[1] < this.floor + b.r && this.sample(b.p[0], this.floor, b.p[2]) === null) {
          // Beyond what has been scanned, assume the floor carries on.
          touching = true;
          b.p[1] = this.floor + b.r;
          this.#bounce(b, [0, 1, 0], h);
        }
        const speed = Math.hypot(...b.v);
        b.rest = touching && speed < 0.09 ? b.rest + 1 : 0;
        const w = speed / b.r;
        if (w > 0.01) {
          // roll about the axis across the direction of travel
          const ax = b.v[2] / speed; const az = -b.v[0] / speed;
          const q = (w * h) / 2; const sn = Math.sin(q); const cs = Math.cos(q);
          const [x, y, z, k] = b.spin;
          const X = ax * sn; const Z = az * sn;
          b.spin = [cs * x + X * k - Z * y, cs * y + Z * x - X * z, cs * z + Z * k + X * y, cs * k - X * x - Z * z];
          const l = Math.hypot(...b.spin);
          b.spin = b.spin.map((v) => v / l);
        }
      }
      for (let i = 0; i < this.balls.length; i++) for (let j = i + 1; j < this.balls.length; j++) {
        const a = this.balls[i]; const b = this.balls[j];
        const d = [b.p[0] - a.p[0], b.p[1] - a.p[1], b.p[2] - a.p[2]];
        const l = Math.hypot(...d);
        const gap = a.r + b.r - l;
        if (gap <= 0 || l < 1e-5) continue;
        const n = d.map((v) => v / l);
        const rel = (b.v[0] - a.v[0]) * n[0] + (b.v[1] - a.v[1]) * n[1] + (b.v[2] - a.v[2]) * n[2];
        for (let k = 0; k < 3; k++) {
          a.p[k] -= n[k] * gap * 0.5; b.p[k] += n[k] * gap * 0.5;
          if (rel < 0) { a.v[k] += n[k] * rel * 0.8; b.v[k] -= n[k] * rel * 0.8; }
        }
        if (gap > 0.002) { a.rest = 0; b.rest = 0; }
      }
      this.balls = this.balls.filter((b) => b.p[1] > (this.floor ?? -3) - 3);
    }
    const out = new Float32Array(this.balls.length * 8);
    this.balls.forEach((b, i) => out.set([b.id, ...b.p, ...b.spin], i * 8));
    return out;
  }

  /** How far a ball at p is into the surface: { n, depth } or null. */
  #push(p, r) {
    const n = this.gradient(p[0], p[1], p[2], this.voxel * 1.3);
    // Walk from the ball's centre toward the surface.
    let before = this.sample(p[0], p[1], p[2]);
    if (before === null) return null;
    if (before <= 0) return { n, depth: r + this.voxel };
    const step = r / 4;
    for (let s = step; s <= r + 1e-6; s += step) {
      const v = this.sample(p[0] - n[0] * s, p[1] - n[1] * s, p[2] - n[2] * s);
      if (v === null) return null;
      if (v <= 0) return { n, depth: r - (s - step * (v / (v - before))) };
      before = v;
    }
    return null;
  }

  #bounce(b, n, h) {
    const into = b.v[0] * n[0] + b.v[1] * n[1] + b.v[2] * n[2];
    if (into >= 0) return;
    const lively = into < -0.35 ? b.bounce ?? 0.62 : 0;
    const grip = Math.max(0, 1 - 1.6 * h);
    for (let i = 0; i < 3; i++) b.v[i] = (b.v[i] - n[i] * into) * grip - n[i] * into * lively;
  }
}

const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const unit = (a) => { const l = Math.hypot(...a) || 1; return a.map((v) => v / l); };

/** Normal of the best-fitting plane, on the same side as `hint`. */
function planeNormal(pts, hint) {
  const c = [0, 1, 2].map((i) => pts.reduce((s, p) => s + p[i], 0) / pts.length);
  const C = [0, 0, 0, 0, 0, 0];
  for (const p of pts) {
    const x = p[0] - c[0]; const y = p[1] - c[1]; const z = p[2] - c[2];
    C[0] += x * x; C[1] += x * y; C[2] += x * z; C[3] += y * y; C[4] += y * z; C[5] += z * z;
  }
  const dets = [C[3] * C[5] - C[4] * C[4], C[0] * C[5] - C[2] * C[2], C[0] * C[3] - C[1] * C[1]];
  const m = Math.max(...dets);
  if (!(m > 1e-12)) return null;
  let n;
  if (m === dets[0]) n = [m, C[2] * C[4] - C[1] * C[5], C[1] * C[4] - C[2] * C[3]];
  else if (m === dets[1]) n = [C[2] * C[4] - C[1] * C[5], m, C[1] * C[2] - C[4] * C[0]];
  else n = [C[1] * C[4] - C[2] * C[3], C[1] * C[2] - C[4] * C[0], m];
  n = unit(n);
  const s = n[0] * hint[0] + n[1] * hint[1] + n[2] * hint[2] < 0 ? -1 : 1;
  return n.map((v) => v * s);
}
