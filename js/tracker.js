// Six-degree-of-freedom camera tracking for the browser.
//
// The depth network supplies a rough 3D position for every corner it can see. Each new video
// frame is matched against those corners, the camera pose is solved from the matches, and the
// corners' depths are refined as the camera moves (bundle adjustment over recent keyframes).
//
// Camera axes: x right, y down, z forward. A pose is world-to-camera: Xc = R * Xw + t.

import { cholesky, solveBundle } from './bundle.js';

export const LEVELS = 4;
const PATCH = 10;
const HALF = (PATCH - 1) / 2;
const WINDOW = 7;                 // keyframes refined together
const PIXEL = 0.7;                // how well a patch match pins down a position
const LEVEL_ERROR = [1, 1.7, 3.5, 7];
const SHAPE = 0.05;               // how far the network's relative depth is trusted

// ---- small matrix helpers (row-major 3x3) -------------------------------------------------------

export const mul3 = (a, b, o = new Float64Array(9)) => {
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
  return o;
};
export const transpose3 = (a) => Float64Array.of(a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]);
export const mulV = (m, x, y, z) => [m[0] * x + m[1] * y + m[2] * z, m[3] * x + m[4] * y + m[5] * z, m[6] * x + m[7] * y + m[8] * z];

export function expSO3(x, y, z) {
  const a2 = x * x + y * y + z * z;
  const a = Math.sqrt(a2);
  const s = a < 1e-6 ? 1 - a2 / 6 : Math.sin(a) / a;
  const c = a < 1e-6 ? 0.5 - a2 / 24 : (1 - Math.cos(a)) / a2;
  return Float64Array.of(
    1 - c * (y * y + z * z), c * x * y - s * z, c * x * z + s * y,
    c * x * y + s * z, 1 - c * (x * x + z * z), c * y * z - s * x,
    c * x * z - s * y, c * y * z + s * x, 1 - c * (x * x + y * y),
  );
}

export function logSO3(R) {
  const c = Math.min(1, Math.max(-1, (R[0] + R[4] + R[8] - 1) / 2));
  const a = Math.acos(c);
  const k = a < 1e-5 ? 0.5 : a / (2 * Math.sin(a));
  return [k * (R[7] - R[5]), k * (R[2] - R[6]), k * (R[3] - R[1])];
}

function orthonormalize(R) {
  let n = Math.hypot(R[0], R[1], R[2]);
  R[0] /= n; R[1] /= n; R[2] /= n;
  const d = R[0] * R[3] + R[1] * R[4] + R[2] * R[5];
  R[3] -= d * R[0]; R[4] -= d * R[1]; R[5] -= d * R[2];
  n = Math.hypot(R[3], R[4], R[5]);
  R[3] /= n; R[4] /= n; R[5] /= n;
  R[6] = R[1] * R[5] - R[2] * R[4]; R[7] = R[2] * R[3] - R[0] * R[5]; R[8] = R[0] * R[4] - R[1] * R[3];
  return R;
}

/** Distance between where a point was found and where the pose says it is. Edges: sideways only. */
const residual = (p) => (p.edge ? Math.abs(p.nu * (p.mu - p.pu) + p.nv * (p.mv - p.pv)) : Math.hypot(p.mu - p.pu, p.mv - p.pv));

/** How uncertain the camera position is (metres), from the lower triangle of the 6x6 information matrix. */
function positionError(H) {
  const A = Float64Array.from(H);
  for (let i = 0; i < 6; i++) A[i * 7] += 1;
  let v = 0;
  for (let k = 0; k < 3; k++) {
    const b = new Float64Array(6);
    b[k] = 1;
    if (!cholesky(A.slice(), b, 6)) return Infinity;
    v += b[k];
  }
  return Math.sqrt(v);
}

function weightedMedian(values, weights) {
  const order = values.map((_, i) => i).sort((i, j) => values[i] - values[j]);
  let half = 0;
  for (const w of weights) half += w / 2;
  for (const i of order) { half -= weights[i]; if (half <= 0) return values[i]; }
  return values[order[order.length - 1]];
}

/** Relative uncertainty of a keyframe's depth scale, from its prior on (a, b). */
function scaleError(k) {
  const [A, B, C] = k.info;
  const det = A * C - B * B;
  if (!(det > 0)) return 0.3;
  const v = (C * k.mid * k.mid - 2 * B * k.mid + A) / det;
  return Math.min(0.3, Math.max(0.015, Math.sqrt(v) / k.typical));
}

const clonePose = (p) => ({ R: Float64Array.from(p.R), t: Float64Array.from(p.t) });
export const poseCenter = (p) => [
  -(p.R[0] * p.t[0] + p.R[3] * p.t[1] + p.R[6] * p.t[2]),
  -(p.R[1] * p.t[0] + p.R[4] * p.t[1] + p.R[7] * p.t[2]),
  -(p.R[2] * p.t[0] + p.R[5] * p.t[1] + p.R[8] * p.t[2]),
];
const setCenter = (p, c) => {
  const v = mulV(p.R, c[0], c[1], c[2]);
  p.t[0] = -v[0]; p.t[1] = -v[1]; p.t[2] = -v[2];
};

/** Left-multiply a pose by the small motion (v, w). */
function nudge(p, v0, v1, v2, w0, w1, w2) {
  const E = expSO3(w0, w1, w2);
  const R = mul3(E, p.R);
  const t = mulV(E, p.t[0], p.t[1], p.t[2]);
  p.R.set(orthonormalize(R));
  p.t[0] = t[0] + v0; p.t[1] = t[1] + v1; p.t[2] = t[2] + v2;
}

// ---- images ---------------------------------------------------------------------------------------

export function buildPyramid(gray, w, h) {
  const levels = [{ d: gray, w, h }];
  for (let l = 1; l < LEVELS; l++) {
    const s = levels[l - 1];
    const W = s.w >> 1;
    const H = s.h >> 1;
    const d = new Uint8Array(W * H);
    const a = s.d;
    for (let y = 0, o = 0; y < H; y++) {
      let i = y * 2 * s.w;
      for (let x = 0; x < W; x++, i += 2) d[o++] = (a[i] + a[i + 1] + a[i + s.w] + a[i + s.w + 1] + 2) >> 2;
    }
    levels.push({ d, w: W, h: H });
  }
  return levels;
}

/** The smallest level, blurred, as floats with gradients. Used to guess rotation between frames. */
function thumbnail(level) {
  const { d, w, h } = level;
  const b = new Float32Array(w * h);
  for (let y = 0; y < h; y++) {
    const u = y ? -w : 0;
    const v = y < h - 1 ? w : 0;
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const l = x ? -1 : 0;
      const r = x < w - 1 ? 1 : 0;
      b[i] = (4 * d[i] + 2 * (d[i + l] + d[i + r] + d[i + u] + d[i + v]) + d[i + u + l] + d[i + u + r] + d[i + v + l] + d[i + v + r]) / 16;
    }
  }
  const gx = new Float32Array(w * h);
  const gy = new Float32Array(w * h);
  let mean = 0;
  for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
    const i = y * w + x;
    gx[i] = (b[i + 1] - b[i - 1]) / 2;
    gy[i] = (b[i + w] - b[i - w]) / 2;
  }
  for (let i = 0; i < b.length; i++) mean += b[i];
  mean /= b.length;
  let contrast = 0;
  for (let i = 0; i < b.length; i++) contrast += Math.abs(b[i] - mean);
  return { b, gx, gy, w, h, mean, contrast: contrast / b.length };
}

// ---- the tracker ------------------------------------------------------------------------------------

export class Tracker {
  /** @param lensError how far off fx might be (0.08 = 8%). 0 keeps it as given. */
  constructor({ width, height, fx, fy = fx, cx = width / 2 - 0.5, cy = height / 2 - 0.5, lensError = 0 }) {
    this.w = width; this.h = height;
    this.fx = fx; this.fy = fy; this.cx = cx; this.cy = cy;
    this.lens = { start: fx, info: lensError ? 1 / (lensError * lensError) : 0, mean: 0 };
    this.tpl = new Float32Array((PATCH + 2) * (PATCH + 2));
    this.gx = new Float32Array(PATCH * PATCH);
    this.gy = new Float32Array(PATCH * PATCH);
    this.tz = new Float32Array(PATCH * PATCH);
    this.img = new Float32Array(PATCH * PATCH);
    this.reset();
  }

  reset() {
    this.points = [];
    this.keyframes = [];
    this.anchors = [];
    this.reference = null;
    this.carry = null;                  // set to { a, b, align, center } to continue an earlier map
    this.era = (this.era ?? 0) + 1;
    this.refining = false;
    this.refineAgain = false;
    this.nextId = 1;
    this.frameId = 0;
    this.pose = { R: Float64Array.of(1, 0, 0, 0, -1, 0, 0, 0, -1), t: new Float64Array(3) };
    this.velocity = [0, 0, 0];
    this.state = 'waiting';             // waiting -> tracking <-> lost
    this.weak = 0;
    this.quality = 0;
    this.affine = null;                 // last good inverse depth = a * network + b
    this.last = null;
    this.stats = { tried: 0, found: 0, inliers: 0, error: 0, ms: 0, ba: 0 };
  }

  // ---- per frame --------------------------------------------------------------------------------

  /**
   * @param gray   Uint8Array of width*height. The tracker keeps it, so pass a fresh one each time.
   * @param time   seconds
   * @param imu    optional camera-to-world rotation from the motion sensors (any fixed world)
   */
  process(gray, time, imu = null) {
    const started = performance.now();
    this.frameId++;
    const pyramid = buildPyramid(gray, this.w, this.h);
    const frame = { id: this.frameId, time, pyramid, thumb: thumbnail(pyramid[LEVELS - 1]), imu, obs: [], pose: null };
    const dt = this.last ? Math.min(0.2, Math.max(0.001, time - this.last.time)) : 0.033;

    if (this.state === 'waiting') {
      if (imu && this.carry) {
        // Same place, camera turned on its side: orientation from the sensors, position from before.
        this.pose.R.set(orthonormalize(transpose3(mul3(this.carry.align, imu))));
        setCenter(this.pose, this.carry.center);
      } else if (imu) this.#levelWith(imu);
      frame.pose = clonePose(this.pose);
      this.last = frame;
      this.stats.ms = performance.now() - started;
      return this.state;
    }

    const before = clonePose(this.pose);
    if (this.state === 'lost') {
      if (!this.#relocalize(frame)) {
        // Keep turning with the sensors so the view stays roughly right while we search.
        const turn = this.#turnSince(this.last, frame);
        const c = poseCenter(this.pose);
        this.pose.R.set(orthonormalize(mul3(turn, this.pose.R)));
        setCenter(this.pose, c);
        frame.pose = clonePose(this.pose);
        this.last = frame;
        this.stats.ms = performance.now() - started;
        return this.state;
      }
      this.velocity = [0, 0, 0];
    } else {
      const c = poseCenter(this.pose);
      const turn = this.#turnSince(this.last, frame);
      this.pose.R.set(orthonormalize(mul3(turn, this.pose.R)));
      setCenter(this.pose, [c[0] + this.velocity[0] * dt * 0.8, c[1] + this.velocity[1] * dt * 0.8, c[2] + this.velocity[2] * dt * 0.8]);
    }

    const start = clonePose(this.pose);
    this.guessInfo = null;
    let result = this.#matchAndSolve(frame);
    const attempt = (prepare, wide) => {
      const first = { result, pose: clonePose(this.pose), obs: frame.obs, doubt: this.poseError };
      frame.obs = [];
      prepare();
      result = this.#matchAndSolve(frame, wide);
      this.guessInfo = null;
      if (result.inliers >= first.result.inliers * 1.1) return;
      ({ result } = first);
      this.pose = first.pose; frame.obs = first.obs; this.poseError = first.doubt;
    };
    if (result.inliers < 60 || result.inliers < result.tried * 0.4) {
      attempt(() => { this.pose = clonePose(start); this.#alignImage(frame); }, false);
    }
    if (result.inliers < 14 || result.inliers < result.tried * 0.2) {
      // The motion guess may have been the problem: retry from the last pose with only the turn.
      attempt(() => {
        this.pose = clonePose(before);
        this.pose.R.set(orthonormalize(mul3(this.#turnSince(this.last, frame), before.R)));
        setCenter(this.pose, poseCenter(before));
      }, true);
    }

    // A picture that has nothing to do with the last one (the camera was interrupted, or hung for a
    // moment), or a few chance matches that keep each other alive: see whether an earlier view
    // explains this picture much better. If the view jumped and nothing does, we are lost.
    const share = result.inliers / Math.max(1, result.tried);
    const jumped = this.leftover > 14 && share < 0.5;
    if (jumped || (share < 0.3 && this.keyframes.length > 1 && this.frameId > (this.doubted ?? 0) + 8)) {
      this.doubted = this.frameId;
      const keep = { pose: clonePose(this.pose), obs: frame.obs, doubt: this.poseError };
      if (this.#relocalize(frame, result.inliers * 1.6)) {
        result = this.#matchAndSolve(frame, true);
        this.velocity = [0, 0, 0];
        before.R.set(this.pose.R); before.t.set(this.pose.t);
      } else {
        this.pose = keep.pose; frame.obs = keep.obs; this.poseError = keep.doubt;
        if (jumped && share < 0.35) { result = { ...result, inliers: 0 }; this.weak = 6; }
      }
    }

    const good = result.inliers >= 12 && result.inliers >= result.tried * 0.16;
    this.weak = good ? Math.max(0, this.weak - 1) : this.weak + 1;
    this.quality = result.tried ? result.inliers / result.tried : 0;
    if (!good && result.inliers < 8) {
      // Too little to trust a position: hold it, keep the rotation guess.
      this.pose.R.set(orthonormalize(mul3(this.#turnSince(this.last, frame), before.R)));
      setCenter(this.pose, poseCenter(before));
      this.velocity = this.velocity.map((v) => v * 0.5);
      frame.obs = [];
    } else {
      const c0 = poseCenter(before);
      const c1 = poseCenter(this.pose);
      for (let i = 0; i < 3; i++) this.velocity[i] = 0.5 * this.velocity[i] + 0.5 * (c1[i] - c0[i]) / dt;
    }
    // Only views we are sure about may add to the map.
    let confirmed = 0;
    for (const o of frame.obs) if (o.p.lever < 0.5) confirmed++;
    // Just found our way back? Then be surer than usual.
    const enough = this.frameId < (this.foundAt ?? -99) + 45 ? 0.45 : 0.1;
    frame.solid = result.inliers >= 16 && this.quality > enough || (this.keyframes.length < 4 && enough < 0.2);
    frame.confirmed = confirmed;
    this.state = this.weak > 6 ? 'lost' : 'tracking';
    if (this.state === 'lost') this.weak = 3;

    frame.pose = clonePose(this.pose);
    this.last = frame;
    this.stats = { ...this.stats, ...result, ms: performance.now() - started };
    return this.state;
  }

  /** Rotation from the last camera to this one: motion sensors if we have them, else the thumbnail. */
  #turnSince(a, b) {
    if (a === this.turnFrom && b === this.turnTo) return this.turn;
    let guess = null;
    if (a.imu && b.imu) guess = mul3(transpose3(b.imu), a.imu);
    this.turnFrom = a;
    this.turnTo = b;
    this.leftover = 99;
    this.turn = this.#alignThumbnails(a.thumb, b.thumb, guess) ?? guess ?? Float64Array.of(1, 0, 0, 0, 1, 0, 0, 0, 1);
    return this.turn;
  }

  #alignThumbnails(A, B, start) {
    // A finger over the lens, a light going out: nothing to line up.
    if (Math.min(A.contrast, B.contrast) < 0.3 * Math.max(A.contrast, B.contrast)) return null;
    const s = 1 / (1 << (LEVELS - 1));
    const fx = this.fx * s;
    const fy = this.fy * s;
    const cx = (this.cx + 0.5) * s - 0.5;
    const cy = (this.cy + 0.5) * s - 0.5;
    const { w, h } = A;
    let R = start ? Float64Array.from(start) : Float64Array.of(1, 0, 0, 0, 1, 0, 0, 0, 1);
    let offset = B.mean - A.mean;
    const H = new Float64Array(16);
    const g = new Float64Array(4);
    let previous = Infinity;
    let first = 0;
    for (let it = 0; it < 12; it++) {
      H.fill(0); g.fill(0);
      let err = 0;
      let n = 0;
      const step = it < 5 ? 2 : 1;
      for (let y = 2; y < h - 2; y += step) for (let x = 2; x < w - 2; x += step) {
        const rx = (x - cx) / fx;
        const ry = (y - cy) / fy;
        const X = R[0] * rx + R[1] * ry + R[2];
        const Y = R[3] * rx + R[4] * ry + R[5];
        const Z = R[6] * rx + R[7] * ry + R[8];
        if (Z < 0.2) continue;
        const px = X / Z;
        const py = Y / Z;
        const u = px * fx + cx;
        const v = py * fy + cy;
        if (u < 1 || v < 1 || u >= w - 2 || v >= h - 2) continue;
        const ix = u | 0;
        const iy = v | 0;
        const ax = u - ix;
        const ay = v - iy;
        const i = iy * w + ix;
        const a = (1 - ax) * (1 - ay);
        const b = ax * (1 - ay);
        const c = (1 - ax) * ay;
        const d = ax * ay;
        const value = a * B.b[i] + b * B.b[i + 1] + c * B.b[i + w] + d * B.b[i + w + 1];
        const j = y * w + x;
        const gx = 0.5 * (a * B.gx[i] + b * B.gx[i + 1] + c * B.gx[i + w] + d * B.gx[i + w + 1] + A.gx[j]) * fx;
        const gy = 0.5 * (a * B.gy[i] + b * B.gy[i + 1] + c * B.gy[i + w] + d * B.gy[i + w + 1] + A.gy[j]) * fy;
        const r = value - A.b[j] - offset;
        const wt = 1 / (1 + (r * r) / 400);
        const j0 = -gx * px * py - gy * (1 + py * py);
        const j1 = gx * (1 + px * px) + gy * px * py;
        const j2 = -gx * py + gy * px;
        H[0] += wt * j0 * j0; H[1] += wt * j0 * j1; H[2] += wt * j0 * j2; H[3] -= wt * j0;
        H[5] += wt * j1 * j1; H[6] += wt * j1 * j2; H[7] -= wt * j1;
        H[10] += wt * j2 * j2; H[11] -= wt * j2; H[15] += wt;
        g[0] -= wt * j0 * r; g[1] -= wt * j1 * r; g[2] -= wt * j2 * r; g[3] += wt * r;
        err += wt * r * r;
        n += wt;
      }
      if (n < 80) return null;
      err /= n;
      if (!it) first = err;
      for (let r = 0; r < 4; r++) for (let c = 0; c < r; c++) H[r * 4 + c] = H[c * 4 + r];
      for (let r = 0; r < 3; r++) H[r * 5] += 1e-3 * H[r * 5] + 1;
      if (!cholesky(H, g, 4)) return null;
      const k = Math.hypot(g[0], g[1], g[2]);
      if (k > 0.25) return null;
      R = orthonormalize(mul3(expSO3(g[0], g[1], g[2]), R));
      offset += g[3];
      if (k < 2e-4 || (it > 6 && err > previous * 0.999)) break;
      previous = err;
    }
    this.leftover = Math.sqrt(previous);
    return previous > first * 1.5 ? null : R;
  }

  // ---- matching -----------------------------------------------------------------------------------

  #hostTransforms(pose) {
    for (const k of this.keyframes) {
      const Rt = transpose3(k.pose.R);
      k.Rc = mul3(pose.R, Rt, k.Rc);
      const a = mulV(k.Rc, k.pose.t[0], k.pose.t[1], k.pose.t[2]);
      k.tc = [pose.t[0] - a[0], pose.t[1] - a[1], pose.t[2] - a[2]];
    }
  }

  /** Project a map point into the current camera. Fills p.pu, p.pv, p.iz, p.ju, p.jv. */
  #project(p) {
    const { Rc, tc } = p.host;
    const X = Rc[0] * p.x + Rc[1] * p.y + Rc[2] + p.rho * tc[0];
    const Y = Rc[3] * p.x + Rc[4] * p.y + Rc[5] + p.rho * tc[1];
    const Z = Rc[6] * p.x + Rc[7] * p.y + Rc[8] + p.rho * tc[2];
    if (Z < 0.05) return false;
    const iZ = 1 / Z;
    p.nx = X * iZ; p.ny = Y * iZ;
    p.pu = this.fx * p.nx + this.cx;
    p.pv = this.fy * p.ny + this.cy;
    p.iz = p.rho * iZ;
    p.ju = this.fx * iZ * (tc[0] - p.nx * tc[2]);
    p.jv = this.fy * iZ * (tc[1] - p.ny * tc[2]);
    return true;
  }

  #select(limit) {
    const cell = 36;
    const cols = Math.ceil(this.w / cell);
    const rows = Math.ceil(this.h / cell);
    const bins = (this.bins ??= Array.from({ length: cols * rows }, () => []));
    for (const b of bins) b.length = 0;
    const m = 10;
    for (const p of this.points) {
      if (p.host.angle > 1.2 || !this.#project(p)) continue;
      if (p.pu < m || p.pv < m || p.pu >= this.w - m || p.pv >= this.h - m) continue;
      const scale = p.iz / p.rho;                              // >1: closer than when first seen
      if (scale > 3 || scale < 0.33) continue;
      const spread = Math.sqrt(p.var * (p.ju * p.ju + p.jv * p.jv));
      const changed = Math.abs(Math.log(scale)) + p.host.angle;
      p.score = p.trust - 0.12 * spread - 0.5 * changed;
      bins[((p.pv / cell) | 0) * cols + ((p.pu / cell) | 0)].push(p);
    }
    const chosen = [];
    for (const b of bins) b.sort((a, c) => c.score - a.score);
    for (let k = 0; k < 6 && chosen.length < limit; k++) {
      for (const b of bins) if (b.length > k && chosen.length < limit) chosen.push(b[k]);
    }
    return chosen;
  }

  #matchAndSolve(frame, wide = false) {
    this.guess = clonePose(this.pose);
    const axis = [this.pose.R[6], this.pose.R[7], this.pose.R[8]];
    for (const k of this.keyframes) {
      k.angle = Math.acos(Math.min(1, axis[0] * k.pose.R[6] + axis[1] * k.pose.R[7] + axis[2] * k.pose.R[8]));
    }
    this.#hostTransforms(this.pose);
    const chosen = this.#select(200);
    if (chosen.length < 6) return { tried: chosen.length, found: 0, inliers: 0, error: 0 };

    // Coarse pass: fewer points, larger search, so a poor motion guess still converges.
    const coarse = chosen.slice(0, wide ? 90 : 60);
    let matched = [];
    for (const p of coarse) {
      if (this.#match(p, frame.pyramid, wide ? 3 : 3, 1, wide ? 14 : 10)) matched.push(p);
    }
    if (matched.length >= 8) {
      this.#solvePose(matched, 8, 3);
      this.#hostTransforms(this.pose);
    }

    // Fine pass: everything, at full resolution.
    matched = [];
    let tried = 0;
    for (const p of chosen) {
      if (!this.#project(p) || p.pu < 8 || p.pv < 8 || p.pu >= this.w - 8 || p.pv >= this.h - 8) continue;
      tried++;
      p.tried++;
      if (this.#match(p, frame.pyramid, 2, 0, 5)) matched.push(p);
    }
    if (matched.length < 6) return { tried, found: matched.length, inliers: 0, error: 0 };
    const sigma = this.#solvePose(matched, 10, 1);
    this.#hostTransforms(this.pose);

    let inliers = 0;
    let error = 0;
    const gate = Math.max(1.6, 3 * sigma);
    for (const p of matched) {
      this.#project(p);
      const e = residual(p);
      const allowed = gate * LEVEL_ERROR[p.ml] + 2 * Math.sqrt(p.var * (p.ju * p.ju + p.jv * p.jv));
      const ok = e < allowed;
      p.trust += 0.08 * ((ok ? 1 : 0) - p.trust);
      if (!ok) continue;
      p.found++;
      inliers++;
      error += e;
      frame.obs.push({ p, u: p.mu, v: p.mv, nu: p.nu, nv: p.nv, s: LEVEL_ERROR[p.ml] });
    }
    for (const p of matched) this.#refineDepth(p, sigma);
    for (const p of chosen) if (!matched.includes(p)) p.trust += 0.04 * (0 - p.trust);
    return { tried, found: matched.length, inliers, error: error / Math.max(1, inliers) };
  }

  /**
   * Update a point's depth from how far it moved between views. Only when the view has shifted
   * clearly further than last time, so a slow pan isn't counted as many independent measurements.
   */
  #refineDepth(p, sigma) {
    if (p.lever < 0.02 && p.own < (0.01 * p.rho) ** 2) return;
    let j2;
    let along;
    const ru = p.mu - p.pu;
    const rv = p.mv - p.pv;
    if (p.edge) {
      const j = p.nu * p.ju + p.nv * p.jv;
      j2 = j * j;
      along = (p.nu * ru + p.nv * rv) * j;
    } else {
      j2 = p.ju * p.ju + p.jv * p.jv;
      along = ru * p.ju + rv * p.jv;
      const off = ru * ru + rv * rv - (along * along) / Math.max(1e-9, j2);
      if (off > 4) return;                                      // moved off its line: a bad match, not depth
    }
    const shift = Math.sqrt(j2) * p.rho;                        // parallax in pixels
    if (shift < 2.5 || shift < 1.2 * p.shift) return;
    p.shift = shift;
    const n2 = Math.max(1, sigma * sigma) * LEVEL_ERROR[p.ml] ** 2;
    let v = p.own + (p.lever * p.host.sigma * p.rho) ** 2;
    if ((along * along) / j2 > 9 * (n2 + v * j2)) v = (0.6 * p.rho) ** 2;     // the network was fooled here
    const S = n2 + v * j2;
    const before = p.rho;
    p.rho = Math.min(12, Math.max(0.04, p.rho + (v * along) / S));
    p.own = Math.max((0.004 * p.rho) ** 2, (v * n2) / S);
    p.lever *= n2 / S;
    p.var = p.own + (p.lever * p.host.sigma * p.rho) ** 2;
    p.gu *= p.rho / before; p.gv *= p.rho / before;
  }

  /**
   * Line the whole picture up with the last frame that has a depth map. Blur and plain surfaces
   * hurt this far less than they hurt individual corners. The result is the starting point for the
   * corner search, and it keeps some say in the final pose.
   */
  #alignImage(frame) {
    this.guessInfo = null;
    const ref = this.reference;
    if (!ref || frame.id - ref.id > 45) return;
    const start = clonePose(this.pose);
    const H = new Float64Array(49);
    const g = new Float64Array(7);
    const J = new Float64Array(7);
    let info = null;
    let offset = 0;
    for (const l of [3, 2]) {
      const im = frame.pyramid[l];
      const { d, w, h } = im;
      const s = 1 / (1 << l);
      const fx = this.fx * s;
      const fy = this.fy * s;
      const cx = (this.cx + 0.5) * s - 0.5;
      const cy = (this.cy + 0.5) * s - 0.5;
      const { n, x, y, rho, value } = ref.levels[l];
      if (n < 60) return;
      let scale = 12;
      let before = Infinity;
      for (let it = 0; it < 8; it++) {
        const Rt = transpose3(ref.pose.R);
        const R = mul3(this.pose.R, Rt);
        const a0 = mulV(R, ref.pose.t[0], ref.pose.t[1], ref.pose.t[2]);
        const t0 = this.pose.t[0] - a0[0];
        const t1 = this.pose.t[1] - a0[1];
        const t2 = this.pose.t[2] - a0[2];
        H.fill(0); g.fill(0);
        let cost = 0;
        let count = 0;
        let sum = 0;
        for (let i = 0; i < n; i++) {
          const r = rho[i];
          const Z = R[6] * x[i] + R[7] * y[i] + R[8] + r * t2;
          if (Z < 0.1) continue;
          const iz = 1 / Z;
          const nx = (R[0] * x[i] + R[1] * y[i] + R[2] + r * t0) * iz;
          const ny = (R[3] * x[i] + R[4] * y[i] + R[5] + r * t1) * iz;
          const u = fx * nx + cx;
          const v = fy * ny + cy;
          if (!(u >= 1 && v >= 1 && u < w - 2 && v < h - 2)) continue;
          const ix = u | 0;
          const iy = v | 0;
          const ax = u - ix;
          const ay = v - iy;
          const j = iy * w + ix;
          const p00 = d[j]; const p10 = d[j + 1]; const p01 = d[j + w]; const p11 = d[j + w + 1];
          const now = (1 - ay) * ((1 - ax) * p00 + ax * p10) + ay * ((1 - ax) * p01 + ax * p11);
          const gx = 0.5 * ((1 - ay) * ((1 - ax) * (p10 - d[j - 1]) + ax * (d[j + 2] - p00)) + ay * ((1 - ax) * (p11 - d[j + w - 1]) + ax * (d[j + w + 2] - p01)));
          const gy = 0.5 * ((1 - ax) * ((1 - ay) * (p01 - d[j - w]) + ay * (d[j + 2 * w] - p00)) + ax * ((1 - ay) * (p11 - d[j - w + 1]) + ay * (d[j + 2 * w + 1] - p10)));
          const e = now - value[i] - offset;
          const q = e / scale;
          const wt = 1 / (1 + q * q);
          const a = gx * fx;
          const b = gy * fy;
          const rz = r * iz;                                    // inverse depth in this view
          J[0] = a * rz; J[1] = b * rz; J[2] = -(a * nx + b * ny) * rz;
          J[3] = -a * nx * ny - b * (1 + ny * ny); J[4] = a * (1 + nx * nx) + b * nx * ny; J[5] = b * nx - a * ny; J[6] = -1;
          for (let r1 = 0; r1 < 7; r1++) {
            const k = wt * J[r1];
            for (let c1 = 0; c1 <= r1; c1++) H[r1 * 7 + c1] += k * J[c1];
            g[r1] -= k * e;
          }
          cost += Math.log1p(q * q);
          sum += Math.abs(e);
          count++;
        }
        if (count < 50 || count < n * 0.2) { this.pose = start; return; }
        cost /= count;
        if (l === 2) info = { H: H.slice(), scale, count };
        scale = Math.max(4, 1.5 * (sum / count));
        for (let r1 = 0; r1 < 7; r1++) H[r1 * 8] += 1e-3 * H[r1 * 8] + (r1 < 3 ? 1 : 1e-3);
        if (!cholesky(H, g, 7)) { this.pose = start; return; }
        const step = Math.hypot(g[0], g[1], g[2]) + Math.hypot(g[3], g[4], g[5]);
        if (step > 0.6) { this.pose = start; return; }
        nudge(this.pose, g[0], g[1], g[2], g[3], g[4], g[5]);
        offset += g[6];
        if (step < 6e-4 || cost > before * 1.02) break;
        before = cost;
      }
    }
    // Neighbouring pixels err together and the depth is only approximate, so it gets a modest say.
    const L = new Float64Array(36);
    const k = 1 / (info.scale * info.scale * 40);
    for (let r = 0; r < 6; r++) for (let c = 0; c <= r; c++) { L[r * 6 + c] = info.H[r * 7 + c] * k; L[c * 6 + r] = L[r * 6 + c]; }
    this.guessInfo = L;
  }

  /** Keep a frame and its depth as the reference for whole-image alignment. */
  #setReference(frame, disparity, dw, dh, a, b) {
    const levels = {};
    for (const l of [2, 3]) {
      const { d, w, h } = frame.pyramid[l];
      const s = 1 << l;
      const strength = [];
      for (let v = 2; v < h - 2; v++) for (let u = 2; u < w - 2; u++) {
        const i = v * w + u;
        const q = Math.abs(d[i + 1] - d[i - 1]) + Math.abs(d[i + w] - d[i - w]);
        if (q > 6) strength.push(i, q);
      }
      // Take the strongest, but spread out: every pixel in quiet pictures, a share of them in busy ones.
      const limit = l === 2 ? 2600 : 900;
      const total = strength.length / 2;
      const keep = Math.max(1, total / limit);
      const n = Math.min(limit, total);
      const x = new Float32Array(n);
      const y = new Float32Array(n);
      const rho = new Float32Array(n);
      const value = new Float32Array(n);
      let m = 0;
      for (let q = 0; q < total && m < n; q += keep) {
        const i = strength[(q | 0) * 2];
        const u = i % w;
        const v = (i / w) | 0;
        const gu = Math.min(dw - 2, Math.max(1, Math.round(((u + 0.5) / w) * dw - 0.5)));
        const gv = Math.min(dh - 2, Math.max(1, Math.round(((v + 0.5) / h) * dh - 0.5)));
        const j = gv * dw + gu;
        // Outlines belong to whatever is in front.
        const near = Math.max(disparity[j], disparity[j - 1], disparity[j + 1], disparity[j - dw], disparity[j + dw]);
        x[m] = ((u + 0.5) * s - 0.5 - this.cx) / this.fx;
        y[m] = ((v + 0.5) * s - 0.5 - this.cy) / this.fy;
        rho[m] = Math.max(0.03, a * near + b);
        value[m] = d[i];
        m++;
      }
      levels[l] = { n: m, x, y, rho, value };
    }
    this.reference = { id: frame.id, pose: clonePose(frame.pose), levels };
  }

  /** Find a point's patch near its predicted position, from a coarse level down to a fine one. */
  #match(p, pyramid, from, to, reach) {
    const k = p.host;
    const { fx, fy } = this;
    // How the patch around the point is distorted between the two views (local plane from the depth map).
    const warp = (du, dv) => {
      const x = p.x + du / fx;
      const y = p.y + dv / fy;
      const r = p.rho + p.gu * du + p.gv * dv;
      const Z = k.Rc[6] * x + k.Rc[7] * y + k.Rc[8] + r * k.tc[2];
      this.wu = (fx * (k.Rc[0] * x + k.Rc[1] * y + k.Rc[2] + r * k.tc[0])) / Z + this.cx - p.pu;
      this.wv = (fy * (k.Rc[3] * x + k.Rc[4] * y + k.Rc[5] + r * k.tc[1])) / Z + this.cy - p.pv;
    };
    warp(6, 0);
    const a = this.wu / 6;
    const c = this.wv / 6;
    warp(0, 6);
    const b = this.wu / 6;
    const d = this.wv / 6;
    const det = a * d - b * c;
    if (!(det > 0.08 && det < 12)) return false;
    const ia = d / det;
    const ib = -b / det;
    const ic = -c / det;
    const id = a / det;
    if (p.edge) {
      // The edge's normal, carried into this view.
      const nu = ia * p.eu + ic * p.ev;
      const nv = ib * p.eu + id * p.ev;
      const q = Math.hypot(nu, nv);
      p.nu = nu / q; p.nv = nv / q;
    }
    let u = p.pu;
    let v = p.pv;
    let ok = false;
    for (let l = from; l >= to; l--) {
      const s = 1 << l;
      const spacing = s / Math.sqrt(det);
      const rl = Math.min(LEVELS - 1, Math.max(0, Math.round(Math.log2(spacing))));
      const rs = 1 / (1 << rl);
      const ref = k.pyramid[rl];
      const cu = (p.u + 0.5) * rs - 0.5;
      const cv = (p.v + 0.5) * rs - 0.5;
      const q = s * rs;
      if (!this.#sample(ref, cu, cv, ia * q, ib * q, ic * q, id * q, p)) continue;
      if (!this.#align(pyramid[l], (u + 0.5) / s - 0.5, (v + 0.5) / s - 0.5, p)) continue;
      const nu = (this.au + 0.5) * s - 0.5;
      const nv = (this.av + 0.5) * s - 0.5;
      if (Math.hypot(nu - p.pu, nv - p.pv) > reach * (l === from ? 1 : 1.4) + 1) continue;
      u = nu; v = nv;
      ok = true;
      p.ml = l;
    }
    if (!ok) return false;
    p.mu = u; p.mv = v;
    return true;
  }

  #sample(im, u, v, a, b, c, d, p) {
    const n = PATCH + 2;
    const { d: data, w, h } = im;
    const e = HALF + 1;
    const ex = Math.abs(a) * e + Math.abs(b) * e;
    const ey = Math.abs(c) * e + Math.abs(d) * e;
    if (u - ex < 0 || v - ey < 0 || u + ex >= w - 1 || v + ey >= h - 1) return false;
    const t = this.tpl;
    for (let y = 0, o = 0; y < n; y++) {
      const dy = y - e;
      let px = u - a * e + b * dy;
      let py = v - c * e + d * dy;
      for (let x = 0; x < n; x++, o++, px += a, py += c) {
        const ix = px | 0;
        const iy = py | 0;
        const fx = px - ix;
        const fy = py - iy;
        const i = iy * w + ix;
        t[o] = (1 - fy) * ((1 - fx) * data[i] + fx * data[i + 1]) + fy * ((1 - fx) * data[i + w] + fx * data[i + w + 1]);
      }
    }
    let mean = 0;
    let xx = 0; let xy = 0; let yy = 0;
    for (let y = 0, o = 0; y < PATCH; y++) for (let x = 0; x < PATCH; x++, o++) {
      const i = (y + 1) * n + x + 1;
      const gx = (t[i + 1] - t[i - 1]) / 2;
      const gy = (t[i + n] - t[i - n]) / 2;
      this.gx[o] = gx; this.gy[o] = gy; this.tz[o] = t[i];
      mean += t[i];
      xx += gx * gx; xy += gx * gy; yy += gy * gy;
    }
    const m = PATCH * PATCH;
    mean /= m;
    let s = 0;
    for (let o = 0; o < m; o++) { this.tz[o] -= mean; s += this.tz[o] * this.tz[o]; }
    this.ts = Math.sqrt(s / m);
    if (this.ts < 2) return false;
    if (p.edge) {
      const { nu, nv } = p;
      const along = xx * nu * nu + 2 * xy * nu * nv + yy * nv * nv;
      if (along < 150) return false;
      this.hxx = (nu * nu) / along; this.hxy = (nu * nv) / along; this.hyy = (nv * nv) / along;
      return true;
    }
    const det = xx * yy - xy * xy;
    if (det < 1e-3 * (xx + yy) * (xx + yy) || det < 200) return false;
    this.hxx = yy / det; this.hxy = -xy / det; this.hyy = xx / det;
    return true;
  }

  /** Slide the sampled patch over an image level until it fits. Result in this.au, this.av. */
  #align(im, u, v) {
    const { d, w, h } = im;
    const { img, tz, gx, gy } = this;
    const m = PATCH * PATCH;
    let score = 0;
    for (let it = 0; it < 10; it++) {
      const x0 = u - HALF;
      const y0 = v - HALF;
      if (!(x0 >= 0 && y0 >= 0 && x0 + PATCH < w - 1 && y0 + PATCH < h - 1)) return false;
      const ix = x0 | 0;
      const iy = y0 | 0;
      const fx = x0 - ix;
      const fy = y0 - iy;
      const a = (1 - fx) * (1 - fy);
      const b = fx * (1 - fy);
      const c = (1 - fx) * fy;
      const e = fx * fy;
      let sum = 0;
      let sq = 0;
      for (let y = 0, o = 0; y < PATCH; y++) {
        let i = (iy + y) * w + ix;
        for (let x = 0; x < PATCH; x++, i++, o++) {
          const q = a * d[i] + b * d[i + 1] + c * d[i + w] + e * d[i + w + 1];
          img[o] = q; sum += q; sq += q * q;
        }
      }
      const mean = sum / m;
      const sd = Math.sqrt(Math.max(1e-6, sq / m - mean * mean));
      const gain = Math.min(2.5, Math.max(0.4, this.ts / sd));
      let bx = 0;
      let by = 0;
      score = 0;
      for (let o = 0; o < m; o++) {
        const q = (img[o] - mean) * gain;
        const r = q - tz[o];
        score += q * tz[o];
        bx += r * gx[o];
        by += r * gy[o];
      }
      score /= m * this.ts * sd * gain;
      const du = this.hxx * bx + this.hxy * by;
      const dv = this.hxy * bx + this.hyy * by;
      if (!(Math.abs(du) < 4 && Math.abs(dv) < 4)) return false;
      u -= du;
      v -= dv;
      if (du * du + dv * dv < 9e-4) break;
    }
    if (score < 0.7) return false;
    this.au = u; this.av = v;
    return true;
  }

  // ---- pose -----------------------------------------------------------------------------------------

  /** Robust Gauss-Newton on the camera pose. Points with uncertain depth count less along their line of sight. */
  #solvePose(pts, iterations, floor) {
    const H = new Float64Array(36);
    const g = new Float64Array(6);
    const J = new Float64Array(12);
    let sigma = 2;
    const hosts = [];
    const errors = new Float64Array(pts.length);
    // The network can be fooled (screens, mirrors, posters). While enough points have been confirmed
    // by the camera's own movement, the rest only steer; they don't get to say how far we moved.
    let confirmed = 0;
    for (const p of pts) if (p.lever < 0.5) confirmed++;
    const doubt = (0.5 * Math.min(1, confirmed / 40)) ** 2;
    for (let it = 0; it < iterations; it++) {
      if (it) this.#hostTransforms(this.pose);
      H.fill(0); g.fill(0);
      for (let i = 0; i < pts.length; i++) {
        const p = pts[i];
        p.ok = this.#project(p);
        if (!p.ok) { errors[i] = 1e3; continue; }
        errors[i] = residual(p) / LEVEL_ERROR[p.ml];
      }
      const sorted = Float64Array.from(errors).sort();
      sigma = Math.min(6, Math.max(0.35 * floor, 1.4826 * sorted[sorted.length >> 1]));
      const c2 = (2.8 * sigma) ** 2;
      for (let i = 0; i < pts.length; i++) {
        const p = pts[i];
        if (!p.ok) continue;
        const ru = p.mu - p.pu;
        const rv = p.mv - p.pv;
        const n2 = (sigma * LEVEL_ERROR[p.ml]) ** 2;
        const extra = doubt * p.lever * p.lever * p.rho * p.rho;
        const own = p.own + extra;
        const all = p.var + extra;
        // Information matrix with this point's own depth uncertainty folded in
        let wuu; let wuv; let wvv; let chi;
        if (p.edge) {
          const j = p.nu * p.ju + p.nv * p.jv;
          const q = 1 / (n2 + own * j * j);
          const e = p.nu * ru + p.nv * rv;
          wuu = q * p.nu * p.nu; wuv = q * p.nu * p.nv; wvv = q * p.nv * p.nv;
          chi = (e * e * sigma * sigma) / (n2 + all * j * j);
        } else {
          const jj = p.ju * p.ju + p.jv * p.jv;
          const s = own / (n2 + own * jj);
          wuu = (1 - s * p.ju * p.ju) / n2; wuv = (-s * p.ju * p.jv) / n2; wvv = (1 - s * p.jv * p.jv) / n2;
          const along = ru * p.ju + rv * p.jv;
          chi = (ru * ru + rv * rv - (along * along * all) / (n2 + all * jj)) * sigma * sigma / n2;
        }
        if (chi > c2) continue;
        const wt = (1 - chi / c2) ** 2 * Math.max(0.2, p.trust);
        const { nx, ny, iz } = p;
        J[0] = this.fx * iz; J[1] = 0; J[2] = -this.fx * nx * iz;
        J[3] = -this.fx * nx * ny; J[4] = this.fx * (1 + nx * nx); J[5] = -this.fx * ny;
        J[6] = 0; J[7] = this.fy * iz; J[8] = -this.fy * ny * iz;
        J[9] = -this.fy * (1 + ny * ny); J[10] = this.fy * nx * ny; J[11] = this.fy * nx;
        const su = p.ju * p.rho * p.lever;
        const sv = p.jv * p.rho * p.lever;
        const h = p.host;
        if (h.mark !== it) { h.mark = it; h.hs = 1 / (h.sigma * h.sigma); h.gs = 0; h.hp.fill(0); hosts.push(h); }
        const qu = (su * wuu + sv * wuv) * wt;
        const qv = (su * wuv + sv * wvv) * wt;
        h.hs += qu * su + qv * sv;
        h.gs += qu * ru + qv * rv;
        for (let r = 0; r < 6; r++) {
          const a = (J[r] * wuu + J[6 + r] * wuv) * wt;
          const b = (J[r] * wuv + J[6 + r] * wvv) * wt;
          for (let c = 0; c <= r; c++) H[r * 6 + c] += a * J[c] + b * J[6 + c];
          g[r] += a * ru + b * rv;
          h.hp[r] += a * su + b * sv;
        }
      }
      for (const h of hosts) {
        const inv = 1 / h.hs;
        for (let r = 0; r < 6; r++) {
          for (let c = 0; c <= r; c++) H[r * 6 + c] -= inv * h.hp[r] * h.hp[c];
          g[r] -= inv * h.hp[r] * h.gs;
        }
        h.mark = -1;
      }
      hosts.length = 0;
      if (it === iterations - 1 || it === 3) this.poseError = positionError(H);
      // A light pull toward the motion guess. It only matters when there is little to track.
      const back = mul3(this.guess.R, transpose3(this.pose.R));
      const turn = logSO3(back);
      const { t } = this.pose;
      const q = this.guess.t;
      const pull = [
        q[0] - t[0] - (turn[1] * t[2] - turn[2] * t[1]),
        q[1] - t[1] - (turn[2] * t[0] - turn[0] * t[2]),
        q[2] - t[2] - (turn[0] * t[1] - turn[1] * t[0]),
        ...turn,
      ];
      const L = this.guessInfo;
      for (let r = 0; r < 6; r++) {
        const w = r < 3 ? 400 : 2500;                           // 5 cm, 1.1 degrees
        H[r * 7] += w;
        g[r] += w * pull[r];
        if (L) for (let c = 0; c < 6; c++) {
          if (c <= r) H[r * 6 + c] += L[r * 6 + c];
          g[r] += L[r * 6 + c] * pull[c];
        }
      }
      if (!cholesky(H, g, 6)) break;
      if (Math.hypot(g[0], g[1], g[2]) > 1.5 || Math.hypot(g[3], g[4], g[5]) > 0.6) break;
      nudge(this.pose, g[0], g[1], g[2], g[3], g[4], g[5]);
      if (Math.abs(g[0]) + Math.abs(g[1]) + Math.abs(g[2]) < 1e-4 && Math.abs(g[3]) + Math.abs(g[4]) + Math.abs(g[5]) < 5e-5) break;
    }
    return sigma;
  }

  // ---- finding ourselves again ------------------------------------------------------------------------

  #relocalize(frame, need = 24) {
    const T = frame.thumb;
    const ranked = [];
    for (const k of this.keyframes) {
      let s = 0;
      for (let i = 0; i < T.b.length; i += 2) {
        const e = (T.b[i] - T.mean) - (k.thumb.b[i] - k.thumb.mean);
        s += e * e;
      }
      ranked.push({ k, s });
    }
    ranked.sort((a, b) => a.s - b.s);
    const saved = clonePose(this.pose);
    const tryFrom = (R, c) => {
      this.pose.R.set(orthonormalize(R));
      setCenter(this.pose, c);
      frame.obs = [];
      this.#matchAndSolve(frame, true);
      frame.obs = [];
      const r = this.#matchAndSolve(frame, true);
      frame.obs = [];
      if (r.inliers <= Math.max(24, need) || r.inliers <= r.tried * 0.35) return false;
      this.weak = 2;
      this.foundAt = this.frameId;
      return true;
    };
    // After a short interruption we are usually still where we were.
    if (this.state === 'lost' && tryFrom(saved.R, poseCenter(saved))) return true;
    for (const { k } of ranked.slice(0, 3)) {
      const guess = k.imu && frame.imu ? mul3(transpose3(frame.imu), k.imu) : null;
      const turn = this.#alignThumbnails(k.thumb, T, guess) ?? guess ?? Float64Array.of(1, 0, 0, 0, 1, 0, 0, 0, 1);
      if (tryFrom(mul3(turn, k.pose.R), poseCenter(k.pose))) return true;
    }
    this.pose = saved;
    return false;
  }

  // ---- depth in, map out ------------------------------------------------------------------------------

  /** Remember the frame that is about to go to the depth network. */
  beginDepth() {
    const f = this.last;
    return f && { frame: f, state: this.state };
  }

  /**
   * The network's answer for a remembered frame. Returns how to turn it into metres:
   * inverse depth = a * value + b, plus the camera pose it belongs to. Null if it can't be trusted.
   */
  finishDepth(token, disparity, dw, dh) {
    const { frame } = token;
    if (!this.keyframes.length) {
      const { R } = frame.pose;
      const guess = this.carry ?? bootstrapDepth(disparity, dw, dh, this, frame.imu ? [-R[1], -R[4], -R[7]] : null);
      if (!frame.imu) {
        // Tilt found from the picture: turn the world upright.
        const c = Math.cos(guess.pitch);
        const q = Math.sin(guess.pitch);
        R.set([1, 0, 0, 0, -c, q, 0, -q, -c]);
      }
      this.affine = guess;
      this.usual = { a: guess.a, b: guess.b, n: 0 };
      this.#addKeyframe(frame, disparity, dw, dh, guess, true);
      this.#setReference(frame, disparity, dw, dh, guess.a, guess.b);
      this.state = 'tracking';
      this.pose = clonePose(frame.pose);
      if (this.last !== frame) {
        // The phone kept moving while the first depth map was being computed.
        const c = poseCenter(this.pose);
        this.pose.R.set(orthonormalize(mul3(this.#turnSince(frame, this.last), this.pose.R)));
        setCenter(this.pose, c);
        this.last.pose = clonePose(this.pose);
      }
      return { ...guess, pose: clonePose(frame.pose), support: 0 };
    }
    if (token.state !== 'tracking' || frame.obs.length < 12) return null;
    const fit = this.#fitDepth(frame, disparity, dw, dh);
    if (!fit) return null;
    this.affine = { a: fit.a, b: fit.b };
    this.#setReference(frame, disparity, dw, dh, fit.a, fit.b);
    if (frame.solid && this.#wantsKeyframe(frame)) {
      this.#addKeyframe(frame, disparity, dw, dh, fit);
      this.#refine();
    }
    return { a: fit.a, b: fit.b, pose: clonePose(frame.pose), support: fit.n, spread: fit.spread };
  }

  /** Start with the world upright: y up, camera at the origin, looking along -z. */
  #levelWith(imu) {
    this.pose.R.set(orthonormalize(transpose3(imu)));
    this.pose.t.fill(0);
  }

  #fitDepth(frame, disparity, dw, dh) {
    this.#hostTransforms(frame.pose);
    const xs = [];
    const ys = [];
    const ws = [];
    const from = [];
    const group = new Map();
    for (const o of frame.obs) group.set(o.p.host, (group.get(o.p.host) ?? 0) + o.p.lever);
    for (const o of frame.obs) {
      const { p } = o;
      if (!this.#project(p)) continue;
      const d = sampleGrid(disparity, dw, dh, ((o.u + 0.5) / this.w) * dw - 0.5, ((o.v + 0.5) / this.h) * dh - 0.5);
      if (d.edge > 0.12) continue;
      xs.push(d.value);
      ys.push(p.iz);
      from.push(p);
      // A keyframe's points share its scale error, so a crowd of them is not a crowd of witnesses.
      ws.push(1 / (0.05 ** 2 + p.own / (p.rho * p.rho) + (0.2 * p.lever) ** 2 + ((p.lever * p.host.sigma) ** 2 * group.get(p.host)) / 2));
    }
    if (xs.length < 10) return null;
    const sparse = xs.length;
    if (frame.confirmed < 40) this.#denseEvidence(frame, disparity, dw, dh, xs, ys, ws);
    const usual = this.usual;
    const ratio = usual.b / usual.a;
    // Prior: the network's units mean roughly the same thing from one view to the next.
    const pa = 1 / (0.25 * usual.a) ** 2;
    const pr = 1 / (0.7 * usual.a) ** 2;
    const share = 1 / 8;                                       // neighbouring points err together
    let { a, b } = this.#bestStart(xs, ys, ws);
    let spread = 0;
    const info = [0, 0, 0];
    for (let it = 0; it < 12; it++) {
      const res = xs.map((x, i) => Math.abs(a * x + b - ys[i]) / ys[i]);
      spread = 1.4826 * weightedMedian(res, ws);
      const c = Math.max(0.04, 1.5 * spread);
      let sxx = 0; let sx = 0; let s1 = 0; let sxy = 0; let sy = 0;
      for (let i = 0; i < xs.length; i++) {
        const k = ((ws[i] * share) / (1 + (res[i] / c) ** 2)) / (ys[i] * ys[i]);
        sxx += k * xs[i] * xs[i]; sx += k * xs[i]; s1 += k; sxy += k * xs[i] * ys[i]; sy += k * ys[i];
      }
      sxx += pa + pr * ratio * ratio; sx -= pr * ratio; s1 += pr; sxy += pa * usual.a;
      const det = sxx * s1 - sx * sx;
      if (!(det > 1e-12)) return null;
      a = (s1 * sxy - sx * sy) / det;
      b = (sxx * sy - sx * sxy) / det;
      info[0] = sxx; info[1] = sx; info[2] = s1;
    }
    if (!(a > 0.3 * usual.a && a < 3 * usual.a) || spread > 0.3) return null;
    // Unconfirmed points that this new view contradicts came from a view where the network was
    // fooled. Take the new reading instead, and hold it loosely until movement settles it.
    const pose = frame.pose;
    for (let i = 0; i < sparse; i++) {
      const p = from[i];
      if (p.lever < 0.7) continue;
      const iz = a * xs[i] + b;
      if (!(iz > 0.06) || Math.abs(Math.log(iz / ys[i])) < Math.max(0.3, 4 * spread)) continue;
      const z = 1 / iz;
      const { R, t } = pose;
      const X = p.nx * z - t[0];
      const Y = p.ny * z - t[1];
      const Z = z - t[2];
      const w = [R[0] * X + R[3] * Y + R[6] * Z, R[1] * X + R[4] * Y + R[7] * Z, R[2] * X + R[5] * Y + R[8] * Z];
      const h = p.host.pose;
      const depth = h.R[6] * w[0] + h.R[7] * w[1] + h.R[8] * w[2] + h.t[2];
      if (!(depth > 0.1)) continue;
      p.rho = 1 / depth;
      p.d = (p.rho - p.host.b) / p.host.a;                      // what its own view should have said
      p.prior = p.rho;
      p.own = (0.3 * p.rho) ** 2;
      p.var = p.own + (p.host.sigma * p.rho) ** 2;
      p.shift = 0;
    }
    return { a, b, n: sparse, spread, info };
  }

  /** Try a range of offsets and keep the mapping most of the evidence agrees with. */
  #bestStart(xs, ys, ws) {
    const { a: a0, b: b0 } = this.affine;
    const usual = this.usual;
    let best = { score: -1, a: a0, b: b0 };
    const judge = (a, b, bonus) => {
      if (!(a > 0.35 * usual.a && a < 2.8 * usual.a)) return;
      let score = 0;
      for (let i = 0; i < xs.length; i++) {
        const e = (a * xs[i] + b - ys[i]) / (0.07 * ys[i]);
        score += ws[i] / (1 + e * e);
      }
      score *= bonus;
      if (score > best.score) best = { score, a, b };
    };
    judge(a0, b0, 1.05);
    for (let k = 0; k <= 16; k++) {
      const shift = 0.25 * k;
      const scale = weightedMedian(xs.map((x, i) => ys[i] / (x + shift + 0.02)), ws);
      const odd = Math.log(scale / usual.a) / 0.5;
      judge(scale, scale * shift, 1 / (1 + 0.1 * odd * odd));
    }
    return best;
  }

  /**
   * Compare the new depth map with the depth maps of the nearest keyframes, carried into this view.
   * Plain walls and floors have nothing to track but plenty of depth, so this steadies the scale.
   */
  #denseEvidence(frame, disparity, dw, dh, xs, ys, ws) {
    const c = poseCenter(frame.pose);
    const F = frame.pose.R;
    const near = [];
    for (const k of this.keyframes) {
      if (!k.first && !(k.evidence > 12)) continue;             // only views that movement has confirmed may vouch
      const q = poseCenter(k.pose);
      const move = Math.hypot(c[0] - q[0], c[1] - q[1], c[2] - q[2]) * k.typical;
      const turn = Math.acos(Math.min(1, F[6] * k.pose.R[6] + F[7] * k.pose.R[7] + F[8] * k.pose.R[8]));
      const far = move / 0.5 + turn / 0.5;
      if (far < 1.3) near.push({ k, far });
    }
    near.sort((p, q) => p.far + p.k.sigma * 4 - (q.far + q.k.sigma * 4));
    for (const { k } of near.slice(0, 3)) {
      const { d, gw, gh, step } = k.grid;
      const { Rc, tc } = k;                                    // set by #hostTransforms for this frame
      const from = xs.length;
      let cells = 0;
      for (let y = 0; y < gh; y++) for (let x = y & 1; x < gw; x += 2) {
        const v = d[y * gw + x];
        if (!v) continue;
        cells++;
        const rho = k.a * v + k.b;
        if (rho < 0.12) continue;
        const X = (((x * step + (step >> 1) + 0.5) / dw) * this.w - 0.5 - this.cx) / this.fx;
        const Y = (((y * step + (step >> 1) + 0.5) / dh) * this.h - 0.5 - this.cy) / this.fy;
        const Z = Rc[6] * X + Rc[7] * Y + Rc[8] + rho * tc[2];
        if (Z < 0.1) continue;
        const u = (this.fx * (Rc[0] * X + Rc[1] * Y + Rc[2] + rho * tc[0])) / Z + this.cx;
        const w = (this.fy * (Rc[3] * X + Rc[4] * Y + Rc[5] + rho * tc[1])) / Z + this.cy;
        const gu = ((u + 0.5) / this.w) * dw - 0.5;
        const gv = ((w + 0.5) / this.h) * dh - 0.5;
        if (gu < 4 || gv < 4 || gu > dw - 5 || gv > dh - 5) continue;
        const i = Math.round(gv) * dw + Math.round(gu);
        const now = disparity[i];
        if (Math.abs(disparity[i - 3] + disparity[i + 3] - 2 * now) + Math.abs(disparity[i - 3 * dw] + disparity[i + 3 * dw] - 2 * now) > 0.05 * (now + 1)) continue;
        xs.push(now);
        ys.push(rho / Z);
      }
      // However many cells overlap, they are worth a few independent readings, no better than the keyframe's own scale.
      const n = xs.length - from;
      const worth = n / Math.max(1, cells) / ((0.05 ** 2) / 14 + k.sigma ** 2 / 2);
      for (let i = 0; i < n; i++) ws.push((worth * 8) / n);     // the fit multiplies by 1/8
    }
  }

  #wantsKeyframe(frame) {
    const cols = 8;
    const rows = 8;
    const seen = new Uint8Array(cols * rows);
    for (const o of frame.obs) seen[((o.v / this.h) * rows | 0) * cols + ((o.u / this.w) * cols | 0)] = 1;
    const covered = seen.reduce((s, v) => s + v, 0) / seen.length;
    const c = poseCenter(frame.pose);
    let nearest = Infinity;
    const axis = frame.pose.R;
    for (const k of this.keyframes) {
      const q = poseCenter(k.pose);
      const move = Math.hypot(c[0] - q[0], c[1] - q[1], c[2] - q[2]) * k.typical;
      const turn = Math.acos(Math.min(1, axis[6] * k.pose.R[6] + axis[7] * k.pose.R[7] + axis[8] * k.pose.R[8]));
      nearest = Math.min(nearest, move / 0.12 + turn / 0.3);
    }
    return nearest > 1 || (covered < 0.45 && nearest > 0.25) || (frame.obs.length < 50 && nearest > 0.2);
  }

  #addKeyframe(frame, disparity, dw, dh, { a, b, info }, first = false) {
    const k = { id: this.nextId++, pose: clonePose(frame.pose), pyramid: frame.pyramid, thumb: frame.thumb, imu: frame.imu, obs: [], Rc: new Float64Array(9), tc: [0, 0, 0], angle: 0, mark: -1, hp: new Float64Array(6), hs: 0, gs: 0 };
    for (const o of frame.obs) k.obs.push({ ...o });
    const sorted = Float32Array.from(disparity).sort();
    k.mid = sorted[sorted.length >> 1];
    k.typical = a * k.mid + b;
    k.a = a; k.b = b;
    k.a0 = a; k.b0 = b;
    k.grid = depthGrid(disparity, dw, dh);
    k.first = first;
    // Prior on (a, b) as an information matrix. The first keyframe sets the scale of the world.
    const r = k.typical;
    const tight = 1 / (0.01 * r) ** 2;
    const loose = 1 / (0.5 * r) ** 2;
    k.info = first ? [tight * k.mid * k.mid, tight * k.mid, tight + loose] : [info[0], info[1], info[2]];
    k.sigma = first ? 0.03 : scaleError(k);
    this.keyframes.push(k);
    // New points go where nothing is tracked yet.
    const cell = 20;
    const cols = Math.ceil(this.w / cell);
    const rows = Math.ceil(this.h / cell);
    const taken = new Uint8Array(cols * rows);
    for (const o of frame.obs) taken[((o.v / cell) | 0) * cols + ((o.u / cell) | 0)] = 1;
    for (const c of findFeatures(frame.pyramid[1], cell, cols, rows, taken)) {
      const gu = ((c.u + 0.5) / this.w) * dw - 0.5;
      const gv = ((c.v + 0.5) / this.h) * dh - 0.5;
      const d = sampleGrid(disparity, dw, dh, gu, gv);
      if (d.edge > 0.12) continue;
      const rho = a * d.value + b;
      if (!(rho > 0.08 && rho < 12)) continue;
      const p = {
        id: this.nextId++, host: k, u: c.u, v: c.v, x: (c.u - this.cx) / this.fx, y: (c.v - this.cy) / this.fy,
        d: d.value, rho, prior: rho, own: (SHAPE * rho) ** 2, lever: 1, var: 0, shift: 0, gu: (a * d.gx * dw) / this.w, gv: (a * d.gy * dh) / this.h,
        trust: 0.6, tried: 0, found: 0, seen: 1,
        edge: c.edge, eu: c.eu ?? 0, ev: c.ev ?? 0, nu: 0, nv: 0, ml: 0,
        pu: 0, pv: 0, iz: 0, ju: 0, jv: 0, nx: 0, ny: 0, mu: 0, mv: 0, score: 0, ok: false,
      };
      p.var = p.own + (k.sigma * rho) ** 2;
      this.points.push(p);
    }
    for (const o of k.obs) o.p.seen++;
        return k;
  }

  #prune() {
    this.points = this.points.filter((p) => !(p.dead || (p.tried > 25 && p.trust < 0.12)));
    if (this.keyframes.length > 90) {
      // Drop the keyframe whose surroundings are best covered by others.
      let worst = null;
      let best = Infinity;
      for (const k of this.keyframes.slice(1, -8)) {
        const c = poseCenter(k.pose);
        let near = Infinity;
        for (const q of this.keyframes) {
          if (q === k) continue;
          const e = poseCenter(q.pose);
          const turn = Math.acos(Math.min(1, k.pose.R[6] * q.pose.R[6] + k.pose.R[7] * q.pose.R[7] + k.pose.R[8] * q.pose.R[8]));
          near = Math.min(near, Math.hypot(c[0] - e[0], c[1] - e[1], c[2] - e[2]) + turn);
        }
        if (near < best) { best = near; worst = k; }
      }
      this.keyframes = this.keyframes.filter((k) => k !== worst);
      this.points = this.points.filter((p) => p.host !== worst);
    }
  }

  // ---- refining the map -----------------------------------------------------------------------------------

  /** Hand the recent part of the map to the bundle solver (see bundle.js), here or in a worker. */
  #refine() {
    if (this.refining) { this.refineAgain = true; return; }
    const job = this.#bundleJob();
    if (!job) return;
    if (!this.solveElsewhere) { this.#applyBundle(job, solveBundle(job.data)); return; }
    this.refining = true;
    const era = this.era;
    this.solveElsewhere(job.data).then((result) => {
      this.refining = false;
      if (era !== this.era) return;                             // the map was reset meanwhile
      this.#applyBundle(job, result);
      if (this.refineAgain) { this.refineAgain = false; this.#refine(); }
    }, () => { this.refining = false; });
  }

  #bundleJob() {
    const K = this.keyframes;
    if (K.length < 2) return null;
    const free = K.slice(-WINDOW);
    const index = new Map(free.map((k, i) => [k, i]));
    const slot = new Map();
    for (const k of free) for (const o of k.obs) if (!o.p.dead) slot.set(o.p, []);
    for (const p of this.points) if (index.has(p.host)) slot.set(p, []);
    for (const k of K) for (const o of k.obs) if (o.p.host !== k) slot.get(o.p)?.push(k, o);
    const pts = [];
    let count = 0;
    for (const [p, list] of slot) if (list.length) { pts.push(p); count += list.length / 2; }
    if (pts.length < 10) return null;
    const frames = [...free];
    const frameOf = (k) => {
      let i = index.get(k);
      if (i === undefined) { i = frames.length; index.set(k, i); frames.push(k); }
      return i;
    };
    const n = pts.length;
    const data = {
      free: free.length, frames: 0, fx: this.fx, fy: this.fy, cx: this.cx, cy: this.cy, shape: SHAPE,
      lens: this.#lensPrior(),
      host: new Int32Array(n), ray: new Float64Array(n * 2), net: new Float64Array(n), rho: new Float64Array(n), prior: new Float64Array(n), edge: new Uint8Array(n),
      obsPoint: new Int32Array(count), obsFrame: new Int32Array(count), obs: new Float64Array(count * 5),
    };
    const sightings = [];
    pts.forEach((p, i) => {
      data.host[i] = frameOf(p.host);
      data.ray[i * 2] = p.x; data.ray[i * 2 + 1] = p.y;
      data.net[i] = p.d; data.rho[i] = p.rho; data.prior[i] = p.prior; data.edge[i] = p.edge ? 1 : 0;
      const list = slot.get(p);
      for (let q = 0; q < list.length; q += 2) {
        const o = list[q + 1];
        const j = sightings.length;
        data.obsPoint[j] = i; data.obsFrame[j] = frameOf(list[q]);
        data.obs[j * 5] = o.u; data.obs[j * 5 + 1] = o.v; data.obs[j * 5 + 2] = o.nu; data.obs[j * 5 + 3] = o.nv; data.obs[j * 5 + 4] = o.s * PIXEL;
        sightings.push(o);
      }
    });
    data.frames = frames.length;
    data.R = new Float64Array(frames.length * 9);
    data.t = new Float64Array(frames.length * 3);
    data.map = new Float64Array(frames.length * 7);
    data.locked = new Uint8Array(free.length);
    frames.forEach((k, i) => {
      data.R.set(k.pose.R, i * 9); data.t.set(k.pose.t, i * 3);
      data.map.set([k.a, k.b, k.a0, k.b0, ...k.info], i * 7);
      if (i < free.length && k.first) data.locked[i] = 1;       // the first keyframe defines the world
    });
    return { data, free, pts, sightings, before: pts.map((p) => p.rho) };
  }

  /**
   * Prior for the focal length. Matches in one window share their errors, so the solver would be
   * far too sure of itself; scaling the prior up makes it take several views to be convinced. The
   * further it strays from any real phone lens, the harder it is pulled back.
   */
  #lensPrior() {
    if (!this.lens.info || this.lens.info > 6e4) return { mean: 0, info: 0 };
    const off = Math.log(this.fx / this.lens.start);
    const limit = 0.09;
    const over = Math.abs(off) > limit ? (Math.abs(off) - limit) * Math.sign(off) : 0;
    return { mean: -over, info: this.lens.info * 10 };
  }

  /** The refinement has a better idea of the focal length: adopt it everywhere. */
  #focus(zoom, info) {
    const k = Math.exp(zoom);
    this.fx *= k; this.fy *= k;
    for (const p of this.points) { p.x /= k; p.y /= k; }
    if (this.reference) for (const l of Object.values(this.reference.levels)) for (let i = 0; i < l.n; i++) { l.x[i] /= k; l.y[i] /= k; }
    // Windows overlap, so each one adds only part of what it claims to know.
    this.lens.info += 0.02 * Math.max(0, info - this.lens.info);
    this.onlens?.(this.fx / this.lens.start, 1 / Math.sqrt(this.lens.info));
  }

  #applyBundle({ free, pts, sightings, before, data }, out) {
    free.forEach((k, i) => {
      k.pose.R.set(out.R.subarray(i * 9, i * 9 + 9));
      k.pose.t.set(out.t.subarray(i * 3, i * 3 + 3));
      k.a = out.map[i * 7]; k.b = out.map[i * 7 + 1];
      k.evidence = 0;
    });
    if (out.zoomInfo) this.#focus(out.zoom, out.zoomInfo);
    const misses = new Int32Array(pts.length);
    const total = new Int32Array(pts.length);
    sightings.forEach((o, j) => {
      const i = data.obsPoint[j];
      total[i]++;
      if (out.bad[j]) { misses[i]++; o.drop = true; }
    });
    pts.forEach((p, i) => {
      if (misses[i] > 1 && misses[i] > total[i] / 2) p.dead = true;
      if (p.rho !== before[i] && p.own < out.own[i]) return;    // refined further while we were solving
      p.gu *= out.rho[i] / p.rho; p.gv *= out.rho[i] / p.rho;
      p.rho = out.rho[i]; p.own = out.own[i]; p.lever = out.lever[i];
      p.prior = Math.max(0.04, p.host.a * p.d + p.host.b);
    });
    // Every triangulated point is evidence for its keyframe's scale.
    const recent = new Set(free);
    for (const p of this.points) if (recent.has(p.host) && !p.dead) p.host.evidence += 1 - p.lever;
    for (const k of free) k.sigma = k.first ? 0.02 : Math.min(scaleError(k), Math.max(0.01, 1 / Math.sqrt(1e-9 + k.evidence / (4 * SHAPE * SHAPE))));
    for (const p of this.points) {
      if (!recent.has(p.host)) continue;
      if (p.lever > 0.95) {
        // Only its own keyframe has seen it properly: follow that keyframe's new mapping.
        const next = Math.min(12, Math.max(0.04, p.host.a * p.d + p.host.b));
        p.gu *= next / p.rho; p.gv *= next / p.rho;
        p.rho = next; p.prior = next;
      }
      p.var = p.own + (p.lever * p.host.sigma * p.rho) ** 2;
    }
    for (const k of this.keyframes) k.obs = k.obs.filter((o) => !o.p.dead && !o.drop);
    const k = free[free.length - 1];
    this.affine = { a: k.a, b: k.b };
    // Slow average of how the network's units map to the world.
    this.usual.n++;
    const rate = this.usual.n < 15 ? 1 / (this.usual.n + 5) : 0.004;
    for (const q of ['a', 'b']) this.usual[q] += rate * (k[q] - this.usual[q]);
    this.stats.ba = out.ms;
    this.#prune();
    this.#moveAnchors();
    this.onmap?.();
  }

  // ---- anchors: things placed in the world ---------------------------------------------------------------------

  /**
   * Pin something to a world position. The map keeps improving after an item is placed, so an
   * anchor follows the map points around it: when they shift, it shifts with them.
   */
  addAnchor(position) {
    const anchor = { p: [...position], near: [] };
    this.anchors.push(anchor);
    this.#attach(anchor);
    return anchor;
  }

  removeAnchor(anchor) { this.anchors = this.anchors.filter((a) => a !== anchor); }

  moveAnchor(anchor, position) { anchor.p = [...position]; this.#attach(anchor); }

  #world(p) {
    const { R, t } = p.host.pose;
    const x = p.x / p.rho - t[0];
    const y = p.y / p.rho - t[1];
    const z = 1 / p.rho - t[2];
    return [R[0] * x + R[3] * y + R[6] * z, R[1] * x + R[4] * y + R[7] * z, R[2] * x + R[5] * y + R[8] * z];
  }

  #attach(anchor) {
    const all = [];
    for (const p of this.points) {
      if (p.dead) continue;
      const w = this.#world(p);
      const d = Math.hypot(w[0] - anchor.p[0], w[1] - anchor.p[1], w[2] - anchor.p[2]);
      if (d < 0.9) all.push({ p, w, d });
    }
    all.sort((a, b) => a.d - b.d);
    anchor.near = all.slice(0, 14);
  }

  #moveAnchors() {
    for (const a of this.anchors) {
      const alive = a.near.filter((n) => !n.p.dead && this.keyframes.includes(n.p.host));
      let sw = 0;
      const m = [0, 0, 0];
      for (const n of alive) {
        const w = this.#world(n.p);
        const k = 1 / (0.12 + n.d) ** 2;
        for (let i = 0; i < 3; i++) m[i] += k * (w[i] - n.w[i]);
        n.w = w;
        sw += k;
      }
      if (sw) for (let i = 0; i < 3; i++) a.p[i] += m[i] / sw;
      a.near = alive;
      if (alive.length < 6) this.#attach(a);
    }
  }
}

// ---- helpers shared with the app -----------------------------------------------------------------------------

/** Bilinear sample of the depth network's output, with its slope and how close it is to an edge. */
export function sampleGrid(g, w, h, x, y) {
  const cx = Math.min(w - 2.001, Math.max(1, x));
  const cy = Math.min(h - 2.001, Math.max(1, y));
  const ix = cx | 0;
  const iy = cy | 0;
  const fx = cx - ix;
  const fy = cy - iy;
  const i = iy * w + ix;
  const value = (1 - fy) * ((1 - fx) * g[i] + fx * g[i + 1]) + fy * ((1 - fx) * g[i + w] + fx * g[i + w + 1]);
  let lo = Infinity;
  let hi = -Infinity;
  const R = 3;
  for (let b = -R; b <= R; b += 1) for (let a = -R; a <= R; a += 1) {
    const q = g[Math.min(h - 1, Math.max(0, iy + b)) * w + Math.min(w - 1, Math.max(0, ix + a))];
    if (q < lo) lo = q;
    if (q > hi) hi = q;
  }
  const x0 = Math.max(0, ix - 2); const x1 = Math.min(w - 1, ix + 3);
  const y0 = Math.max(0, iy - 2); const y1 = Math.min(h - 1, iy + 3);
  const gx = (g[iy * w + x1] - g[iy * w + x0]) / (x1 - x0);
  const gy = (g[y1 * w + ix] - g[y0 * w + ix]) / (y1 - y0);
  // A slanted plane changes steadily; an edge changes more than its own slope explains.
  const explained = (Math.abs(gx) + Math.abs(gy)) * 2 * R;
  const edge = Math.max(0, hi - lo - explained * 1.3) / Math.max(0.2, value + 0.6);
  return { value, gx, gy, edge };
}

/**
 * The best corner and the best edge in each free cell, at half resolution. Corners pin a position
 * down fully; edges only sideways, but plain rooms have far more of them.
 */
export function findFeatures(level, cell, cols, rows, taken, limit = 320) {
  const { d, w, h } = level;
  const cells = cols * rows;
  const corner = new Float32Array(cells);
  const cornerAt = new Int32Array(cells).fill(-1);
  const edge = new Float32Array(cells);
  const edgeAt = new Int32Array(cells).fill(-1);
  const angle = new Float32Array(cells);
  const n = w * h;
  const xx = new Float32Array(n);
  const xy = new Float32Array(n);
  const yy = new Float32Array(n);
  for (let y = 1; y < h - 1; y++) for (let x = 1, i = y * w + 1; x < w - 1; x++, i++) {
    const gx = d[i + 1] - d[i - 1];
    const gy = d[i + w] - d[i - w];
    xx[i] = gx * gx; xy[i] = gx * gy; yy[i] = gy * gy;
  }
  const margin = 7;
  for (let y = margin; y < h - margin; y++) {
    const row = ((y * 2) / cell | 0) * cols;
    for (let x = margin; x < w - margin; x++) {
      const c = row + ((x * 2) / cell | 0);
      if (taken[c]) continue;
      const i = y * w + x;
      if (xx[i] + yy[i] < 60 && xx[i + 1] + yy[i + 1] < 60) continue;
      let a = 0; let b = 0; let e = 0;
      for (let v = -2; v <= 2; v++) {
        const o = i + v * w;
        a += xx[o - 2] + xx[o - 1] + xx[o] + xx[o + 1] + xx[o + 2];
        b += xy[o - 2] + xy[o - 1] + xy[o] + xy[o + 1] + xy[o + 2];
        e += yy[o - 2] + yy[o - 1] + yy[o] + yy[o + 1] + yy[o + 2];
      }
      const q = Math.sqrt((a - e) * (a - e) + 4 * b * b);
      const s = (a + e - q) / 2;
      if (s > corner[c]) { corner[c] = s; cornerAt[c] = i; }
      if (q > edge[c]) { edge[c] = q; edgeAt[c] = i; angle[c] = Math.atan2(2 * b, a - e) / 2; }
    }
  }
  const corners = [];
  const edges = [];
  for (let c = 0; c < cells; c++) {
    if (cornerAt[c] >= 0 && corner[c] > 900) corners.push({ u: (cornerAt[c] % w) * 2 + 0.5, v: ((cornerAt[c] / w) | 0) * 2 + 0.5, s: corner[c], edge: false });
    if (edgeAt[c] >= 0 && edge[c] > 7000 && corner[c] < 0.35 * edge[c]) {
      edges.push({ u: (edgeAt[c] % w) * 2 + 0.5, v: ((edgeAt[c] / w) | 0) * 2 + 0.5, s: edge[c], edge: true, eu: Math.cos(angle[c]), ev: Math.sin(angle[c]) });
    }
  }
  corners.sort((a, b) => b.s - a.s);
  edges.sort((a, b) => b.s - a.s);
  return [...corners.slice(0, limit * 0.65), ...edges.slice(0, limit * 0.5)].slice(0, limit);
}

/**
 * First guess at scale and offset, before any motion. The network's values are inverse depth up to
 * an unknown scale and offset. With the right offset, floors come out level and walls upright, so
 * try a range and keep the one where flat surfaces agree best with gravity. The scale then comes
 * from how high a phone is usually held above the floor.
 *
 * @param down  gravity in camera axes, or null if the motion sensors are off. Then the phone's tilt
 *              is part of the search and comes back as `pitch` (radians, positive = looking down).
 */
export function bootstrapDepth(disparity, dw, dh, cam, down) {
  const gw = dw >= dh ? 48 : 36;
  const gh = Math.round((gw * dh) / dw);
  const n = gw * gh;
  const g = new Float32Array(n);
  const rx = new Float32Array(n);
  const ry = new Float32Array(n);
  for (let y = 0; y < gh; y++) for (let x = 0; x < gw; x++) {
    const i = y * gw + x;
    // average a few samples per cell
    let sum = 0;
    for (let k = 0; k < 4; k++) sum += sampleFast(disparity, dw, dh, ((x + (k & 1 ? 0.75 : 0.25)) / gw) * dw - 0.5, ((y + (k & 2 ? 0.75 : 0.25)) / gh) * dh - 0.5);
    g[i] = sum / 4;
    rx[i] = (((x + 0.5) / gw) * cam.w - 0.5 - cam.cx) / cam.fx;
    ry[i] = (((y + 0.5) / gh) * cam.h - 0.5 - cam.cy) / cam.fy;
  }
  const flat = new Float32Array(n);
  let flatSum = 1e-6;
  for (let y = 1; y < gh - 1; y++) for (let x = 1; x < gw - 1; x++) {
    const i = y * gw + x;
    const bend = Math.abs(g[i + 1] + g[i - 1] + g[i + gw] + g[i - gw] - 4 * g[i]) / (g[i] + 1);
    flat[i] = Math.exp(-((bend / 0.03) ** 2));
    flatSum += flat[i];
  }
  const N = new Float32Array(n * 3);
  const normals = (shift) => {
    for (let y = 1; y < gh - 1; y++) for (let x = 1; x < gw - 1; x++) {
      const i = y * gw + x;
      const zl = 1 / Math.max(0.02, g[i - 1] + shift);
      const zr = 1 / Math.max(0.02, g[i + 1] + shift);
      const zt = 1 / Math.max(0.02, g[i - gw] + shift);
      const zb = 1 / Math.max(0.02, g[i + gw] + shift);
      const a0 = rx[i + 1] * zr - rx[i - 1] * zl; const a1 = ry[i + 1] * zr - ry[i - 1] * zl; const a2 = zr - zl;
      const b0 = rx[i + gw] * zb - rx[i - gw] * zt; const b1 = ry[i + gw] * zb - ry[i - gw] * zt; const b2 = zb - zt;
      const n0 = a1 * b2 - a2 * b1; const n1 = a2 * b0 - a0 * b2; const n2 = a0 * b1 - a1 * b0;
      const l = 1 / (Math.hypot(n0, n1, n2) + 1e-12);
      N[i * 3] = n0 * l; N[i * 3 + 1] = n1 * l; N[i * 3 + 2] = n2 * l;
    }
  };
  const tilts = [];
  if (down) tilts.push({ d: down, pitch: 0, bias: 0 });
  else for (let deg = -40; deg <= 70; deg += 5) {
    const q = (deg * Math.PI) / 180;
    tilts.push({ d: [0, Math.cos(q), Math.sin(q)], pitch: q, bias: -0.06 * ((deg - 18) / 30) ** 2 });
  }
  let best = { score: -Infinity, shift: 2, tilt: tilts[0] };
  const W = 0.0075;                                            // about seven degrees, in 1 - cos
  for (let k = 0; k < 34; k++) {
    const shift = 0.05 + 0.15 * k;
    const usual = -0.15 * (Math.log((shift + 0.5) / 2.5) / 0.5) ** 2;
    normals(shift);
    for (const tilt of tilts) {
      const { d } = tilt;
      let score = 0;
      for (let y = 1; y < gh - 1; y++) for (let x = 1; x < gw - 1; x++) {
        const i = y * gw + x;
        const c = Math.abs(N[i * 3] * d[0] + N[i * 3 + 1] * d[1] + N[i * 3 + 2] * d[2]);
        const level = 1 - (1 - c) / W;                          // floors and tables
        const upright = 1 - (c * c) / (2 * W);                  // walls
        if (level > 0) score += flat[i] * level * level;
        else if (upright > 0) score += 0.7 * flat[i] * upright * upright;
      }
      score = score / flatSum + usual + tilt.bias;
      if (score > best.score) best = { score, shift, tilt };
    }
  }
  // Scale, from the lowest level surface if there is one, else from what the network usually means.
  const { shift, tilt } = best;
  const d = tilt.d;
  normals(shift);
  const heights = [];
  for (let y = 1; y < gh - 1; y++) for (let x = 1; x < gw - 1; x++) {
    const i = y * gw + x;
    const c = Math.abs(N[i * 3] * d[0] + N[i * 3 + 1] * d[1] + N[i * 3 + 2] * d[2]);
    if (c < 0.97 || flat[i] < 0.5) continue;
    const h = (rx[i] * d[0] + ry[i] * d[1] + d[2]) / Math.max(0.02, g[i] + shift);
    if (h > 0) heights.push(h);
  }
  const TYPICAL = 0.16;
  let a = TYPICAL;
  if (heights.length > n * 0.05) {
    heights.sort((p, q) => p - q);
    const low = heights[Math.floor(heights.length * 0.8)];
    const near = heights.filter((h) => Math.abs(h - low) < 0.12 * low);
    const byFloor = near[near.length >> 1] / 1.32;
    if (Math.abs(Math.log(byFloor / TYPICAL)) < 0.75) {
      const w1 = 1 / 0.16 ** 2;
      const w2 = 1 / 0.35 ** 2;
      a = Math.exp((Math.log(byFloor) * w1 + Math.log(TYPICAL) * w2) / (w1 + w2));
    }
  }
  return { a, b: a * shift, pitch: tilt.pitch };
}

/** A coarse copy of the network's depth without the cells that straddle an edge (those are 0). */
function depthGrid(g, w, h) {
  const step = 6;
  const gw = Math.floor(w / step);
  const gh = Math.floor(h / step);
  const d = new Float32Array(gw * gh);
  for (let y = 0; y < gh; y++) for (let x = 0; x < gw; x++) {
    const cx = x * step + (step >> 1);
    const cy = y * step + (step >> 1);
    const i = cy * w + cx;
    const l = g[i - 3]; const r = g[Math.min(i + 3, g.length - 1)];
    const t = g[Math.max(0, i - 3 * w)]; const b = g[Math.min(g.length - 1, i + 3 * w)];
    const bend = Math.abs(l + r - 2 * g[i]) + Math.abs(t + b - 2 * g[i]);
    d[y * gw + x] = bend > 0.05 * (g[i] + 1) ? 0 : Math.max(1e-4, g[i]);
  }
  return { d, gw, gh, step, w, h };
}

function sampleFast(g, w, h, x, y) {
  const cx = Math.min(w - 1.001, Math.max(0, x));
  const cy = Math.min(h - 1.001, Math.max(0, y));
  const ix = cx | 0;
  const iy = cy | 0;
  const fx = cx - ix;
  const fy = cy - iy;
  const i = iy * w + ix;
  return (1 - fy) * ((1 - fx) * g[i] + fx * g[i + 1]) + fy * ((1 - fx) * g[i + w] + fx * g[i + w + 1]);
}
