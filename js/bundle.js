// Bundle adjustment: refine recent keyframes, their depth scale and offset, and every point they
// see, all together. Pure numbers in, pure numbers out, so it can run in a worker.
//
// Unknowns per free keyframe (8): pose (v, w) and the mapping  inverse depth = a * network + b.
// Unknown per point (1): inverse depth in the keyframe that first saw it.
// One shared unknown: the focal length, since browsers don't say what lens the phone has.

const V = 8;

/**
 * @param job {
 *   free, frames            number of free keyframes (listed first) and of all keyframes involved
 *   R, t                    world-to-camera poses, 9 and 3 numbers each
 *   map                     a, b, a0, b0, I00, I01, I11 per frame (current value, prior, prior strength)
 *   locked                  1 if the pose must not move
 *   host, ray, net, rho, prior, edge     per point
 *   obsPoint, obsFrame, obs              per observation; obs = u, v, nu, nv, sigma
 *   fx, fy, cx, cy, shape
 *   lens                    { mean, info }: prior on focal length relative to fx; info 0 = keep it fixed
 * }
 * @returns { R, t, map, rho, own, lever, bad, zoom, zoomInfo, ms } refined values, uncertainty and a flag per observation
 */
export function solveBundle(job) {
  const started = performance.now();
  const { free, frames, locked, host, net, prior, edge, obsPoint, obsFrame, obs, cx, cy, shape } = job;
  const lens = job.lens ?? { mean: 0, info: 0 };
  let zoom = 0;                                                 // log of focal length over the starting one
  let fx = job.fx;
  let fy = job.fy;
  const ray = Float64Array.from(job.ray);
  const focus = (z) => {
    const k = Math.exp(z - zoom);
    zoom = z;
    fx *= k; fy *= k;
    for (let i = 0; i < ray.length; i++) ray[i] /= k;
  };
  let R = Float64Array.from(job.R);
  let t = Float64Array.from(job.t);
  let map = Float64Array.from(job.map);
  let rho = Float64Array.from(job.rho);
  const points = host.length;
  const count = obsPoint.length;
  const n = free * V + 1;
  const Z0 = n - 1;                                             // the lens is the last unknown

  // Observations arrive sorted by point; remember where each point's begin.
  const begin = new Int32Array(points + 1);
  for (let i = 0; i < count; i++) begin[obsPoint[i] + 1]++;
  for (let i = 0; i < points; i++) begin[i + 1] += begin[i];

  // Transform from host keyframe to observing keyframe, for the pairs that occur.
  const pairOf = new Int32Array(count);
  const seen = new Map();
  const pairs = [];
  for (let i = 0; i < count; i++) {
    const key = obsFrame[i] * frames + host[obsPoint[i]];
    let q = seen.get(key);
    if (q === undefined) { q = pairs.length; seen.set(key, q); pairs.push(obsFrame[i], host[obsPoint[i]]); q /= 2; seen.set(key, q); }
    pairOf[i] = q;
  }
  const rel = new Float64Array((pairs.length / 2) * 12);
  const relate = () => {
    for (let q = 0; q < pairs.length / 2; q++) {
      const k = pairs[q * 2];
      const h = pairs[q * 2 + 1];
      const o = q * 12;
      for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
        rel[o + r * 3 + c] = R[k * 9 + r * 3] * R[h * 9 + c * 3] + R[k * 9 + r * 3 + 1] * R[h * 9 + c * 3 + 1] + R[k * 9 + r * 3 + 2] * R[h * 9 + c * 3 + 2];
      }
      for (let r = 0; r < 3; r++) rel[o + 9 + r] = t[k * 3 + r] - (rel[o + r * 3] * t[h * 3] + rel[o + r * 3 + 1] * t[h * 3 + 1] + rel[o + r * 3 + 2] * t[h * 3 + 2]);
    }
  };

  const cost = () => {
    let e = 0;
    for (let p = 0; p < points; p++) {
      const x = ray[p * 2];
      const y = ray[p * 2 + 1];
      const r = rho[p];
      for (let i = begin[p]; i < begin[p + 1]; i++) {
        const o = pairOf[i] * 12;
        const Z = rel[o + 6] * x + rel[o + 7] * y + rel[o + 8] + r * rel[o + 11];
        if (Z < 0.05) { e += 9; continue; }
        const j = i * 5;
        const ru = obs[j] - ((fx * (rel[o] * x + rel[o + 1] * y + rel[o + 2] + r * rel[o + 9])) / Z + cx);
        const rv = obs[j + 1] - ((fy * (rel[o + 3] * x + rel[o + 4] * y + rel[o + 5] + r * rel[o + 10])) / Z + cy);
        const q = (edge[p] ? Math.abs(obs[j + 2] * ru + obs[j + 3] * rv) : Math.sqrt(ru * ru + rv * rv)) / obs[j + 4];
        e += q < 1.5 ? 0.5 * q * q : 1.5 * (q - 0.75);
      }
      const m = host[p] * 7;
      const d = (r - map[m] * net[p] - map[m + 1]) / (shape * prior[p]);
      e += 0.5 * Math.log1p(d * d);
    }
    for (let k = 0; k < free; k++) {
      const m = k * 7;
      const da = map[m] - map[m + 2];
      const db = map[m + 1] - map[m + 3];
      e += 0.5 * (map[m + 4] * da * da + 2 * map[m + 5] * da * db + map[m + 6] * db * db);
    }
    return e + 0.5 * lens.info * (zoom - lens.mean) ** 2;
  };

  const S = new Float64Array(n * n);
  const A = new Float64Array(n * n);
  const g = new Float64Array(n);
  const x = new Float64Array(n);
  const Ja = new Float64Array(12);
  const Jb = new Float64Array(12);
  const hrr = new Float64Array(points);
  const br = new Float64Array(points);
  const col = new Float64Array(points * n);
  const used = new Uint8Array(points * free);
  let lambda = 1e-4;
  relate();
  let last = cost();

  /** Add J'WJ blocks for one free keyframe (and its cross terms with the host's). */
  let zu = 0;
  let zv = 0;
  const add = (p, k, J, w, ru, rv, jru, jrv, h) => {
    const base = k * V;
    const c0 = p * n + base;
    used[p * free + k] = 1;
    for (let a = 0; a < 6; a++) {
      const p0 = w * J[a];
      const p1 = w * J[6 + a];
      const row = (base + a) * n + base;
      g[base + a] += p0 * ru + p1 * rv;
      col[c0 + a] += p0 * jru + p1 * jrv;
      const q = p0 * zu + p1 * zv;
      S[(base + a) * n + Z0] += q; S[Z0 * n + base + a] += q;
      for (let c = 0; c < 6; c++) S[row + c] += p0 * J[c] + p1 * J[6 + c];
      if (h >= 0) {
        for (let c = 0; c < 6; c++) {
          const s = p0 * Jb[c] + p1 * Jb[6 + c];
          S[(base + a) * n + h * V + c] += s;
          S[(h * V + c) * n + base + a] += s;
        }
      }
    }
  };

  for (let it = 0; it < 7; it++) {
    S.fill(0); g.fill(0); col.fill(0); used.fill(0);
    for (let p = 0; p < points; p++) {
      const px = ray[p * 2];
      const py = ray[p * 2 + 1];
      const r = rho[p];
      const m = host[p] * 7;
      const w0 = shape * prior[p];
      const d = (r - map[m] * net[p] - map[m + 1]) / w0;
      const wd = 1 / ((1 + d * d) * w0 * w0);
      let H = wd;
      let B = -wd * d * w0;
      const h = host[p] < free ? host[p] : -1;
      if (h >= 0) {
        const ia = h * V + 6;
        const c0 = p * n;
        used[p * free + h] = 1;
        col[c0 + ia] -= wd * net[p]; col[c0 + ia + 1] -= wd;
        S[ia * n + ia] += wd * net[p] * net[p]; S[ia * n + ia + 1] += wd * net[p];
        S[(ia + 1) * n + ia] += wd * net[p]; S[(ia + 1) * n + ia + 1] += wd;
        g[ia] += wd * d * w0 * net[p]; g[ia + 1] += wd * d * w0;
      }
      for (let i = begin[p]; i < begin[p + 1]; i++) {
        const o = pairOf[i] * 12;
        const t0 = rel[o + 9]; const t1 = rel[o + 10]; const t2 = rel[o + 11];
        const Z = rel[o + 6] * px + rel[o + 7] * py + rel[o + 8] + r * t2;
        if (Z < 0.05) continue;
        const iZ = 1 / Z;
        const nx = (rel[o] * px + rel[o + 1] * py + rel[o + 2] + r * t0) * iZ;
        const ny = (rel[o + 3] * px + rel[o + 4] * py + rel[o + 5] + r * t1) * iZ;
        const j = i * 5;
        const nu = obs[j + 2]; const nv = obs[j + 3];
        let ru = obs[j] - (fx * nx + cx);
        let rv = obs[j + 1] - (fy * ny + cy);
        const a = fx * iZ;
        const b = fy * iZ;
        let jru = a * (t0 - nx * t2);
        let jrv = b * (t1 - ny * t2);
        // A longer lens spreads the image out, and narrows the ray the point was first seen along.
        const e0 = -(rel[o] * px + rel[o + 1] * py);
        const e1 = -(rel[o + 3] * px + rel[o + 4] * py);
        const e2 = -(rel[o + 6] * px + rel[o + 7] * py);
        zu = lens.info ? fx * nx + a * (e0 - nx * e2) : 0;
        zv = lens.info ? fy * ny + b * (e1 - ny * e2) : 0;
        if (edge[p]) { ru = nu * ru + nv * rv; rv = 0; jru = nu * jru + nv * jrv; jrv = 0; zu = nu * zu + nv * zv; zv = 0; }
        const s = obs[j + 4];
        const q = Math.sqrt(ru * ru + rv * rv) / s;
        const w = (q < 1.5 ? 1 : 1.5 / q) / (s * s);
        g[Z0] += w * (zu * ru + zv * rv);
        S[Z0 * n + Z0] += w * (zu * zu + zv * zv);
        col[p * n + Z0] += w * (zu * jru + zv * jrv);
        H += w * (jru * jru + jrv * jrv);
        B += w * (jru * ru + jrv * rv);
        const k = obsFrame[i];
        if (h >= 0) {
          // The point moves with its host keyframe: dY = -rho R v + R [ray]x w
          for (let c = 0; c < 3; c++) {
            Jb[c] = -r * a * (rel[o + c] - nx * rel[o + 6 + c]);
            Jb[6 + c] = -r * b * (rel[o + 3 + c] - ny * rel[o + 6 + c]);
          }
          for (let e = 0; e < 2; e++) {
            const f = e ? b : a;
            const z = e ? ny : nx;
            const m0 = f * (rel[o + e * 3] - z * rel[o + 6]);
            const m1 = f * (rel[o + e * 3 + 1] - z * rel[o + 7]);
            const m2 = f * (rel[o + e * 3 + 2] - z * rel[o + 8]);
            Jb[e * 6 + 3] = m1 - m2 * py; Jb[e * 6 + 4] = m2 * px - m0; Jb[e * 6 + 5] = m0 * py - m1 * px;
          }
          if (edge[p]) for (let c = 0; c < 6; c++) { Jb[c] = nu * Jb[c] + nv * Jb[6 + c]; Jb[6 + c] = 0; }
          add(p, h, Jb, w, ru, rv, jru, jrv, -1);
        }
        if (k < free) {
          Ja[0] = a * r; Ja[1] = 0; Ja[2] = -a * nx * r; Ja[3] = -fx * nx * ny; Ja[4] = fx * (1 + nx * nx); Ja[5] = -fx * ny;
          Ja[6] = 0; Ja[7] = b * r; Ja[8] = -b * ny * r; Ja[9] = -fy * (1 + ny * ny); Ja[10] = fy * nx * ny; Ja[11] = fy * nx;
          if (edge[p]) for (let c = 0; c < 6; c++) { Ja[c] = nu * Ja[c] + nv * Ja[6 + c]; Ja[6 + c] = 0; }
          add(p, k, Ja, w, ru, rv, jru, jrv, h);
        }
      }
      H *= 1 + lambda;
      hrr[p] = H; br[p] = B;
      // Fold the point into the keyframe system (Schur complement).
      const inv = 1 / H;
      const c0 = p * n;
      const cz = col[c0 + Z0];
      g[Z0] -= cz * inv * B;
      S[Z0 * n + Z0] -= cz * cz * inv;
      for (let i = 0; i < free; i++) {
        if (!used[p * free + i]) continue;
        for (let u = i * V; u < i * V + V; u++) {
          const f = col[c0 + u] * inv;
          if (f === 0) continue;
          g[u] -= f * B;
          S[u * n + Z0] -= f * cz; S[Z0 * n + u] -= f * cz;
          for (let l = 0; l < free; l++) {
            if (!used[p * free + l]) continue;
            const row = u * n + l * V;
            const cc = c0 + l * V;
            for (let c = 0; c < V; c++) S[row + c] -= f * col[cc + c];
          }
        }
      }
    }
    for (let k = 0; k < free; k++) {
      const m = k * 7;
      const ia = k * V + 6;
      const ib = ia + 1;
      const da = map[m] - map[m + 2];
      const db = map[m + 1] - map[m + 3];
      S[ia * n + ia] += map[m + 4]; S[ia * n + ib] += map[m + 5]; S[ib * n + ia] += map[m + 5]; S[ib * n + ib] += map[m + 6];
      g[ia] -= map[m + 4] * da + map[m + 5] * db;
      g[ib] -= map[m + 5] * da + map[m + 6] * db;
      if (locked[k]) for (let c = 0; c < 6; c++) S[(k * V + c) * (n + 1)] += 1e12;
    }
    S[Z0 * n + Z0] += lens.info || 1e12;
    g[Z0] -= lens.info * (zoom - lens.mean);
    for (let i = 0; i < n; i++) S[i * (n + 1)] += lambda * S[i * (n + 1)] + 1e-6;
    A.set(S); x.set(g);
    if (!cholesky(A, x, n)) { lambda *= 10; continue; }

    const keep = { R: R.slice(), t: t.slice(), map: map.slice(), rho: rho.slice() };
    const keepZoom = zoom;
    for (let k = 0; k < free; k++) {
      const o = k * V;
      nudge(R, t, k, x[o], x[o + 1], x[o + 2], x[o + 3], x[o + 4], x[o + 5]);
      map[k * 7] = Math.max(1e-3, map[k * 7] + x[o + 6]);
      map[k * 7 + 1] += x[o + 7];
    }
    for (let p = 0; p < points; p++) {
      let s = br[p];
      const c0 = p * n;
      for (let i = 0; i < free; i++) if (used[p * free + i]) for (let u = i * V; u < i * V + V; u++) s -= col[c0 + u] * x[u];
      s -= col[c0 + Z0] * x[Z0];
      rho[p] = Math.min(12, Math.max(0.04, rho[p] + s / hrr[p]));
    }
    if (lens.info) focus(zoom + Math.max(-0.05, Math.min(0.05, x[Z0])));
    relate();
    const now = cost();
    if (now > last) {
      ({ R, t, map, rho } = keep);
      if (lens.info) focus(keepZoom);
      relate();
      lambda *= 10;
      if (lambda > 10) break;
    } else {
      lambda = Math.max(1e-7, lambda * 0.2);
      const done = last - now < 2e-3 * last;
      last = now;
      if (done) break;
    }
  }

  // How firmly this window pins the lens down, everything else free to move.
  let zoomInfo = 0;
  if (lens.info) {
    A.set(S); x.fill(0); x[Z0] = 1;
    if (cholesky(A, x, n) && x[Z0] > 0) zoomInfo = 1 / x[Z0];
  }

  // How sure we now are of each point, and which sightings never agreed.
  const own = new Float64Array(points);
  const lever = new Float64Array(points);
  const bad = new Uint8Array(count);
  for (let p = 0; p < points; p++) {
    const r = rho[p];
    const px = ray[p * 2];
    const py = ray[p * 2 + 1];
    const network = 1 / (shape * r) ** 2;
    let info = network;
    for (let i = begin[p]; i < begin[p + 1]; i++) {
      const o = pairOf[i] * 12;
      const Z = rel[o + 6] * px + rel[o + 7] * py + rel[o + 8] + r * rel[o + 11];
      const nx = (rel[o] * px + rel[o + 1] * py + rel[o + 2] + r * rel[o + 9]) / Z;
      const ny = (rel[o + 3] * px + rel[o + 4] * py + rel[o + 5] + r * rel[o + 10]) / Z;
      const j = i * 5;
      let ru = obs[j] - (fx * nx + cx);
      let rv = obs[j + 1] - (fy * ny + cy);
      let ju = (fx / Z) * (rel[o + 9] - nx * rel[o + 11]);
      let jv = (fy / Z) * (rel[o + 10] - ny * rel[o + 11]);
      if (edge[p]) { ru = obs[j + 2] * ru + obs[j + 3] * rv; rv = 0; ju = obs[j + 2] * ju + obs[j + 3] * jv; jv = 0; }
      const s = obs[j + 4] / 0.7;
      if (!(Z > 0.05) || Math.sqrt(ru * ru + rv * rv) > 4 * s) bad[i] = 1;
      else info += (ju * ju + jv * jv) / (s * s);
    }
    own[p] = Math.max((0.004 * r) ** 2, 1 / info);
    lever[p] = network / info;
  }
  return { R, t, map, rho, own, lever, bad, zoom, zoomInfo, ms: performance.now() - started };
}

/** Solve A x = b for symmetric positive A (n x n). Both are overwritten. False if A is singular. */
export function cholesky(A, b, n) {
  for (let i = 0; i < n; i++) {
    for (let j = 0; j <= i; j++) {
      let s = A[i * n + j];
      for (let k = 0; k < j; k++) s -= A[i * n + k] * A[j * n + k];
      if (i === j) {
        if (s <= 1e-12) return false;
        A[i * n + i] = Math.sqrt(s);
      } else A[i * n + j] = s / A[j * n + j];
    }
  }
  for (let i = 0; i < n; i++) {
    let s = b[i];
    for (let k = 0; k < i; k++) s -= A[i * n + k] * b[k];
    b[i] = s / A[i * n + i];
  }
  for (let i = n - 1; i >= 0; i--) {
    let s = b[i];
    for (let k = i + 1; k < n; k++) s -= A[k * n + i] * b[k];
    b[i] = s / A[i * n + i];
  }
  return true;
}

function nudge(R, t, k, v0, v1, v2, x, y, z) {
  const a2 = x * x + y * y + z * z;
  const a = Math.sqrt(a2);
  const s = a < 1e-6 ? 1 - a2 / 6 : Math.sin(a) / a;
  const c = a < 1e-6 ? 0.5 - a2 / 24 : (1 - Math.cos(a)) / a2;
  const E = [
    1 - c * (y * y + z * z), c * x * y - s * z, c * x * z + s * y,
    c * x * y + s * z, 1 - c * (x * x + z * z), c * y * z - s * x,
    c * x * z - s * y, c * y * z + s * x, 1 - c * (x * x + y * y),
  ];
  const o = k * 9;
  const Q = R.slice(o, o + 9);
  for (let r = 0; r < 3; r++) for (let q = 0; q < 3; q++) R[o + r * 3 + q] = E[r * 3] * Q[q] + E[r * 3 + 1] * Q[3 + q] + E[r * 3 + 2] * Q[6 + q];
  const p = k * 3;
  const a0 = t[p]; const a1 = t[p + 1]; const a3 = t[p + 2];
  t[p] = E[0] * a0 + E[1] * a1 + E[2] * a3 + v0;
  t[p + 1] = E[3] * a0 + E[4] * a1 + E[5] * a3 + v1;
  t[p + 2] = E[6] * a0 + E[7] * a1 + E[8] * a3 + v2;
  // keep the rotation square
  let l = Math.hypot(R[o], R[o + 1], R[o + 2]);
  for (let q = 0; q < 3; q++) R[o + q] /= l;
  const d = R[o] * R[o + 3] + R[o + 1] * R[o + 4] + R[o + 2] * R[o + 5];
  for (let q = 0; q < 3; q++) R[o + 3 + q] -= d * R[o + q];
  l = Math.hypot(R[o + 3], R[o + 4], R[o + 5]);
  for (let q = 0; q < 3; q++) R[o + 3 + q] /= l;
  R[o + 6] = R[o + 1] * R[o + 5] - R[o + 2] * R[o + 4];
  R[o + 7] = R[o + 2] * R[o + 3] - R[o] * R[o + 5];
  R[o + 8] = R[o] * R[o + 4] - R[o + 1] * R[o + 3];
}
