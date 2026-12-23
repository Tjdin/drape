// Everything that would make the camera view stutter if it ran next to it: blending depth into the
// room, rebuilding the mesh, refining the map, bouncing balls.

import { Mapper } from './mapper.js';
import { solveBundle } from './bundle.js';
import { toMetres, dropOutlines } from './fuse.js';

const map = new Mapper({ voxel: 0.05 });
let epoch = 0;

// What the room looks like in every direction, painted from the camera as it turns. Shiny things reflect it.
const EW = 512;
const EH = 256;
const around = { rgb: new Float32Array(EW * EH * 3), seen: new Float32Array(EW * EH), mean: [0.6, 0.6, 0.6], painted: 0, sent: 0 };

function paintAround({ rgb, w, h, fx, fy, cx, cy, R }) {
  let r = 0; let g = 0; let b = 0;
  for (let i = 0; i < rgb.length; i += 30) { r += rgb[i]; g += rgb[i + 1]; b += rgb[i + 2]; }
  const n = Math.ceil(rgb.length / 30) * 255;
  const k = around.painted ? 0.1 : 1;
  [r / n, g / n, b / n].forEach((v, i) => { around.mean[i] += k * (v - around.mean[i]); });
  for (let y = 0; y < EH; y++) {
    const lat = (0.5 - (y + 0.5) / EH) * Math.PI;
    const Y = Math.sin(lat);
    const c = Math.cos(lat);
    for (let x = 0; x < EW; x++) {
      const lon = ((x + 0.5) / EW - 0.5) * 2 * Math.PI;
      const X = c * Math.cos(lon);
      const Z = c * Math.sin(lon);
      const pz = R[6] * X + R[7] * Y + R[8] * Z;
      if (pz < 0.55) continue;
      const u = Math.round((fx * (R[0] * X + R[1] * Y + R[2] * Z)) / pz + cx);
      const v = Math.round((fy * (R[3] * X + R[4] * Y + R[5] * Z)) / pz + cy);
      if (u < 0 || v < 0 || u >= w || v >= h) continue;
      const o = y * EW + x;
      const p = (v * w + u) * 3;
      const a = around.seen[o] ? 0.3 : 1;
      around.seen[o] = 1;
      for (let q = 0; q < 3; q++) around.rgb[o * 3 + q] += a * (rgb[p + q] / 255 - around.rgb[o * 3 + q]);
    }
  }
  around.painted++;
}

/** Fill the directions we haven't looked in yet with a soft continuation of what we have. */
function readAround() {
  const out = new Uint8ClampedArray(EW * EH * 4);
  const col = new Float32Array(EH * 4);
  for (let y = 0; y < EH; y++) for (let x = 0; x < EW; x++) {
    const o = y * EW + x;
    if (!around.seen[o]) continue;
    for (let q = 0; q < 3; q++) col[y * 4 + q] += around.rgb[o * 3 + q];
    col[y * 4 + 3]++;
  }
  for (let y = 0; y < EH; y++) {
    const up = 1.12 - 0.35 * (y / EH);
    const n = col[y * 4 + 3];
    const t = n / (n + 60);
    for (let x = 0; x < EW; x++) {
      const o = y * EW + x;
      for (let q = 0; q < 3; q++) {
        const guess = around.mean[q] * up * (1 - t) + (n ? (col[y * 4 + q] / n) * t : 0);
        out[o * 4 + q] = 255 * (around.seen[o] ? around.rgb[o * 3 + q] : guess);
      }
      out[o * 4 + 3] = 255;
    }
  }
  // Soften the joins between what was seen and what was guessed.
  const src = out.slice();
  for (let y = 0; y < EH; y++) for (let x = 0; x < EW; x++) {
    const o = y * EW + x;
    if (around.seen[o]) continue;
    for (let q = 0; q < 3; q++) {
      let s = 0;
      for (let d = -12; d <= 12; d += 3) s += src[(y * EW + ((x + d + EW) % EW)) * 4 + q];
      out[o * 4 + q] = s / 9;
    }
  }
  return out;
}

function sendMesh(limit, time) {
  const chunks = map.remesh(limit, time);
  if (!chunks.length) return;
  const buffers = chunks.flatMap((c) => [c.position.buffer, c.normal.buffer, c.color.buffer, c.born.buffer]);
  postMessage({ type: 'mesh', epoch, chunks, quads: map.quads, floor: map.findFloor(), waiting: map.dirty.size }, buffers);
}

const handlers = {
  bundle({ id, job }) {
    const out = solveBundle(job);
    postMessage({ type: 'reply', id, value: out });
  },

  fuse(m) {
    const started = performance.now();
    const z = dropOutlines(toMetres(m.value, m.w, m.h, m.a, m.b), m.w, m.h);
    map.integrate({ ...m, z });
    if (m.paint) paintAround(m);
    sendMesh(48, m.time);
    postMessage({ type: 'fused', ms: performance.now() - started });
    if (around.painted >= around.sent + (around.sent ? 14 : 3)) {
      around.sent = around.painted;
      const pixels = readAround();
      postMessage({ type: 'around', epoch, pixels, w: EW, h: EH, mean: around.mean }, [pixels.buffer]);
    }
  },

  surface({ id, from, dir }) {
    let value = map.surface(from, dir);
    if (!value && map.floor !== null && dir[1] < -0.05) {
      // Not scanned there yet. If the floor is known, carry it on.
      const s = (map.floor - from[1]) / dir[1];
      if (s > 0.2 && s < 6) value = { point: from.map((v, i) => v + dir[i] * s), normal: [0, 1, 0], kind: 'level', distance: s, guess: true };
    }
    postMessage({ type: 'reply', id, value });
  },

  /** How far the scan is along many rays at once. 0 where nothing is known. */
  probe({ id, from, dirs }) {
    const value = new Float32Array(dirs.length / 3);
    for (let i = 0; i < value.length; i++) value[i] = map.raycast(from, dirs.subarray(i * 3, i * 3 + 3), 7)?.distance ?? 0;
    postMessage({ type: 'reply', id, value });
  },

  throwBall({ ball }) { map.addBall(ball); },
  clearBalls() { map.balls = []; },
  balls({ id, dt }) {
    const value = map.stepBalls(dt);
    postMessage({ type: 'reply', id, value }, [value.buffer]);
  },

  reset(m) {
    epoch = m.epoch;
    map.reset();
    around.seen.fill(0); around.painted = 0; around.sent = 0;
  },
};

onmessage = ({ data }) => {
  handlers[data.type]?.(data);
  // Catch up on any chunks still waiting to be rebuilt once nothing more urgent is queued.
  if (map.dirty.size && data.type !== 'bundle') setTimeout(() => sendMesh(24, data.time ?? 0), 0);
};
