// A small made-up picture and the depth the network should see in it. Graphics drivers sometimes get
// sums wrong without saying so. One look at this card before starting shows whether this one can be trusted.

/** Looking down a hallway with a rug and a box. Whole numbers only, so it's the same on every machine. */
export function testCard(w, h) {
  const out = new Uint8Array(w * h * 4);
  const cx = w >> 1;
  const cy = (h * 9) / 20 | 0;
  for (let y = 0, p = 0; y < h; y++) for (let x = 0; x < w; x++, p += 4) {
    const dx = x - cx;
    const dy = y - cy;
    const sx = (Math.abs(dx) * 384 / w) | 0;                     // 192 at the edge, 40 at the far wall
    const sy = (Math.abs(dy) * 384 / h) | 0;
    const s = Math.max(sx, sy, 40);
    const far = (6000 / s) | 0;                                  // how far down the hall, in steps
    const dark = 70 + ((s * 5) >> 3);
    let r = dark + 60; let g = dark + 54; let b = dark + 40;     // far wall
    if (s > 40) {
      if (sx > sy) { const door = far % 34 < 12 && dy > -((s * h) / 900); r = dark + (door ? 6 : 58); g = dark + (door ? -16 : 52); b = dark + (door ? -40 : 34); }
      else if (dy < 0) { r = dark + 74; g = dark + 74; b = dark + 70; }
      else { const plank = (((dx * 40 / s) | 0) + 64) & 7; r = dark + 22 - (plank ? 0 : 34); g = (r * 3) >> 2; b = r >> 1; if (sx * 2 < s) { r = 170 - (far & 8) * 9; g = 46 + (far & 8) * 5; b = 60; } }
    }
    const bx = x - ((w * 5) >> 3);
    const by = y - ((h * 5) >> 3);
    if (bx > 0 && bx < (w >> 2) && by > 0 && by < (h >> 2)) { const top = by < (h >> 5); r = top ? 214 : 176; g = top ? 176 : 132; b = top ? 124 : 82; if (((bx * 8 / w) | 0) === 1) { r -= 24; g -= 20; } }
    out[p] = r; out[p + 1] = g; out[p + 2] = b; out[p + 3] = 255;
  }
  return out;
}

const SPOTS = 24;                                                // one check every 24 dots each way

export function readSpots(depth, w, h) {
  const out = [];
  for (let y = SPOTS >> 1; y < h; y += SPOTS) for (let x = SPOTS >> 1; x < w; x += SPOTS) out.push(depth[y * w + x]);
  return out;
}

/** Average error against the right answer, as a share of it. */
export function markCard(depth, w, h) {
  const right = w < h ? TALL : WIDE;
  const got = readSpots(depth, w, h);
  let off = 0;
  let all = 0;
  right.forEach((v, i) => { off += Math.abs(v - got[i]); all += v; });
  return off / all;
}

const TALL = [3.055, 2.425, 2.321, 2.305, 2.346, 2.495, 3.008, 1.667, 1.497, 1.464, 1.484, 2.28, 3.047, 1.621, 0.618, 0.562, 1.043, 2.264, 3.083, 1.649, 0.2, 0.141, 0.998, 2.26, 3.108, 1.654, 0.175, 0.106, 0.97, 2.287, 3.101, 1.619, 1.065, 1.052, 2.799, 2.533, 3.109, 2.255, 2.215, 2.224, 2.978, 2.725, 3.491, 3.38, 3.362, 3.338, 3.316, 3.24];
const WIDE = [3.24, 2.651, 2.478, 2.399, 2.38, 2.403, 2.474, 2.763, 3.219, 2.256, 1.435, 1.301, 1.274, 1.281, 1.851, 2.711, 3.259, 2.222, 1.203, 0.239, 0.209, 0.793, 1.749, 2.747, 3.267, 2.218, 1.171, 0.358, 0.319, 0.752, 1.709, 2.77, 3.307, 2.257, 1.735, 1.677, 1.681, 2.832, 3.021, 2.867, 3.402, 3.152, 3.088, 3.073, 3.094, 3.208, 3.257, 3.172];
