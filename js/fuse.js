// Turns the network's output into a metric depth map that is safe to blend into the room.

/**
 * depth = 1 / (a * value + b), with the pixels around outlines dropped: there the network slides
 * smoothly from the near thing to the far one, and those in-between depths belong to nothing.
 */
export function toMetres(value, w, h, a, b, out = new Float32Array(w * h)) {
  for (let i = 0; i < out.length; i++) {
    const q = a * value[i] + b;
    out[i] = q > 0.02 ? 1 / q : 0;
  }
  return out;
}

export function dropOutlines(z, w, h, out = new Float32Array(w * h)) {
  for (let y = 0; y < h; y++) {
    const u = y > 1 ? -2 * w : 0;
    const d = y < h - 2 ? 2 * w : 0;
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      const c = z[i];
      const l = z[x > 1 ? i - 2 : i];
      const r = z[x < w - 2 ? i + 2 : i];
      const t = z[i + u];
      const b = z[i + d];
      // Inverse depth is linear across a plane, so a flat wall seen at an angle passes this test.
      const ic = 1 / c;
      const bend = Math.max(Math.abs(1 / l + 1 / r - 2 * ic), Math.abs(1 / t + 1 / b - 2 * ic));
      const step = Math.max(Math.abs(1 / l - ic), Math.abs(1 / r - ic), Math.abs(1 / t - ic), Math.abs(1 / b - ic));
      out[i] = bend > 0.035 * ic || step > 0.12 * ic ? 0 : c;
    }
  }
  return out;
}
