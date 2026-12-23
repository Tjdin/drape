// The phone's own sense of which way is up and how it is turning.

const RAD = Math.PI / 180;

export class Motion {
  constructor() {
    this.log = [];
    this.active = false;
  }

  /** Must be called straight from a tap: iPhones only show the permission question then. */
  static ask() {
    const E = globalThis.DeviceOrientationEvent;
    if (!E) return Promise.resolve(false);
    if (typeof E.requestPermission !== 'function') return Promise.resolve(true);
    return E.requestPermission().then((r) => r === 'granted', () => false);
  }

  start() {
    addEventListener('deviceorientation', (this.listen = (e) => {
      if (e.alpha === null || e.beta === null || e.gamma === null) return;
      this.active = true;
      this.log.push({ t: e.timeStamp || performance.now(), R: toCamera(e.alpha * RAD, e.beta * RAD, e.gamma * RAD, screenAngle() * RAD) });
      if (this.log.length > 60) this.log.shift();
    }));
  }

  stop() { removeEventListener('deviceorientation', this.listen); this.log = []; this.active = false; }

  /** Camera-to-world rotation at a moment, or null. World: y up. Camera: x right, y down, z forward. */
  at(time) {
    const { log } = this;
    if (!log.length || time - log[log.length - 1].t > 400) return null;
    let i = log.length - 1;
    while (i > 0 && log[i].t > time) i--;
    const next = log[Math.min(i + 1, log.length - 1)];
    return time - log[i].t < next.t - time ? log[i].R : next.R;
  }
}

export function screenAngle() {
  return globalThis.screen?.orientation?.angle ?? globalThis.orientation ?? 0;
}

/** Device angles (Z-X'-Y'') to the rear camera's axes, in a y-up world. */
export function toCamera(a, b, g, turn) {
  const ca = Math.cos(a); const sa = Math.sin(a);
  const cb = Math.cos(b); const sb = Math.sin(b);
  const cg = Math.cos(g); const sg = Math.sin(g);
  // device axes in east-north-up
  const D = [
    ca * cg - sa * sb * sg, -cb * sa, ca * sg + cg * sa * sb,
    cg * sa + ca * sb * sg, ca * cb, sa * sg - ca * cg * sb,
    -cb * sg, sb, cb * cg,
  ];
  // screen may be rotated within the device; then image axes: right, down, out of the back
  const c = Math.cos(turn);
  const s = Math.sin(turn);
  const col = (r, k) => {
    const x = D[r * 3]; const y = D[r * 3 + 1]; const z = D[r * 3 + 2];
    return k === 0 ? c * x - s * y : k === 1 ? -(s * x + c * y) : -z;
  };
  const E = [0, 1, 2].map((r) => [col(r, 0), col(r, 1), col(r, 2)]);
  // east-north-up to x right, y up, z toward the viewer
  return Float64Array.of(...E[0], ...E[2], -E[1][0], -E[1][1], -E[1][2]);
}
