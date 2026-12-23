// The start screen: a net falls over something you can't see, and shows you its shape.
// Tap it to drop it over something else.

const N = 46;                                                    // threads each way
const SIZE = 2.5;

const len = (x, y, z) => Math.sqrt(x * x + y * y + z * z);
const box = (x, y, z, cx, cy, cz, hx, hy, hz, r) => {
  const a = Math.abs(x - cx) - hx + r; const b = Math.abs(y - cy) - hy + r; const c = Math.abs(z - cz) - hz + r;
  return len(Math.max(a, 0), Math.max(b, 0), Math.max(c, 0)) + Math.min(Math.max(a, b, c), 0) - r;
};
const ball = (x, y, z, cx, cy, cz, r) => len(x - cx, y - cy, z - cz) - r;
const egg = (x, y, z, cx, cy, cz, a, b, c) => { const k = len((x - cx) / a, (y - cy) / b, (z - cz) / c); return (k - 1) * Math.min(a, b, c); };
const post = (x, y, z, cx, cz, y0, y1, r) => Math.max(Math.hypot(x - cx, z - cz) - r, y0 - y, y - y1);

const FORMS = [
  // an armchair
  (x, y, z) => Math.min(
    box(x, y, z, 0, 0.27, 0.04, 0.5, 0.2, 0.46, 0.09),
    box(x, y, z, 0, 0.62, -0.38, 0.5, 0.42, 0.13, 0.1),
    box(x, y, z, -0.52, 0.4, 0.02, 0.1, 0.3, 0.48, 0.09),
    box(x, y, z, 0.52, 0.4, 0.02, 0.1, 0.3, 0.48, 0.09),
  ),
  // a sitting cat
  (x, y, z) => Math.min(
    egg(x, y, z, 0, 0.3, -0.05, 0.31, 0.36, 0.36), egg(x, y, z, 0, 0.6, 0.04, 0.2, 0.32, 0.2), ball(x, y, z, 0, 0.98, 0.1, 0.205),
    egg(x, y, z, -0.125, 1.18, 0.07, 0.055, 0.12, 0.05), egg(x, y, z, 0.125, 1.18, 0.07, 0.055, 0.12, 0.05), egg(x, y, z, 0, 0.07, 0.36, 0.2, 0.08, 0.13), egg(x, y, z, 0.42, 0.08, 0.02, 0.12, 0.085, 0.36),
  ),
  // a table with a lamp and a stack of books
  (x, y, z) => Math.min(
    box(x, y, z, 0, 0.42, 0, 0.62, 0.035, 0.42, 0.03),
    box(x, y, z, 0.3, 0.52, 0.08, 0.17, 0.07, 0.12, 0.02),
    post(x, y, z, -0.26, -0.06, 0.4, 0.95, 0.03), Math.max(Math.hypot(x + 0.26, z + 0.06) - (0.27 - (y - 0.78) * 0.32), 0.78 - y, y - 1.1),
    post(x, y, z, -0.52, -0.32, 0, 0.42, 0.03), post(x, y, z, 0.52, -0.32, 0, 0.42, 0.03), post(x, y, z, -0.52, 0.32, 0, 0.42, 0.03), post(x, y, z, 0.52, 0.32, 0, 0.42, 0.03),
  ),
];

export class Cloth {
  constructor(canvas) {
    this.canvas = canvas;
    this.pen = canvas.getContext('2d');
    this.p = new Float32Array(N * N * 3);
    this.q = new Float32Array(N * N * 3);
    this.form = -1;
    this.turn = -0.55;
    this.spin = 0;
    this.still = matchMedia('(prefers-reduced-motion: reduce)').matches;
    this.links = [];
    const link = (a, b, k, s) => this.links.push(a, b, k, s);
    const d = SIZE / (N - 1);
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      const i = y * N + x;
      if (x < N - 1) link(i, i + 1, d, 1);
      if (y < N - 1) link(i, i + N, d, 1);
      if (x < N - 1 && y < N - 1) { link(i, i + N + 1, d * Math.SQRT2, 0.28); link(i + 1, i + N, d * Math.SQRT2, 0.28); }
      if (x < N - 2) link(i, i + 2, d * 2, 0.07);
      if (y < N - 2) link(i, i + 2 * N, d * 2, 0.07);
    }
    this.order = Array.from({ length: (N - 1) * (N - 1) }, (_, i) => i);
    this.far = new Float32Array(this.order.length);
    this.next();
    let from = null;
    canvas.addEventListener('pointerdown', (e) => { from = { x: e.clientX, y: e.clientY, turn: this.turn, moved: 0 }; canvas.setPointerCapture(e.pointerId); });
    canvas.addEventListener('pointermove', (e) => {
      if (!from) return;
      from.moved = Math.max(from.moved, Math.hypot(e.clientX - from.x, e.clientY - from.y));
      this.turn = from.turn + (e.clientX - from.x) * 0.008;
      this.wake();
    });
    const up = () => { if (from && from.moved < 8) this.next(); from = null; };
    canvas.addEventListener('pointerup', up);
    canvas.addEventListener('pointercancel', () => { from = null; });
    this.watch = new ResizeObserver(() => { this.fit(); this.draw(); });
    this.watch.observe(canvas);
  }

  next() {
    this.form = (this.form + 1) % FORMS.length;
    const c = Math.cos(0.32);
    const s = Math.sin(0.32);
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      const i = (y * N + x) * 3;
      const u = (x / (N - 1) - 0.5) * SIZE;
      const v = (y / (N - 1) - 0.5) * SIZE;
      this.p[i] = c * u - s * v; this.p[i + 1] = 1.75 + 0.05 * Math.sin(u * 2.3) * Math.cos(v * 2.9) + 0.12 * u; this.p[i + 2] = s * u + c * v;
    }
    this.q.set(this.p);
    this.age = 0;
    if (this.still) { for (let k = 0; k < 420; k++) this.step(1 / 60); this.age = 99; this.fit(); this.draw(); } else this.wake();
  }

  step(dt) {
    const { p, q, links } = this;
    const sdf = FORMS[this.form];
    const air = 0.985;
    for (let i = 0; i < p.length; i += 3) {
      for (let k = 0; k < 3; k++) {
        const v = (p[i + k] - q[i + k]) * air;
        q[i + k] = p[i + k];
        p[i + k] += v + (k === 1 ? -5.2 * dt * dt : 0);
      }
    }
    for (let it = 0; it < 9; it++) {
      for (let l = 0; l < links.length; l += 4) {
        const a = links[l] * 3;
        const b = links[l + 1] * 3;
        const x = p[b] - p[a]; const y = p[b + 1] - p[a + 1]; const z = p[b + 2] - p[a + 2];
        const m = Math.sqrt(x * x + y * y + z * z) + 1e-9;
        const f = ((m - links[l + 2]) / m) * 0.5 * links[l + 3];
        p[a] += x * f; p[a + 1] += y * f; p[a + 2] += z * f;
        p[b] -= x * f; p[b + 1] -= y * f; p[b + 2] -= z * f;
      }
      if (it % 3 !== 2) continue;
      for (let i = 0; i < p.length; i += 3) {
        const gap = 0.018;
        let touch = false;
        const d = sdf(p[i], p[i + 1], p[i + 2]);
        if (d < gap) {
          const e = 0.004;
          const nx = sdf(p[i] + e, p[i + 1], p[i + 2]) - d;
          const ny = sdf(p[i], p[i + 1] + e, p[i + 2]) - d;
          const nz = sdf(p[i], p[i + 1], p[i + 2] + e) - d;
          const m = (gap - d) / (Math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9);
          p[i] += nx * m; p[i + 1] += ny * m; p[i + 2] += nz * m;
          touch = true;
        }
        if (p[i + 1] < gap) { p[i + 1] = gap; touch = true; }
        if (touch) for (let k = 0; k < 3; k++) q[i + k] += (p[i + k] - q[i + k]) * 0.55;       // cloth grips
      }
    }
  }

  fit() {
    const { canvas } = this;
    const r = Math.min(devicePixelRatio || 1, 2);
    this.w = canvas.clientWidth;
    this.h = canvas.clientHeight;
    canvas.width = Math.round(this.w * r);
    canvas.height = Math.round(this.h * r);
    this.r = r;
  }

  draw() {
    const { pen, p, w, h, r, order, far } = this;
    if (!w || !h) return;
    pen.setTransform(r, 0, 0, r, 0, 0);
    pen.clearRect(0, 0, w, h);
    const c = Math.cos(this.turn);
    const s = Math.sin(this.turn);
    const tilt = 0.42;
    const ct = Math.cos(tilt);
    const st = Math.sin(tilt);
    const zoom = Math.min(w / 2.75, h / 2.15);
    const cx = w / 2;
    const cy = h * 0.5 + zoom * 0.5;
    const X = this.sx ??= new Float32Array(N * N);
    const Y = this.sy ??= new Float32Array(N * N);
    const Z = this.sz ??= new Float32Array(N * N);
    for (let i = 0; i < N * N; i++) {
      const x = p[i * 3] * c - p[i * 3 + 2] * s;
      const z = p[i * 3] * s + p[i * 3 + 2] * c;
      const y = p[i * 3 + 1];
      const d = z * ct + y * st;                                 // toward the viewer
      const k = zoom * (5.2 / (5.2 - d));
      X[i] = cx + x * k;
      Y[i] = cy - (y * ct - z * st) * k;
      Z[i] = d;
    }
    const M = N - 1;
    for (let j = 0; j < order.length; j++) { const i = ((j / M) | 0) * N + (j % M); far[j] = Z[i] + Z[i + 1] + Z[i + N] + Z[i + N + 1]; }
    order.sort((a, b) => far[a] - far[b]);
    pen.lineWidth = 0.9;
    pen.lineJoin = 'round';
    pen.strokeStyle = '#2342d8';
    for (const j of order) {
      const i = ((j / M) | 0) * N + (j % M);
      const a = i; const b = i + 1; const d = i + N + 1; const e = i + N;
      const ux = p[d * 3] - p[a * 3]; const uy = p[d * 3 + 1] - p[a * 3 + 1]; const uz = p[d * 3 + 2] - p[a * 3 + 2];
      const vx = p[e * 3] - p[b * 3]; const vy = p[e * 3 + 1] - p[b * 3 + 1]; const vz = p[e * 3 + 2] - p[b * 3 + 2];
      let nx = uy * vz - uz * vy; let ny = uz * vx - ux * vz; let nz = ux * vy - uy * vx;
      const m = Math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9;
      if (ny > 0) { nx = -nx; ny = -ny; nz = -nz; }
      const lit = Math.max(0, Math.min(1, 0.5 + 0.5 * ((-nx * 0.35 - ny * 0.8 - nz * 0.45) / m)));
      const q = 1 - lit;
      pen.fillStyle = `rgb(${Math.round(255 - 62 * q)},${Math.round(255 - 52 * q)},${Math.round(255 - 10 * q)})`;
      pen.beginPath();
      pen.moveTo(X[a], Y[a]); pen.lineTo(X[b], Y[b]); pen.lineTo(X[d], Y[d]); pen.lineTo(X[e], Y[e]); pen.closePath();
      pen.fill();
      pen.stroke();
    }
  }

  wake() {
    if (this.running || this.over) return;
    this.running = true;
    this.fit();
    let last = performance.now();
    let owed = 0;
    let shown = this.turn;
    const loop = (now) => {
      if (this.over) { this.running = false; return; }
      owed = Math.min(0.06, owed + (now - last) / 1000);
      last = now;
      let moved = Math.abs(this.turn - shown) > 1e-4;
      shown = this.turn;
      while (owed >= 1 / 60) {
        owed -= 1 / 60;
        if (this.age < 9) { this.step(1 / 60); this.age += 1 / 60; moved = true; }
      }
      if (moved) this.draw();
      if (this.age >= 9 && !moved) { this.running = false; return; }
      requestAnimationFrame(loop);
    };
    requestAnimationFrame(loop);
  }

  stop() { this.over = true; this.watch.disconnect(); }
}
