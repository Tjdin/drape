// The main thread's side of map-worker.js: ask questions, get promises.

export class Room {
  constructor() {
    this.worker = new Worker(new URL('./map-worker.js', import.meta.url), { type: 'module' });
    this.waiting = new Map();
    this.next = 1;
    this.fusing = 0;
    this.epoch = 0;                                              // goes up when the scan is wiped
    this.worker.onmessage = ({ data }) => {
      if (data.epoch !== undefined && data.epoch !== this.epoch) return;      // from before the wipe
      if (data.type === 'reply') {
        this.waiting.get(data.id)?.(data.value);
        this.waiting.delete(data.id);
      } else if (data.type === 'fused') {
        this.fusing--;
        this.fuseMs = data.ms;
      } else this[`on${data.type}`]?.(data);
    };
    this.worker.onerror = (e) => this.onfail?.(e.message || 'The mapping worker stopped');
  }

  #ask(message, transfer) {
    return new Promise((resolve) => {
      const id = this.next++;
      this.waiting.set(id, resolve);
      this.worker.postMessage({ ...message, id }, transfer);
    });
  }

  solve(job) { return this.#ask({ type: 'bundle', job }); }
  surface(from, dir) { return this.#ask({ type: 'surface', from, dir }); }
  probe(from, dirs) { return this.#ask({ type: 'probe', from, dirs }); }
  balls(dt) { return this.#ask({ type: 'balls', dt }); }
  throwBall(ball) { this.worker.postMessage({ type: 'throwBall', ball }); }
  clearBalls() { this.worker.postMessage({ type: 'clearBalls' }); }
  fuse(frame) { this.fusing++; this.worker.postMessage({ type: 'fuse', ...frame }, [frame.rgb.buffer]); }
  reset() { this.epoch++; this.worker.postMessage({ type: 'reset', epoch: this.epoch }); }
}
