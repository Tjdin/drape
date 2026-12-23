// The main thread's side of the processor fallback.

export class DepthCPU {
  static async create(file) {
    const me = new DepthCPU();
    me.worker = new Worker(new URL('./cpu-worker.js', import.meta.url), { type: 'module' });
    await me.#ask({ file });
    return me;
  }

  kind = 'cpu';
  lost = false;

  #ask(message, transfer = []) {
    return new Promise((ok, no) => {
      this.worker.onmessage = ({ data }) => (data.error ? no(new Error(data.error)) : ok(data));
      this.worker.onerror = (e) => no(new Error(e.message || 'The depth worker stopped'));
      this.worker.postMessage(message, transfer);
    });
  }

  /** A smaller picture than the graphics chip gets: about 40% of the work. */
  input(layout) { return (this.grid = layout.tall ? { w: 12, h: 16 } : { w: 16, h: 12 }); }

  async setLayout() { /* the size travels with every picture */ }

  run(rgba) { return this.#ask({ rgba, ...this.grid }, [rgba.buffer]); }
}
