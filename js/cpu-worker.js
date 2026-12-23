import { CpuEngine } from './cpu-engine.js';

let engine;
onmessage = async ({ data }) => {
  try {
    if (data.file) {
      const wasm = await (await fetch(new URL('./kernels.wasm', import.meta.url))).arrayBuffer();
      engine = await CpuEngine.create(data.file, wasm);
      postMessage({ ready: true });
      return;
    }
    engine.setGrid(data.w, data.h);
    const value = engine.run(data.rgba);
    postMessage({ value, w: engine.outWidth, h: engine.outHeight }, [value.buffer]);
  } catch (e) { postMessage({ error: e.message }); }
};
