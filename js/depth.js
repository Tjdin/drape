// Gets the depth network ready: download once, keep it, run it on the graphics chip if the browser
// lets us and on the processor if not.

import { testCard, markCard } from './testcard.js';

const MODEL = new URL('../model/depth-small-q8.bin', import.meta.url).href;
const MODEL_BYTES = 25657664;
const SHELF = 'drape-model-1';

async function fetchModel(onProgress) {
  const response = await fetch(MODEL);
  if (!response.ok) throw new Error(`The depth model didn't download (${response.status})`);
  const all = new Uint8Array(MODEL_BYTES);
  let at = 0;
  const reader = response.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (at + value.length > MODEL_BYTES) throw new Error('The depth model is not the size it should be');
    all.set(value, at);
    at += value.length;
    onProgress(at / MODEL_BYTES, false);
  }
  if (at !== MODEL_BYTES) throw new Error('The depth model download was cut short');
  return all;
}

async function download(onProgress) {
  let shelf = null;
  try {
    shelf = await caches.open(SHELF);
    const kept = await shelf.match(MODEL);
    if (kept) {
      const b = await kept.arrayBuffer();
      if (b.byteLength === MODEL_BYTES) { onProgress(1, true); return b; }
      await shelf.delete(MODEL);
    }
  } catch { shelf = null; }                                      // private browsing: just download it
  const all = await (globalThis.drapeModel ?? fetchModel)(onProgress);
  // Keep it for next time, once the start-up rush is over.
  if (shelf) setTimeout(() => shelf.put(MODEL, new Response(all, { headers: { 'content-type': 'application/octet-stream' } })).catch(() => {}), 6000);
  return all.buffer;
}

/** @returns {{ kind, note, run(rgba), size(layout) }} */
export async function loadDepth({ onProgress, layout, force }) {
  const file = await download(onProgress);
  const reasons = [];
  // Half precision is twice as fast. If this phone gets it wrong, full precision may still be right.
  for (const half of force === 'cpu' ? [] : [true, false]) {
    let engine;
    try {
      const { DepthGPU } = await import('./depth-gpu.js');
      engine = await DepthGPU.create(file, { half });
      if (half && !engine.f16) reasons.push('no half precision');
      await engine.setGrid(layout.grid.w, layout.grid.h);
      const from = performance.now();
      const late = new Promise((_, no) => { setTimeout(() => no(new Error('took too long')), 20000); });
      const seen = await Promise.race([engine.run(testCard(engine.width, engine.height)), late]);
      const took = performance.now() - from;
      const off = markCard(seen, engine.outWidth, engine.outHeight);
      if (!(off < 0.03)) throw new Error(`wrong answers (${(off * 100).toFixed(1)}% off)`);
      if (took > 4000) throw new Error('slower than the processor');
      const it = engine;
      return {
        kind: 'gpu',
        note: [it.info || 'gpu', it.f16 ? 'half precision' : 'full precision', `${(off * 100).toFixed(2)}% off`, ...reasons].join(', '),
        tall: layout.tall,
        get lost() { return it.lost; },
        async run(rgba) { return { value: await it.run(rgba), w: it.outWidth, h: it.outHeight }; },
        async setLayout(l) { await it.setGrid(l.grid.w, l.grid.h); this.tall = l.tall; },
        input: (l) => l.grid,
        destroy: () => it.destroy(),
      };
    } catch (e) {
      reasons.push(`${half ? 'half' : 'full'} precision: ${e.message}`);
      const wasHalf = engine?.f16;
      engine?.destroy();
      if (!engine || (half && !wasHalf) || /slower|too long/.test(e.message)) break;   // the other kind won't do better
    }
  }
  const { DepthCPU } = await import('./depth-cpu.js');
  const engine = await DepthCPU.create(file);
  engine.tall = layout.tall;
  engine.note = reasons.join('; ') || 'by request';
  return engine;
}
