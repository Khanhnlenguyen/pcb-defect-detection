// Nạp ONNX Runtime và mô hình. Dùng được cả trong Web Worker lẫn luồng chính.
import * as ort from '../vendor/ort.wasm.min.mjs';
import { detect } from './detector.js';

const root = new URL('../', import.meta.url);

async function download(url, onProgress) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url} ${r.status}`);
  const total = +r.headers.get('content-length') || 12.7e6, parts = [];
  let got = 0;
  for (const reader = r.body.getReader(); ;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value); got += value.length;
    onProgress(Math.min(1, got / total));
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

export async function load(onProgress) {
  const [config, weights] = await Promise.all([
    fetch(new URL('model/config.json', root)).then(r => r.json()),
    download(new URL('model/pcb10.onnx', root), onProgress),
  ]);
  ort.env.wasm.wasmPaths = new URL('vendor/', root).href;
  const threads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  let session, used = threads;
  for (used of new Set([threads, 1])) {
    ort.env.wasm.numThreads = used;
    try { session = await ort.InferenceSession.create(weights, { executionProviders: ['wasm'] }); break; } catch (e) { if (used === 1) throw e; }
  }
  const run = async tensor => (await session.run({ [session.inputNames[0]]: new ort.Tensor('float32', tensor, [1, 3, config.input, config.input]) }))[session.outputNames[0]];
  // Chạy thử hai lần để biết máy nhanh hay chậm (lần đầu còn khởi tạo nên bỏ qua).
  const blank = new Float32Array(3 * config.input ** 2);
  await run(blank);
  const t0 = performance.now();
  await run(blank);
  return { config, speed: performance.now() - t0, threads: used, detect: (job, onTile) => detect(run, { ...job, side: config.input }, onTile) };
}
