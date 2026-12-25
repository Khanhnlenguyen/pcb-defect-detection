// Nạp ONNX Runtime và mô hình. Dùng được cả trong Web Worker lẫn luồng chính.
import * as ort from '../vendor/ort.wasm.min.mjs';
import { detect } from './detector.js';

const root = new URL('../', import.meta.url);

// Tải các mô hình cùng lúc, báo tiến độ chung.
async function download(urls, onProgress) {
  const got = urls.map(() => 0), total = urls.map(() => 6.4e6);
  return Promise.all(urls.map(async (url, k) => {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`${url} ${r.status}`);
    total[k] = +r.headers.get('content-length') || total[k];
    const parts = [], sum = v => v.reduce((a, b) => a + b, 0);
    for (const reader = r.body.getReader(); ;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value); got[k] += value.length;
      onProgress(Math.min(1, sum(got) / sum(total)));
    }
    return new Uint8Array(await new Blob(parts).arrayBuffer());
  }));
}

export async function load(onProgress) {
  const config = await fetch(new URL('model/config.json', root)).then(r => r.json());
  const files = config.models || ['pcb10.onnx'];
  const weights = await download(files.map(f => new URL(`model/${f}`, root)), onProgress);
  ort.env.wasm.wasmPaths = new URL('vendor/', root).href;
  const threads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  let sessions, used = threads;
  for (used of new Set([threads, 1])) {
    ort.env.wasm.numThreads = used;
    try {
      sessions = [];
      for (const w of weights) sessions.push(await ort.InferenceSession.create(w, { executionProviders: ['wasm'] }));
      break;
    } catch (e) { if (used === 1) throw e; }
  }
  const run = async (tensor, m = 0) => {
    const s = sessions[m];
    return (await s.run({ [s.inputNames[0]]: new ort.Tensor('float32', tensor, [1, 3, config.input, config.input]) }))[s.outputNames[0]];
  };
  // Chạy thử hai lần để biết máy nhanh hay chậm (lần đầu còn khởi tạo nên bỏ qua).
  const blank = new Float32Array(3 * config.input ** 2);
  for (let m = 0; m < sessions.length; m++) await run(blank, m);
  const t0 = performance.now();
  await run(blank);
  const speed = performance.now() - t0;
  return { config, speed, threads: used, detect: (job, onTile) => detect(run, { ...job, side: config.input, views: config.views?.[job.mode] }, onTile) };
}
