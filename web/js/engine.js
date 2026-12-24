// Cầu nối giữa giao diện và mô hình. Chạy trong Web Worker để trang không bị đứng;
// trình duyệt không hỗ trợ thì chạy ngay trên luồng chính.
import { BOARD, PATCH_MAX } from './detector.js';

let call, seq = 0;
const waiting = new Map();
export let info = null;

function workerCall(worker) {
  worker.onmessage = ({ data: { id, type, value } }) => {
    const w = waiting.get(id);
    if (!w) return;
    if (type === 'progress') return w.onProgress?.(value);
    waiting.delete(id);
    type === 'done' ? w.resolve(value) : w.reject(new Error(value));
  };
  return (type, job, onProgress) => new Promise((resolve, reject) => {
    const id = ++seq;
    waiting.set(id, { resolve, reject, onProgress });
    worker.postMessage({ id, type, job }, job ? [job.pixels.buffer] : []);
  });
}

async function mainThreadCall() {
  const { load } = await import('./runtime.js');
  let runtime;
  return async (type, job, onProgress) => {
    if (type === 'load') { runtime = await load(onProgress); return { config: runtime.config, threads: runtime.threads, speed: runtime.speed }; }
    const t0 = performance.now(), detections = await runtime.detect(job, (i, n, tile, hits) => onProgress?.({ i, n, tile, hits }));
    return { detections, ms: performance.now() - t0 };
  };
}

export async function start(onProgress) {
  try {
    const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
    const failed = new Promise((_, reject) => { worker.onerror = e => reject(new Error(e.message || 'worker')); });
    call = workerCall(worker);
    info = await Promise.race([call('load', null, onProgress), failed]);
  } catch (e) {
    console.warn('Chuyển sang luồng chính:', e.message);
    call = await mainThreadCall();
    info = await call('load', null, onProgress);
  }
  return info;
}

export const autoMode = image => Math.max(image.width, image.height) <= PATCH_MAX ? 'closeup' : 'board';

// Trả về {mode, detections, ms}. Tọa độ box theo tỉ lệ 0-1 của ảnh.
export async function inspect(image, { mode = 'auto', thorough = true, onTile } = {}) {
  if (mode === 'auto') mode = autoMode(image);
  const k = Math.min(1, BOARD / Math.max(image.width, image.height));
  const width = mode === 'board' ? BOARD : Math.round(image.width * k), height = mode === 'board' ? BOARD : Math.round(image.height * k);
  const c = Object.assign(document.createElement('canvas'), { width, height }), g = c.getContext('2d', { willReadFrequently: true });
  g.fillStyle = '#fff'; g.fillRect(0, 0, width, height);
  g.imageSmoothingQuality = 'high';
  g.drawImage(image, 0, 0, width, height);
  const pixels = g.getImageData(0, 0, width, height).data;
  return { mode, thorough, ...await call('detect', { pixels, width, height, mode, thorough }, onTile) };
}
