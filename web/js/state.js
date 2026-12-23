// Danh sách ảnh và thiết lập dùng chung cho các phần của trang.
import { iou } from './detector.js';
import * as engine from './engine.js';

export const state = { skips: [], items: [], current: null, thorough: true, mode: 'auto', conf: {}, config: null };
const listeners = new Set();
export const onChange = f => listeners.add(f);
export const changed = what => listeners.forEach(f => f(what));

export const recommended = mode => (state.thorough ? state.config?.conf : state.config?.conf_fast)?.[mode] ?? 0.3;
export const threshold = item => { const m = item?.result?.mode || 'closeup'; return state.conf[m] ?? recommended(m); };
// Bo chuẩn: vị trí người dùng xác nhận là không phải lỗi. Chỉ dùng cho ảnh cả bo, vì các ảnh đó chụp cùng một khung.
export const skipped = (item, d) => item.result.mode === 'board' && state.skips.some(s => s.cls === d.cls && iou(s.box, d.box) >= 0.3);
export const shown = item => (item?.result?.detections || []).filter(d => d.score >= threshold(item) && !skipped(item, d));

export async function pixels(item) {
  if (!item.image) {
    const bitmap = await createImageBitmap(await item.blob());
    const k = Math.min(1, 2400 / Math.max(bitmap.width, bitmap.height));      // ảnh điện thoại rất lớn, thu lại cho nhẹ
    item.image = k < 1 ? await createImageBitmap(bitmap, { resizeWidth: Math.round(bitmap.width * k), resizeHeight: Math.round(bitmap.height * k), resizeQuality: 'high' }) : bitmap;
  }
  return item.image;
}

const pending = new Map();
let round = 0;                                              // tăng khi đổi cách quét, để bỏ kết quả của thiết lập cũ
export async function analyse(item, onTile) {
  if (item.result) return item.result;
  if (pending.has(item)) return pending.get(item);
  const mine = round;
  const work = (async () => {
    const image = await pixels(item);
    await ready;
    document.getElementById('board').classList.add('busy');
    try {
      const result = await engine.inspect(image, { mode: state.mode, thorough: state.thorough, onTile });
      if (mine !== round) return await analyse(item, onTile);
      return item.result = result;
    } finally { if (pending.get(item) === work) pending.delete(item); if (!pending.size) document.getElementById('board').classList.remove('busy'); }
  })();
  pending.set(item, work);
  return work;
}

let markReady, markFailed;
export const ready = new Promise((a, b) => { markReady = a; markFailed = b; });
ready.catch(() => {});
export async function boot(onProgress) {
  try { const info = await engine.start(onProgress); state.config = info.config; state.thorough = info.speed * 64 < 12000; markReady(info); return info; }
  catch (e) { markFailed(e); throw e; }
}

export const fromFiles = files => [...files].filter(f => f.type.startsWith('image/'))
  .map(f => ({ name: f.name || 'Ảnh vừa dán', url: URL.createObjectURL(f), blob: async () => f }));
export const invalidate = () => { round++; pending.clear(); state.items.forEach(i => { i.result = null; }); };
export const csvCell = v => /[",\n]/.test(v) ? `"${String(v).replace(/"/g, '""')}"` : v;
export const fileBase = name => name.replace(/\.\w+$/, '').replace(/[^\p{L}\d_-]+/gu, '_') || 'anh';
