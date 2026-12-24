// Phần "Kiểm tra": xem một ảnh, danh sách lỗi, ngưỡng, camera.
import { $, CLASSES, LEVELS, VERDICTS, el, judge, levelOf, pct, save, toast, vn } from './data.js';
import { Viewer, crop, render } from './viewer.js';
import { iou } from './detector.js';
import { beep } from './sound.js';
import * as space from './space.js';
import { analyse, changed, csvCell, fileBase, fromFiles, invalidate, onChange, pixels, recommended, shown, skipped, state, threshold } from './state.js';

const viewer = new Viewer($('canvas'), { onSelect: i => select(i, false) });
let selected = -1, run = 0;

export function select(i, move = true) {
  selected = i; $('skipOne').disabled = i < 0;
  [...$('defects').querySelectorAll('button')].forEach((b, k) => { b.classList.toggle('on', k === i); if (k === i) b.scrollIntoView({ block: 'nearest' }); });
  space.select(i);
  if (move && i >= 0) viewer.focus(i); else viewer.set({ active: i });
}

// Đối chiếu với nhãn thật (chỉ ảnh mẫu mới có): khớp một-một, cùng lớp, IoU từ 0,5.
function score(dets, truth) {
  const left = truth.map(t => ({ cls: t[0], box: t.slice(1) }));
  const hit = [...dets].sort((a, b) => b.score - a.score).filter(d => {
    const k = left.findIndex(t => t.cls === d.cls && iou(t.box, d.box) >= 0.5);
    return k >= 0 && left.splice(k, 1);
  }).length;
  return `Nhãn thật có ${truth.length} lỗi: tìm đúng ${hit}, bỏ sót ${left.length}, báo nhầm ${dets.length - hit}`;
}

function paint() {
  const item = state.current, r = item?.result;
  if (!r) return;
  const dets = shown(item), j = judge(dets), t = threshold(item);
  $('verdict').dataset.verdict = j.verdict;
  $('verdict').replaceChildren(el('strong', { textContent: VERDICTS[j.verdict] }), el('span', { textContent: j.text }));
  $('facts').textContent = [`${item.name}, ${item.image.width} × ${item.image.height} pixel`, `${r.mode === 'board' ? 'quét 16 ô' : 'cận cảnh'} trong ${vn(r.ms / 1000, 1)} giây`].join(', ') + '.' + (item.truth ? ` ${score(dets, item.truth)}.` : '');
  $('defects').replaceChildren(...dets.map((d, i) => {
    const level = levelOf(d.cls), b = el('button', { type: 'button' }), n = el('b', { textContent: i + 1 });
    n.style.background = LEVELS[level].color;
    b.append(n, crop(item.image, d.box), el('span', {}, CLASSES[d.cls].name, el('small', { textContent: LEVELS[level].name })), el('em', { textContent: pct(d.score) }));
    b.onclick = () => select(i);
    return el('li', {}, b);
  }));
  if (!dets.length) $('defects').append(el('li', { className: 'none', textContent: 'Không có lỗi nào vượt ngưỡng. Hạ ngưỡng tin cậy nếu bạn muốn xem cả những chỗ mô hình còn nghi ngờ.' }));
  $('conf').value = Math.round(t * 100);
  $('confOut').textContent = pct(t);
  $('confReset').hidden = Math.round(t * 100) === Math.round(recommended(r.mode) * 100);
  const bins = Array(19).fill(0);
  r.detections.forEach(d => bins[Math.min(18, Math.floor((d.score - 0.05) / 0.05))]++);
  const top = Math.max(1, ...bins);
  $('hist').replaceChildren(...bins.map((n, i) => { const e = el('i', { className: 0.05 + i * 0.05 >= t - 0.025 ? 'in' : '' }); e.style.height = `${n / top * 100}%`; return e; }));
  for (const id of ['sheetBtn', 'saveImg', 'saveCsv']) $(id).disabled = false;
  const hidden = r.detections.filter(d => d.score >= t && skipped(item, d)).length;
  $('golden').hidden = r.mode !== 'board'; $('skipAll').disabled = !dets.length; $('skipOne').disabled = true; $('skipClear').hidden = !state.skips.length;
  $('skipNote').textContent = state.skips.length ? `Đang bỏ qua ${state.skips.length} vị trí theo bo chuẩn, ảnh này có ${hidden}.` : 'Mô hình báo nhầm ở cùng một chỗ? Bỏ qua chỗ đó trên mọi ảnh cùng mẫu bo.';
  selected = -1;
  viewer.set({ marks: dets, all: r.detections, truth: item.truth || [], active: -1, scan: null });
  space.update(item.image, dets);
  $('chip').dataset.led = j.verdict;
  return j;
}

export async function open(item) {
  const me = ++run;
  state.current = item;
  [...$('strip').children].forEach(b => b.setAttribute('aria-pressed', b === item.thumb));
  $('truthBtn').disabled = !item.truth;
  viewer.set({ marks: [], all: [], truth: [], scan: null });
  const fresh = !item.result;
  if (fresh) {
    $('chip').dataset.led = 'busy';
    $('verdict').dataset.verdict = 'wait';
    $('verdict').replaceChildren(el('strong', { textContent: 'Đang kiểm tra' }), el('span', { textContent: item.name }));
    $('golden').hidden = true; $('defects').replaceChildren(); $('facts').textContent = '';
    for (const id of ['sheetBtn', 'saveImg', 'saveCsv']) $(id).disabled = true;
  }
  try {
    const image = await pixels(item);
    if (me !== run) return;
    viewer.show(image);
    if (state.config) $('note').textContent = '';
    await analyse(item, p => { if (me !== run) return; if (p.n > 1) $('note').textContent = `Đang quét ô ${p.i + 1} trên ${p.n}`; viewer.sweep(p); });
    if (me !== run) return;
    $('note').textContent = '';
    const j = paint();
    if (fresh) { viewer.reveal(); beep(j.verdict); $('verdict').classList.remove('hit'); $('verdict').offsetWidth; $('verdict').classList.add('hit'); }
    changed('result');
  } catch (e) {
    if (me !== run) return;
    console.error(e);
    $('note').textContent = '';
    $('verdict').dataset.verdict = 'wait';
    const bad = !item.image;
    $('verdict').replaceChildren(el('strong', { textContent: bad ? 'Không đọc được ảnh' : 'Chưa chạy được mô hình' }), el('span', { textContent: bad ? `${item.name} không phải ảnh JPG, PNG hoặc WebP hợp lệ.` : 'Tải lại trang để thử lần nữa. Trình duyệt cần hỗ trợ WebAssembly.' }));
  }
}

export function addThumb(item, first) {
  const pic = el('span', { className: 'pic' });
  pic.style.backgroundImage = `url("${item.url}")`;
  item.thumb = el('button', { type: 'button', onclick: () => { open(item); const b = document.querySelector('.bench'); if (b.getBoundingClientRect().top < -60) b.scrollIntoView({ behavior: 'smooth' }); } }, pic, item.name.length > 34 ? item.name.slice(0, 32) + '…' : item.name);
  item.thumb.setAttribute('aria-pressed', 'false');
  first ? $('strip').prepend(item.thumb) : $('strip').append(item.thumb);
  state.items.push(item);
  return item;
}

export function addFiles(files) {
  const items = fromFiles(files);
  if (!items.length) return toast('Hãy chọn file ảnh JPG, PNG hoặc WebP');
  items.forEach(i => addThumb(i, true));
  open(items[0]);
}

export const annotated = item => render(item.image, shown(item));
export const csv = items => ['anh,stt,ma_lop,ten_loi,muc,tin_cay,x1,y1,x2,y2', ...items.flatMap(item => shown(item).map((d, i) => {
  const { width: W, height: H } = item.image;
  return [csvCell(item.name), i + 1, CLASSES[d.cls].id, CLASSES[d.cls].name, LEVELS[levelOf(d.cls)].name, d.score.toFixed(3), ...d.box.map((v, k) => (v * (k % 2 ? H : W)).toFixed(1))].join(',');
}))].join('\n');
export const csvBlob = text => new Blob(['\ufeff' + text], { type: 'text/csv;charset=utf-8' });   // BOM để Excel đọc đúng tiếng Việt

// ---------- Gắn sự kiện ----------
function skip(dets) {
  state.skips.push(...dets.map(d => ({ cls: d.cls, box: d.box })));
  paint(); changed('criteria');
  toast(dets.length > 1 ? `Đã bỏ qua ${dets.length} vị trí` : 'Đã bỏ qua vị trí này');
}
$('skipOne').onclick = () => skip([shown(state.current)[selected]]);
$('skipAll').onclick = () => skip(shown(state.current));
$('skipClear').onclick = () => { state.skips = []; paint(); changed('criteria'); toast('Đã hiện lại mọi vị trí'); };
$('file').onchange = e => { addFiles(e.target.files); e.target.value = ''; };
$('conf').oninput = e => { state.conf[state.current?.result?.mode || 'closeup'] = e.target.value / 100; paint(); changed('criteria'); };
$('confReset').onclick = () => { delete state.conf[state.current.result.mode]; paint(); changed('criteria'); };
$('mode').onchange = e => { state.mode = e.target.value; invalidate(); if (state.current) open(state.current); changed('reset'); };
$('speed').onchange = e => { state.thorough = e.target.value === '1'; state.conf = {}; invalidate(); if (state.current) open(state.current); changed('reset'); };
document.querySelectorAll('[data-layer]').forEach(b => b.onclick = () => {
  const on = b.getAttribute('aria-pressed') !== 'true';
  b.setAttribute('aria-pressed', on);
  viewer.layers[b.dataset.layer] = on; viewer.draw();
});
$('to3d').onclick = () => {
  const on = $('to3d').getAttribute('aria-pressed') !== 'true', item = state.current;
  if (on && !item?.result) return toast('Đợi mô hình quét xong ảnh này');
  $('to3d').setAttribute('aria-pressed', on);
  space.toggle(on, item.image, shown(item));
};
space.mount(i => select(i, false));
$('zoomIn').onclick = () => viewer.zoom(1.5); $('zoomOut').onclick = () => viewer.zoom(1 / 1.5); $('zoomFit').onclick = () => viewer.fit();
$('full').onclick = () => document.fullscreenElement ? document.exitFullscreen() : $('kiem-tra').requestFullscreen?.();
document.addEventListener('fullscreenchange', () => { $('full').textContent = document.fullscreenElement ? 'Thoát toàn màn hình' : 'Toàn màn hình'; });
$('canvas').onkeydown = e => {
  const n = viewer.marks.length;
  const act = { '+': () => viewer.zoom(1.4), '=': () => viewer.zoom(1.4), '-': () => viewer.zoom(1 / 1.4), 0: () => viewer.fit(),
    ArrowDown: () => n && select((selected + 1) % n), ArrowUp: () => n && select((selected - 1 + n) % n) }[e.key];
  if (act) { e.preventDefault(); act(); }
};
$('saveImg').onclick = () => annotated(state.current).toBlob(b => { save(b, `${fileBase(state.current.name)}_ket_qua.png`); toast('Đã lưu ảnh kết quả'); }, 'image/png');
$('saveCsv').onclick = () => { save(csvBlob(csv([state.current])), `${fileBase(state.current.name)}.csv`); toast('Đã lưu bảng CSV'); };
onChange(what => { if (what === 'levels') paint(); });

// ---------- Camera ----------
let stream;
const stop = () => { stream?.getTracks().forEach(t => t.stop()); stream = null; };
$('camBtn').onclick = async () => {
  $('camNote').textContent = 'Đang mở camera'; $('shot').disabled = true; $('camera').showModal();
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment', width: { ideal: 1920 }, height: { ideal: 1080 } } });
    if (!$('camera').open) return stop();
    $('video').srcObject = stream; await $('video').play();
    $('camNote').textContent = 'Giữ máy song song với bo mạch, đủ sáng và không bị lóa.'; $('shot').disabled = false;
  } catch { $('camNote').textContent = 'Không mở được camera. Hãy cho phép trang dùng camera trong cài đặt trình duyệt, hoặc tải ảnh lên.'; }
};
$('camera').addEventListener('close', stop);
$('camera').querySelector('[data-close]').onclick = () => $('camera').close();
$('shot').onclick = () => {
  const v = $('video'), c = el('canvas', { width: v.videoWidth, height: v.videoHeight });
  c.getContext('2d').drawImage(v, 0, 0);
  c.toBlob(b => { $('camera').close(); addFiles([new File([b], `Ảnh chụp ${new Date().toLocaleTimeString('vi')}.jpg`, { type: 'image/jpeg' })]); }, 'image/jpeg', 0.95);
};
