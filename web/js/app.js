import { $, el, toast } from './data.js';
import { addFiles, addThumb, open } from './inspect.js';
import { addBatch } from './batch.js';
import * as game from './game.js';
import * as lamp from './lamp.js';
import * as library from './library.js';
import * as model from './model.js';
import { boot, state } from './state.js';
import './report.js';
import { stop as stopShow } from './show.js';
import { enable as sound } from './sound.js';

// ---------- Chuyển phần theo địa chỉ ----------
const VIEWS = ['kiem-tra', 'hang-loat', 'thu-mat', 'thu-vien', 'mo-hinh'];
function route() {
  const id = VIEWS.includes(location.hash.slice(1)) ? location.hash.slice(1) : VIEWS[0];
  VIEWS.forEach(v => { $(v).hidden = v !== id; });
  [...$('fingers').children].forEach(a => a.getAttribute('href') === `#${id}` ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current'));
  id === 'thu-mat' ? game.enter() : game.leave();
  if (id !== 'kiem-tra') stopShow();
  traces();
}
const calm = matchMedia('(prefers-reduced-motion: reduce)');
addEventListener('hashchange', () => { const go = () => { route(); scrollTo(0, 0); }; document.startViewTransition && !calm.matches ? document.startViewTransition(go) : go(); });

// ---------- Đường mạch nối thanh menu với con chip ----------
function traces() {
  const svg = $('traces'), box = $('board').getBoundingClientRect(), chip = $('chip').getBoundingClientRect();
  svg.replaceChildren();
  if (box.width <= 860) return;
  svg.setAttribute('viewBox', `0 0 ${box.width} ${box.height}`);
  const make = (tag, attrs) => { const e = document.createElementNS('http://www.w3.org/2000/svg', tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; };
  const links = [...$('fingers').children], right = chip.left - box.left, top = chip.top - box.top, on = [];
  links.forEach((a, i) => {
    const r = a.getBoundingClientRect(), x = r.left - box.left + r.width / 2, y0 = r.top - box.top + 4, n = links.length;
    const pin = top + chip.height * (0.2 + 0.6 * i / (n - 1)), lane = y0 - 14 - (n - 1 - i) * 11, bend = right - 34 - (n - 1 - i) * 13, dy = lane - pin, sign = Math.sign(dy) || 1;
    const c = Math.min(12, y0 - lane), d = `M${x} ${y0}V${lane + c}L${x + c} ${lane}H${bend}L${bend + Math.abs(dy)} ${pin}H${right}`;
    const active = a.hasAttribute('aria-current'), safe = bend + Math.abs(dy) <= right ? d : `M${x} ${y0}V${lane + c}L${x + c} ${lane}H${bend - 10}L${bend} ${lane - 10 * sign}V${pin + 10 * sign}L${bend + 10} ${pin}H${right}`;
    if (active) on.push(make('path', { d: safe, class: 'on' }), make('path', { d: safe, class: 'flow' }));
    else svg.append(make('path', { d: safe }));
    svg.append(make('rect', { x: right - 7, y: pin - 4, width: 8, height: 8, fill: '#c9d0cc' }));
  });
  svg.append(...on);
}
const boardObserver = new ResizeObserver(traces);
boardObserver.observe($('board'));

// ---------- Kéo thả và dán ở mọi phần ----------
const receive = files => location.hash === '#hang-loat' ? addBatch(files) : (location.hash = 'kiem-tra', addFiles(files));
addEventListener('dragover', e => { if ([...e.dataTransfer.types].includes('Files')) { e.preventDefault(); document.body.classList.add('drop'); } });
addEventListener('dragleave', e => { if (!e.relatedTarget) document.body.classList.remove('drop'); });
addEventListener('drop', e => { e.preventDefault(); document.body.classList.remove('drop'); if (e.dataTransfer.files.length) receive(e.dataTransfer.files); });
addEventListener('paste', e => { if (e.clipboardData?.files.length) receive(e.clipboardData.files); });

// ---------- Giao diện sáng tối, âm báo ----------
const THEME = 'pcb-theme-v1';
function theme(v, keep) {
  v === 'auto' ? delete document.documentElement.dataset.theme : document.documentElement.dataset.theme = v;
  document.querySelectorAll('[data-theme-set]').forEach(b => b.setAttribute('aria-pressed', b.dataset.themeSet === v));
  if (keep) try { localStorage.setItem(THEME, v); } catch { /* chỉ mất khi tải lại */ }
}
let saved = 'auto';
try { saved = localStorage.getItem(THEME) || 'auto'; } catch { /* trình duyệt chặn bộ nhớ */ }
theme(saved);
document.querySelectorAll('[data-theme-set]').forEach(b => { b.onclick = () => theme(b.dataset.themeSet, true); });
$('soundBtn').onclick = () => { const on = $('soundBtn').getAttribute('aria-pressed') !== 'true'; sound(on); $('soundBtn').setAttribute('aria-pressed', on); $('soundBtn').textContent = on ? 'Âm báo đang bật' : 'Bật âm báo'; };
$('keysBtn').onclick = () => $('keys').showModal();
addEventListener('keydown', e => { if (e.key === '?' && !e.target.closest('input, textarea, select') && !document.querySelector('dialog[open]')) $('keys').showModal(); });

// ---------- Khởi động ----------
lamp.start();
route();
document.fonts?.ready.then(traces);

fetch('metrics.json').then(r => r.json()).then(m => { model.start(m); library.setMetrics(m); }).catch(console.error);

fetch('history.json').then(r => r.json()).then(model.history).catch(console.error);

fetch('samples.json').then(r => r.json()).then(samples => {
  samples.forEach(x => addThumb({ name: x.name, truth: x.truth, url: `samples/${x.file}`, blob: async () => (await fetch(`samples/${x.file}`)).blob() }));
  if (!state.current) open(state.items[0]);
}).catch(e => { console.error(e); toast('Không tải được ảnh mẫu'); });

boot(value => { $('chipBar').value = value; $('chipText').textContent = `Đang tải mô hình, ${Math.round(value * 100)}%`; })
  .then(({ config, threads }) => { $('chip').querySelector('strong').textContent = config.name; $('speed').value = state.thorough ? '1' : '0'; $('chipBar').hidden = true; $('chipText').replaceChildren('Sẵn sàng', el('br'), `10 loại lỗi, ${threads > 1 ? `${threads} luồng` : '1 luồng'}`); $('note').textContent = $('note').textContent === 'Đang tải mô hình' ? '' : $('note').textContent; })
  .catch(e => { console.error(e); $('chipBar').hidden = true; $('chipText').textContent = 'Không tải được mô hình'; });

if ('serviceWorker' in navigator && location.protocol === 'https:') navigator.serviceWorker.register('sw.js').catch(() => {});
