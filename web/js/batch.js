// Phần "Hàng loạt": chạy nhiều ảnh, tổng hợp, xuất báo cáo.
import { $, CLASSES, VERDICTS, el, judge, levelOf, save, toast } from './data.js';
import { crop } from './viewer.js';
import { addThumb, csv, csvBlob, open } from './inspect.js';
import { analyse, fromFiles, onChange, shown, state } from './state.js';
import { printBatch } from './report.js';

const list = [];
let running = false;

const worst = dets => [...dets].sort((a, b) => (levelOf(b.cls) === 'fail') - (levelOf(a.cls) === 'fail') || b.score - a.score)[0];

function paint() {
  $('bEmpty').hidden = !!list.length; $('bBody').hidden = !list.length;
  for (const id of ['bCsv', 'bPrint', 'bClear']) $(id).disabled = !list.length || running;
  $('bSamples').disabled = running;
  const done = list.filter(i => i.result), by = { pass: 0, review: 0, fail: 0 }, count = CLASSES.map(() => 0);
  $('bTable').tBodies[0].replaceChildren(...list.map(item => {
    const go = el('button', { type: 'button', textContent: item.name, onclick: e => { e.stopPropagation(); show(item); } });
    if (item.failed) return el('tr', {}, el('td', {}, el('span', { className: 'ph' })), el('td', { textContent: item.name }), el('td', { textContent: 'Không đọc được ảnh', colSpan: 3 }));
    if (!item.result) return el('tr', { onclick: () => show(item) }, el('td', {}, el('span', { className: 'ph' })), el('td', {}, go), el('td', { textContent: 'Đang chờ' }), el('td'), el('td'));
    const dets = shown(item), j = judge(dets), w = worst(dets);
    by[j.verdict]++; dets.forEach(d => count[d.cls]++);
    return el('tr', { onclick: () => show(item) }, el('td', {}, w ? crop(item.image, w.box, 112) : crop(item.image, [0, 0, 1, 1], 112)), el('td', {}, go),
      el('td', {}, el('strong', { className: j.verdict, textContent: VERDICTS[j.verdict] })), el('td', { className: 'n', textContent: dets.length }), el('td', { textContent: w ? CLASSES[w.cls].name : 'Không có' }));
  }));
  $('bCounts').replaceChildren(...['pass', 'review', 'fail'].map(v => el('div', {}, el('span', { className: `figure ${v}`, textContent: by[v] }), VERDICTS[v])));
  $('bShare').replaceChildren(...['pass', 'review', 'fail'].filter(v => by[v]).map(v => { const i = el('i', { className: `fill-${v}` }); i.style.flex = by[v]; return i; }));
  $('bShare').setAttribute('aria-label', `Đạt ${by.pass}, xem lại ${by.review}, loại ${by.fail}`);
  $('bProgress').textContent = running ? `Đang kiểm tra ảnh ${done.length + 1} trên ${list.length}` : done.length ? `Đã kiểm tra ${done.length} ảnh. Tỉ lệ đạt ${Math.round(by.pass / done.length * 100)}%.` : '';
  const order = count.map((n, i) => [n, i]).filter(x => x[0]).sort((a, b) => b[0] - a[0]), top = order[0]?.[0] || 1;
  $('bPareto').replaceChildren(...order.map(([n, i]) => { const bar = el('span'); bar.style.width = `${n / top * 100}%`; return el('div', {}, el('span', { textContent: CLASSES[i].name }), el('i', {}, bar), el('em', { className: 'n', textContent: n })); }));
  if (!order.length) $('bPareto').append(el('p', { className: 'hint', textContent: 'Chưa có lỗi nào vượt ngưỡng.' }));
}

function show(item) { location.hash = 'kiem-tra'; open(item); }

async function run() {
  if (running) return;
  running = true;
  for (let item; (item = list.find(i => !i.result && !i.failed));) {
    paint();
    try { await analyse(item); } catch (e) { console.error(e); item.failed = true; }
  }
  running = false;
  paint();
}

export function addBatch(files) {
  const items = fromFiles(files);
  if (!items.length) return toast('Hãy chọn file ảnh JPG, PNG hoặc WebP');
  items.forEach(i => { addThumb(i, true); list.push(i); });
  run();
}

$('bFile').onchange = e => { addBatch(e.target.files); e.target.value = ''; };
$('bSamples').onclick = () => { state.items.filter(i => i.truth && !list.includes(i)).forEach(i => list.push(i)); run(); };
$('bClear').onclick = () => { list.length = 0; paint(); };
$('bCsv').onclick = () => { save(csvBlob(csv(list.filter(i => i.result))), 'ket_qua_hang_loat.csv'); toast('Đã lưu bảng CSV'); };
$('bPrint').onclick = () => printBatch(list.filter(i => i.result));
onChange(what => { if (what === 'reset') { list.forEach(i => { i.failed = false; }); if (list.length) run(); } else if (list.length) paint(); });
paint();

