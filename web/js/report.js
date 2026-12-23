// Phiếu kiểm tra khổ A4: in ra giấy hoặc lưu PDF từ hộp thoại in của trình duyệt.
import { $, CLASSES, LEVELS, VERDICTS, el, judge, levelOf, pct } from './data.js';
import { crop, render } from './viewer.js';
import { shown, skipped, state, threshold } from './state.js';

const picture = (canvas, cls) => el('img', { src: canvas.toDataURL('image/jpeg', 0.9), className: cls || '', alt: '' });
const facts = rows => el('dl', {}, ...rows.filter(r => r[1]).flatMap(([k, v]) => [el('dt', { textContent: k }), el('dd', { textContent: v })]));
const table = (head, rows) => el('table', {}, el('thead', {}, el('tr', {}, ...head.map(t => el('th', { textContent: t })))), el('tbody', {}, ...rows.map(r => el('tr', {}, ...r.map(c => el('td', {}, c))))));
const foot = () => el('p', { className: 'foot', textContent: `Lập bằng pcb-defect-detection.netlify.app, mô hình ${state.config.name} 10 lớp. Kết quả chỉ để tham khảo, không thay cho nghiệm thu.` });

// Ghi rõ trên giấy những gì đã được bỏ qua theo bo chuẩn.
const skipNote = items => {
  const n = items.reduce((a, i) => a + i.result.detections.filter(d => d.score >= threshold(i) && skipped(i, d)).length, 0);
  return n && `Đã bỏ qua ${n} cảnh báo trùng vị trí với bo chuẩn`;
};

async function print(...content) {
  $('paper').replaceChildren(...content);
  await Promise.all([...$('paper').querySelectorAll('img')].map(i => i.decode().catch(() => {})));
  window.print();
}

export function printOne(item, form) {
  const dets = shown(item), j = judge(dets);
  return print(el('div', { className: `stamp ${j.verdict}`, textContent: VERDICTS[j.verdict] }), el('h1', { textContent: 'Phiếu kiểm tra bo mạch' }),
    facts([['Mã bo mạch', form.board], ['Lô sản xuất', form.lot], ['Người kiểm tra', form.who], ['Thời gian', new Date().toLocaleString('vi')], ['File ảnh', item.name], ['Ngưỡng tin cậy', pct(threshold(item))], ['Bo chuẩn', skipNote([item])], ['Kết luận', j.text], ['Ghi chú', form.note]]),
    picture(render(item.image, dets, 1400), 'photo'), el('h2', { textContent: `Danh sách lỗi (${dets.length})` }),
    table(['STT', 'Hình', 'Loại lỗi', 'Mức', 'Tin cậy', 'Cách xử lý'], dets.map((d, i) => [String(i + 1), picture(crop(item.image, d.box, 160)), CLASSES[d.cls].name, LEVELS[levelOf(d.cls)].name, pct(d.score), CLASSES[d.cls].fix])),
    el('div', { className: 'sign' }, el('p', { textContent: 'Người kiểm tra' }), el('p', { textContent: 'Người duyệt' })), foot());
}

export function printBatch(items) {
  const rows = items.map(i => ({ i, d: shown(i), j: judge(shown(i)) })), n = v => rows.filter(r => r.j.verdict === v).length;
  return print(el('h1', { textContent: 'Báo cáo kiểm tra hàng loạt' }),
    facts([['Thời gian', new Date().toLocaleString('vi')], ['Số ảnh', String(items.length)], ['Đạt', String(n('pass'))], ['Xem lại', String(n('review'))], ['Loại', String(n('fail'))], ['Bo chuẩn', skipNote(items)]]),
    table(['Hình', 'Tên', 'Phán định', 'Số lỗi', 'Chi tiết'], rows.map(({ i, d, j }) => [picture(crop(i.image, [0, 0, 1, 1], 160)), i.name, VERDICTS[j.verdict], String(d.length), [...new Set(d.map(x => CLASSES[x.cls].name))].join(', ') || 'Không có lỗi'])), foot());
}

$('sheetBtn').onclick = () => $('sheetForm').showModal();
$('sheetForm').addEventListener('close', () => {
  if ($('sheetForm').returnValue === 'print') printOne(state.current, { board: $('sBoard').value.trim(), lot: $('sLot').value.trim(), who: $('sWho').value.trim(), note: $('sNote').value.trim() });
  $('sheetForm').returnValue = '';
});
