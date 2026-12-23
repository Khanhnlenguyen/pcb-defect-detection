// Phần "Thư viện lỗi": mô tả từng loại lỗi và tiêu chí phán định.
import { $, CLASSES, LEVELS, el, isCustom, levelOf, resetLevels, setLevel, toast, vn } from './data.js';
import { changed } from './state.js';

let at = 0, metrics = null;
export const setMetrics = m => { metrics = m; paint(); };

function paint() {
  $('lReset').disabled = !isCustom();
  $('lList').replaceChildren(...CLASSES.map((c, i) => {
    const b = el('button', { type: 'button', id: `tab-${c.id}`, tabIndex: i === at ? 0 : -1, onclick: () => go(i) }, el('img', { src: `classes/${c.id}.jpg`, alt: '', width: 60, height: 60 }), el('span', {}, c.name, el('small', { textContent: LEVELS[levelOf(i)].name })));
    b.setAttribute('role', 'tab'); b.setAttribute('aria-selected', i === at); b.setAttribute('aria-controls', 'lDetail');
    return b;
  }));
  const c = CLASSES[at], ap = k => metrics?.[k]?.classes[c.id]?.ap50, seg = el('div', { className: 'seg' });
  seg.setAttribute('role', 'group'); seg.setAttribute('aria-label', 'Mức xử lý');
  for (const [k, v] of Object.entries(LEVELS)) {
    const b = el('button', { type: 'button', textContent: v.name, onclick: () => { setLevel(at, k); paint(); changed('levels'); toast(`${c.name}: ${v.name.toLowerCase()}`); } });
    b.setAttribute('aria-pressed', levelOf(at) === k); seg.append(b);
  }
  const score = [['closeup', 'ảnh cận cảnh'], ['board', 'ảnh cả bo']].filter(([k]) => ap(k) != null).map(([k, t]) => `${vn(ap(k))} trên ${t}`).join(', ');
  $('lDetail').setAttribute('aria-labelledby', `tab-${c.id}`);
  $('lDetail').replaceChildren(el('div', {}, el('img', { src: `classes/${c.id}.jpg`, alt: `Ví dụ ${c.name.toLowerCase()}`, width: 340, height: 340 }),
    el('div', { className: 'more' }, ...[1, 2, 3, 4].map(n => el('img', { src: `classes/${c.id}-${n}.jpg`, alt: '', width: 80, height: 80, loading: 'lazy' }))), el('p', { className: 'hint', textContent: 'Lỗi nằm ở giữa mỗi hình.' })),
    el('div', {}, el('h3', { textContent: c.name }), el('code', { textContent: c.id }),
      el('dl', {}, ...[['Nhận ra bằng mắt', c.look], ['Vì sao xảy ra', c.cause], ['Hậu quả', c.effect], ['Cách xử lý', c.fix], ['Mô hình nhận ra tốt tới đâu', score ? `AP@0.5 đạt ${score}.` : 'Chưa có số liệu.']].flatMap(([k, v]) => [el('div', {}, el('dt', { textContent: k }), el('dd', { textContent: v }))])),
      el('p', { style: 'font-weight:600;margin-bottom:8px', textContent: 'Khi gặp lỗi này thì' }), seg));
}
function go(i) { at = (i + CLASSES.length) % CLASSES.length; paint(); $(`tab-${CLASSES[at].id}`).focus({ preventScroll: true }); }

$('lList').onkeydown = e => { const d = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key]; if (d) { e.preventDefault(); go(at + d); } };
$('lReset').onclick = () => { resetLevels(); paint(); changed('levels'); toast('Đã về tiêu chí mặc định'); };
paint();
