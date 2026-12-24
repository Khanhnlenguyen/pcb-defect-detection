// Trình chiếu: tự chạy qua các ảnh mẫu, phóng tới từng lỗi và đọc tên lỗi. Hợp để thuyết trình.
import { $, CLASSES, LEVELS, VERDICTS, el, judge, levelOf, pct } from './data.js';
import { open, select } from './inspect.js';
import { shown, state } from './state.js';

let token = 0, paused = false, wake = null, step = 0;
const wait = async ms => { for (let left = ms; left > 0; left -= 100) { await new Promise(r => { const t = setTimeout(r, 100); wake = () => { clearTimeout(t); left = 0; r(); }; }); if (paused) left += 100; } wake = null; };

function caption(title, text, color) {
  $('caption').replaceChildren(el('strong', { textContent: title }), el('p', { textContent: text }));
  $('caption').style.setProperty('--c', color || '#ecc66b');
  $('caption').classList.remove('in'); $('caption').offsetWidth; $('caption').classList.add('in');
}

async function run(me) {
  const items = state.items.filter(i => i.truth), live = () => me === token;
  while (live()) {
    const item = items[step = (step + items.length) % items.length], here = step;
    $('dots').replaceChildren(...items.map((_, i) => el('i', { className: i === step ? 'on' : '' })));
    caption(item.name, 'Mô hình đang quét ảnh');
    item.result = null;                                        // quét lại để người xem thấy cả quá trình
    await open(item);
    if (!live()) return;
    const dets = shown(item), j = judge(dets);
    caption(VERDICTS[j.verdict], j.text, { fail: '#ff4a38', review: '#ffc933', pass: '#5fd690' }[j.verdict]);
    await wait(2600);
    const order = dets.map((d, i) => [d, i]).sort((a, b) => b[0].score - a[0].score);
    const seen = new Set(), tour = [...order.filter(([d]) => !seen.has(d.cls) && seen.add(d.cls)), ...order].filter((x, i, a) => a.indexOf(x) === i).slice(0, 4);
    for (const [d, i] of tour) {
      if (!live() || here !== step) break;
      select(i); caption(`${CLASSES[d.cls].name}, ${pct(d.score)}`, CLASSES[d.cls].look, LEVELS[levelOf(d.cls)].color);
      await wait(3000);
    }
    if (live() && here === step) step++;
  }
}

export function start() {
  location.hash = 'kiem-tra';
  document.body.classList.add('show'); paused = false; step = Math.max(0, state.items.filter(i => i.truth).indexOf(state.current));
  document.documentElement.requestFullscreen?.().catch(() => {});
  $('showPause').textContent = 'Tạm dừng'; $('showPause').focus({ preventScroll: true });
  run(++token);
}
export function stop() {
  if (!document.body.classList.contains('show')) return;
  token++; wake?.(); document.body.classList.remove('show');
  if (document.fullscreenElement) document.exitFullscreen();
}
const move = d => { step += d; paused = false; $('showPause').textContent = 'Tạm dừng'; run(++token); wake?.(); };
const pause = () => { paused = !paused; $('showPause').textContent = paused ? 'Chạy tiếp' : 'Tạm dừng'; };

$('showBtn').onclick = start; $('showStop').onclick = stop; $('showNext').onclick = () => move(1); $('showPrev').onclick = () => move(-1); $('showPause').onclick = pause;
addEventListener('keydown', e => {
  if (!document.body.classList.contains('show')) return;
  const act = { Escape: stop, ArrowRight: () => move(1), ArrowLeft: () => move(-1), ' ': pause }[e.key];
  if (act) { e.preventDefault(); act(); }
});
document.addEventListener('fullscreenchange', () => { if (!document.fullscreenElement) stop(); });
