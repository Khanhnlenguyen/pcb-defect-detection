// Phần "Mô hình": số liệu trên tập kiểm tra, vẽ từ metrics.json.
import { $, CLASSES, el, pct, vn } from './data.js';

const SVG = 'http://www.w3.org/2000/svg';
const s = (tag, attrs, text) => { const e = document.createElementNS(SVG, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); if (text) e.textContent = text; return e; };
const SERIES = [['precision', 'Cảnh báo đúng', '--bar'], ['recall', 'Lỗi tìm được', '--pass'], ['f1', 'F1', '--soft']];
let metrics, key = 'closeup', at;

function curve() {
  const svg = $('mCurve'), c = metrics[key].curve, W = svg.clientWidth, H = svg.clientHeight;
  if (!W) return;
  const L = 46, R = 108, T = 10, B = 26, x = v => L + (v - c.conf[0]) / (c.conf.at(-1) - c.conf[0]) * (W - L - R), y = v => T + (1 - v) * (H - T - B);
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  const text = { 'font-size': 13, fill: 'var(--soft)' };
  const ends = SERIES.map(([k]) => ({ k, v: y(c[k][at] ?? 0) }));
  svg.replaceChildren(
    ...[0, 0.5, 1].flatMap(v => [s('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: 'var(--line)' }), s('text', { ...text, x: L - 8, y: y(v) + 4, 'text-anchor': 'end' }, pct(v))]),
    ...SERIES.map(([k, , color]) => s('path', { d: c[k].map((v, i) => v == null ? '' : `${i && c[k][i - 1] != null ? 'L' : 'M'}${x(c.conf[i])} ${y(v)}`).join(''), fill: 'none', stroke: `var(${color})`, 'stroke-width': 2.5, 'stroke-dasharray': k === 'f1' ? '6 5' : 'none' })),
    s('line', { x1: x(c.conf[at]), x2: x(c.conf[at]), y1: T, y2: H - B, stroke: 'var(--ink)' }),
    ...ends.map((e, i) => s('circle', { cx: x(c.conf[at]), cy: e.v, r: 5.5, fill: `var(${SERIES[i][2]})`, stroke: 'var(--paper)', 'stroke-width': 2 })),
    ...[0.1, 0.3, 0.5, 0.7, 0.9].map(v => s('text', { ...text, x: x(v), y: H - 6, 'text-anchor': 'middle' }, pct(v))));
  // Tên đường ở mép phải, giãn ra nếu quá sát nhau
  const labels = SERIES.map(([k, name]) => ({ name, v: y(c[k].findLast(v => v != null) ?? 0) })).sort((a, b) => a.v - b.v);
  labels.forEach((l, i) => { l.v = Math.max(l.v, i ? labels[i - 1].v + 17 : T + 8); });
  for (let i = labels.length - 1, floor = H - B; i >= 0; i--) { labels[i].v = Math.min(labels[i].v, floor); floor = labels[i].v - 17; }
  svg.append(...labels.map(l => s('text', { ...text, x: W - R + 8, y: l.v + 4, fill: 'var(--ink)' }, l.name)));
  $('mConfOut').textContent = pct(c.conf[at]);
  $('mTrade').textContent = `Ở ngưỡng ${pct(c.conf[at])}, mô hình tìm được ${pct(c.recall[at])} số lỗi và ${pct(c.precision[at] ?? 0)} cảnh báo là đúng, tính trung bình theo loại lỗi.`;
}

function matrix() {
  const m = metrics[key], used = CLASSES.map((c, i) => i).filter(i => m.classes[CLASSES[i].id]), cols = [...used, CLASSES.length];
  const grid = $('mMatrix');
  grid.style.gridTemplateColumns = `130px repeat(${cols.length}, minmax(52px, 1fr))`;
  grid.replaceChildren(el('span'), ...cols.map(i => el('span', { className: 'top', textContent: CLASSES[i]?.name || 'Bỏ sót' })), ...used.flatMap(r => {
    const row = m.confusion[r], total = row.reduce((a, b) => a + b, 0) || 1;
    return [el('span', { textContent: CLASSES[r].name }), ...cols.map(c => {
      const v = row[c] / total, b = el('button', { type: 'button', textContent: v >= 0.005 ? pct(v) : '' });
      b.style.cssText = `background:color-mix(in srgb, ${c === CLASSES.length ? '#b92615' : '#0f6b48'} ${Math.round(v * 100)}%, var(--tint));color:${v > 0.45 ? '#fff' : 'var(--ink)'}`;
      const said = c === r ? `gọi đúng tên ${row[c]} lỗi` : c === CLASSES.length ? `bỏ sót ${row[c]} lỗi` : `gọi nhầm ${row[c]} lỗi thành ${CLASSES[c].name.toLowerCase()}`;
      const tell = () => { $('mCell').textContent = `Trong ${total} lỗi ${CLASSES[r].name.toLowerCase()}, mô hình ${said} (${pct(v)}).`; };
      b.setAttribute('aria-label', said); b.onclick = b.onmouseenter = b.onfocus = tell;
      return b;
    })];
  }));
}

function paint() {
  const m = metrics[key], n = v => v.toLocaleString('vi');
  $('mLead').textContent = `mAP@0.5 đạt ${vn(m.mean.ap50)} trên ${n(m.images)} ảnh với ${n(m.defects)} lỗi, tất cả đều chưa từng dùng để huấn luyện.`;
  $('mBars').replaceChildren(...CLASSES.filter(c => m.classes[c.id]).map(c => [c.name, m.classes[c.id].ap50]).sort((a, b) => b[1] - a[1]).map(([name, v]) => { const bar = el('span'); bar.style.width = `${v * 100}%`; return el('div', {}, el('span', { textContent: name }), el('i', {}, bar), el('em', { className: 'n', textContent: vn(v) })); }));
  const conf = m.curve.conf;
  at = conf.reduce((b, v, i) => Math.abs(v - m.conf) < Math.abs(conf[b] - m.conf) ? i : b, 0);
  Object.assign($('mConf'), { min: 0, max: conf.length - 1, step: 1, value: at });
  document.querySelectorAll('[data-set]').forEach(b => b.setAttribute('aria-pressed', b.dataset.set === key));
  curve(); matrix();
}

// Điểm tăng qua từng bước cải tiến, đo trên cùng một tập kiểm tra.
export function history(steps) {
  const svg = $('mSteps'), draw = () => {
    const W = svg.clientWidth, H = svg.clientHeight, L = 8, R = 118, T = 26, B = 58;
    if (!W) return;
    const v = steps.flatMap(x => [x.closeup, x.board]), lo = Math.min(...v) - 0.02, hi = Math.max(...v) + 0.01, x = i => L + 20 + i / (steps.length - 1) * (W - L - R - 20), y = n => T + (hi - n) / (hi - lo) * (H - T - B);
    svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
    svg.replaceChildren(...steps.map((_, i) => s('line', { x1: x(i), x2: x(i), y1: T - 8, y2: H - B + 8, stroke: 'var(--line)' })),
      ...[['board', 'Ảnh cả bo', '--gold-ink'], ['closeup', 'Ảnh cận cảnh', '--pass']].flatMap(([k, name, color]) => [
        s('path', { class: 'grow', pathLength: 1, d: steps.map((p, i) => `${i ? 'L' : 'M'}${x(i)} ${y(p[k])}`).join(''), fill: 'none', stroke: `var(${color})`, 'stroke-width': 3 }),
        ...steps.flatMap((p, i) => [s('circle', { cx: x(i), cy: y(p[k]), r: 6, fill: `var(${color})`, stroke: 'var(--tint)', 'stroke-width': 2 }), s('text', { x: x(i), y: y(p[k]) - 13, 'text-anchor': 'middle', 'font-size': 14, 'font-weight': 600, fill: 'var(--ink)' }, vn(p[k]))]),
        s('text', { x: x(steps.length - 1) + 14, y: y(steps.at(-1)[k]) + 5, 'font-size': 14, fill: 'var(--ink)' }, name)]),
      ...steps.flatMap((p, i) => p.short.map((t, r) => s('text', { x: x(i), y: H - B + 28 + r * 17, 'text-anchor': i ? 'middle' : 'start', dx: i ? 0 : -20, 'font-size': 13, fill: 'var(--soft)' }, t))));
  };
  const observer = new ResizeObserver(draw);
  observer.observe(svg);
}

export function start(data) {
  metrics = data;
  document.querySelectorAll('[data-set]').forEach(b => b.onclick = () => { key = b.dataset.set; paint(); });
  $('mConf').oninput = e => { at = +e.target.value; curve(); };
  const observer = new ResizeObserver(curve);
  observer.observe($('mCurve'));
  paint();
}
