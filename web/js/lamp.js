// Đèn soi ở đầu trang: lớp đồng nằm dưới lớp sơn xanh, chỉ hiện trong vùng đèn chiếu.
import { $ } from './data.js';

function copper(canvas, W, H) {
  const d = Math.min(2, devicePixelRatio || 1), g = canvas.getContext('2d'), step = 22;
  canvas.width = W * d; canvas.height = H * d; canvas.style.width = `${W}px`; canvas.style.height = `${H}px`; g.scale(d, d);
  let seed = 11; const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647, pick = n => Math.floor(rand() * n);
  const cols = Math.ceil(W / step), rows = Math.ceil(H / step), used = new Set(), key = (x, y) => `${x},${y}`;
  g.lineCap = g.lineJoin = 'round'; g.lineWidth = 6;
  for (let n = 0; n < cols * 1.6; n++) {
    let x = pick(cols), y = pick(rows), dir = pick(2) * 4;
    const path = [[x, y]];
    if (used.has(key(x, y))) continue;
    for (let k = 0, len = 4 + pick(12); k < len; k++) {
      if (rand() < 0.3) dir = (dir + (rand() < 0.5 ? 1 : 7)) % 8;                // chỉ rẽ 45 độ như đường mạch thật
      const nx = x + [1, 1, 0, -1, -1, -1, 0, 1][dir], ny = y + [0, 1, 1, 1, 0, -1, -1, -1][dir];
      if (nx < 0 || ny < 0 || nx > cols || ny > rows || used.has(key(nx, ny))) break;
      path.push([x = nx, y = ny]);
    }
    if (path.length < 3) continue;
    path.forEach(p => used.add(key(...p)));
    g.strokeStyle = rand() < 0.25 ? '#ecc66b' : '#cf8252'; g.beginPath(); path.forEach(([a, b], i) => g[i ? 'lineTo' : 'moveTo'](a * step, b * step)); g.stroke();
    for (const [a, b] of [path[0], path.at(-1)]) {
      g.fillStyle = '#ecc66b'; g.beginPath(); g.arc(a * step, b * step, 8, 0, 7); g.fill();
      g.fillStyle = '#07301f'; g.beginPath(); g.arc(a * step, b * step, 3.4, 0, 7); g.fill();
    }
  }
}

export function start() {
  const board = $('board'), layer = $('copper');
  let w = 0;
  new ResizeObserver(() => { const r = board.getBoundingClientRect(); if (Math.abs(r.width - w) > 1) { w = r.width; copper(layer, r.width, r.height); } }).observe(board);
  board.addEventListener('pointermove', e => { const r = board.getBoundingClientRect(); board.classList.add('held'); board.style.setProperty('--x', `${e.clientX - r.left}px`); board.style.setProperty('--y', `${e.clientY - r.top}px`); });
  board.addEventListener('pointerleave', () => board.classList.remove('held'));
}
