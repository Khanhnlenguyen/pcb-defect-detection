// Khung xem ảnh: phóng to, kéo, khung lỗi, bản đồ nhiệt, nhãn thật, kính lúp và hiệu ứng quét.
import { CLASSES, LEVELS, levelOf } from './data.js';

const still = matchMedia('(prefers-reduced-motion: reduce)');
const clamp = v => Math.min(1, Math.max(0, v)), ease = v => 1 - (1 - clamp(v)) ** 3;

export class Viewer {
  constructor(canvas, { onSelect, onTap, overlay }) {
    Object.assign(this, { onTap, overlay, lit: [], pings: [], born: 0, until: 0, cursor: null, canvas, g: canvas.getContext('2d'), onSelect, view: { k: 1, x: 0, y: 0 }, marks: [], truth: [], all: [], active: -1, scan: null,
      layers: { boxes: true, names: false, heat: false, truth: false, lens: false }, image: null, pointers: new Map() });
    const observer = new ResizeObserver(() => { this.resize(); this.fit(false); });
    observer.observe(canvas.parentElement);
    canvas.addEventListener('wheel', e => { e.preventDefault(); this.zoom(Math.exp(-e.deltaY * 0.0015), e.offsetX, e.offsetY); }, { passive: false });
    canvas.addEventListener('pointerdown', e => { canvas.setPointerCapture(e.pointerId); this.pointers.set(e.pointerId, [e.offsetX, e.offsetY]); this.moved = 0; });
    canvas.addEventListener('pointermove', e => this.drag(e));
    for (const end of ['pointerup', 'pointercancel']) canvas.addEventListener(end, e => {
      this.pointers.delete(e.pointerId);
      if (end !== 'pointerup' || this.moved >= 6 || !this.image) return;
      if (this.onTap) { const { k, x, y } = this.view; this.onTap((e.offsetX - x) / k / this.image.width, (e.offsetY - y) / k / this.image.height); } else this.onSelect(this.hit(e.offsetX, e.offsetY));
    });
    canvas.addEventListener('pointerleave', () => { this.cursor = null; if (this.layers.lens) this.draw(); });
    canvas.addEventListener('dblclick', e => this.zoom(2, e.offsetX, e.offsetY));
  }

  resize() {
    const r = this.canvas.parentElement.getBoundingClientRect(), d = devicePixelRatio || 1;
    this.w = r.width; this.h = r.height; this.d = d;
    this.canvas.width = Math.round(r.width * d); this.canvas.height = Math.round(r.height * d);
  }

  show(image) { Object.assign(this, { image, active: -1, scan: null, lit: [], pings: [], born: 0 }); this.resize(); this.fit(false); }
  set(props) { Object.assign(this, props); this.draw(); }

  // ---------- Hiệu ứng: vẽ liên tục chỉ khi còn thứ đang chuyển động ----------
  play(ms = 0) {
    this.until = Math.max(this.until, performance.now() + ms);
    if (still.matches) return this.draw();
    if (this.raf) return;
    let last = 0;                                              // khi đang quét chỉ vẽ khoảng 30 hình mỗi giây, nhường máy cho mô hình
    const loop = t => { this.raf = 0; if (!this.scan || t - last > 30) { last = t; this.draw(); } if (this.scan || performance.now() < this.until) this.raf = requestAnimationFrame(loop); };
    this.raf = requestAnimationFrame(loop);
  }
  // Mô hình bắt đầu xem ô mới: ô cũ sáng hẳn, lỗi vừa thấy phát sóng.
  sweep({ i, tile, hits = [] }) {
    const now = performance.now();
    if (!i) this.lit = []; else if (this.scan) { this.lit.push(this.scan); this.pace = now - this.tile0; }
    this.scan = tile; this.tile0 = now;
    hits.forEach((d, k) => this.ping(d.box, LEVELS[levelOf(d.cls)].color, k * 90));
    this.play();
  }
  ping(box, color, delay = 0) { this.pings.push({ box, color, t: performance.now() + delay }); this.play(900 + delay); }
  // Quét xong: các khung thu về đúng vị trí, lần lượt từng cái.
  reveal() { this.scan = null; this.lit = []; this.born = performance.now(); this.play(700 + this.marks.length * 45); }

  home() {
    const k = Math.min(this.w / this.image.width, this.h / this.image.height) * 0.96;
    return { k, x: (this.w - this.image.width * k) / 2, y: (this.h - this.image.height * k) / 2 };
  }
  fit(animate = true) { if (this.image) this.go(this.home(), animate); }

  zoom(f, cx = this.w / 2, cy = this.h / 2) {
    if (!this.image) return;
    const v = this.view, min = this.home().k * 0.8, k = Math.min(Math.max(v.k * f, min), Math.max(40 * min, 12));
    this.view = { k, x: cx - (cx - v.x) * k / v.k, y: cy - (cy - v.y) * k / v.k };
    this.goal = null; this.draw();
  }

  drag(e) {
    const old = this.pointers.get(e.pointerId), now = [e.offsetX, e.offsetY];
    this.cursor = now;
    if (this.layers.lens) { if (old) { this.moved += Math.abs(now[0] - old[0]) + Math.abs(now[1] - old[1]); this.pointers.set(e.pointerId, now); } this.canvas.style.cursor = 'none'; return this.draw(); }
    if (!old) { this.canvas.style.cursor = this.hit(...now) >= 0 ? 'pointer' : 'grab'; return; }
    if (this.pointers.size === 2) {
      const other = [...this.pointers].find(([id]) => id !== e.pointerId)[1], dist = p => Math.hypot(p[0] - other[0], p[1] - other[1]);
      this.zoom(dist(now) / Math.max(1, dist(old)), (now[0] + other[0]) / 2, (now[1] + other[1]) / 2);
    } else if (this.image) { this.view.x += now[0] - old[0]; this.view.y += now[1] - old[1]; this.goal = null; this.draw(); }
    this.moved += Math.abs(now[0] - old[0]) + Math.abs(now[1] - old[1]);
    this.pointers.set(e.pointerId, now);
  }

  focus(i) {
    this.active = i;
    const m = this.marks[i];
    if (!m) return this.draw();
    const [x1, y1, x2, y2] = this.toPixels(m.box), side = Math.min(this.image.width, this.image.height);
    // Giữ ít nhất một phần năm ảnh trong khung nhìn, để lỗi rất nhỏ vẫn còn đường mạch xung quanh mà so sánh.
    const see = Math.max((x2 - x1) * 5, (y2 - y1) * 5, side * 0.2), middle = document.body.classList.contains('show') ? 0.43 : 0.5;
    const k = Math.min(Math.max(this.home().k, Math.min(this.w, this.h) / see), 14);
    this.ping(m.box, LEVELS[levelOf(m.cls)].color, 260);
    this.go({ k, x: this.w / 2 - (x1 + x2) / 2 * k, y: this.h * middle - (y1 + y2) / 2 * k });
  }

  go(goal, animate = true) {
    if (!animate || still.matches || document.hidden) { this.view = goal; return this.draw(); }
    const from = { ...this.view }, t0 = performance.now();
    this.goal = goal;
    const step = t => {
      if (this.goal !== goal) return;
      const u = Math.min(1, (t - t0) / 320), s = 1 - (1 - u) ** 3, k = from.k * (goal.k / from.k) ** s;
      const mix = goal.k === from.k ? s : (k - from.k) / (goal.k - from.k);
      this.view = { k, x: from.x + (goal.x - from.x) * mix, y: from.y + (goal.y - from.y) * mix };
      this.draw();
      if (u < 1) requestAnimationFrame(step); else this.goal = null;
    };
    requestAnimationFrame(step);
  }

  toPixels(b) { const { width: W, height: H } = this.image; return [b[0] * W, b[1] * H, b[2] * W, b[3] * H]; }
  toScreen(b) { const p = this.toPixels(b), { k, x, y } = this.view; return [p[0] * k + x, p[1] * k + y, p[2] * k + x, p[3] * k + y]; }

  hit(px, py) {
    if (!this.image) return -1;
    let best = -1, area = Infinity;
    this.marks.forEach((m, i) => {
      const [a, b, c, d] = this.toScreen(m.box), size = (c - a) * (d - b);
      if (px > a - 6 && px < c + 6 && py > b - 6 && py < d + 6 && size < area) { best = i; area = size; }
    });
    return best;
  }

  draw() {
    const { g, d, view: v, image } = this;
    if (!image || !this.w) return;
    g.setTransform(d, 0, 0, d, 0, 0);
    g.clearRect(0, 0, this.w, this.h);
    g.imageSmoothingEnabled = v.k < 6;
    g.imageSmoothingQuality = 'high';
    const now = performance.now(), paint = () => g.drawImage(image, v.x, v.y, image.width * v.k, image.height * v.k);
    paint();
    if (this.scan) this.drawScan(now, paint);
    if (this.layers.heat) this.drawHeat();
    if (this.layers.truth) this.truth.forEach(t => this.rect(this.toScreen(t.slice(1)), '#fff', 2, [6, 5]));
    if (this.layers.boxes) this.marks.forEach((m, i) => i !== this.active && this.mark(m, i, now));
    if (this.marks[this.active]) this.mark(this.marks[this.active], this.active, now);
    this.overlay?.(g, this, now);
    this.drawPings(now);
    if (this.layers.lens && this.cursor) this.drawLens();
  }

  // Ảnh tối đi, ô đã xem sáng lại, tia quét chạy trong ô đang xem.
  drawScan(now, paint) {
    const { g } = this, tile = ([x, y, w, h]) => this.toScreen([x, y, x + w, y + h]), all = this.toScreen([0, 0, 1, 1]);
    g.fillStyle = 'rgba(2,12,7,.72)'; g.fillRect(all[0], all[1], all[2] - all[0], all[3] - all[1]);
    const s = tile(this.scan), u = clamp((now - this.tile0) / Math.max(180, this.pace || 420)), y = s[1] + (s[3] - s[1]) * u;
    g.save(); g.beginPath();
    for (const t of this.lit) { const a = tile(t); g.rect(a[0], a[1], a[2] - a[0], a[3] - a[1]); }
    g.rect(s[0], s[1], s[2] - s[0], y - s[1]);
    g.clip(); paint(); g.restore();
    const glow = g.createLinearGradient(0, y - 46, 0, y);
    glow.addColorStop(0, 'rgba(236,198,107,0)'); glow.addColorStop(1, 'rgba(236,198,107,.5)');
    g.fillStyle = glow; g.fillRect(s[0], Math.max(s[1], y - 46), s[2] - s[0], Math.min(46, y - s[1]));
    g.fillStyle = '#fff4d0'; g.fillRect(s[0], y - 1, s[2] - s[0], 2);
    const c = 16; g.strokeStyle = '#ecc66b'; g.lineWidth = 2.5; g.beginPath();
    for (const [a, b, dx, dy] of [[s[0], s[1], 1, 1], [s[2], s[1], -1, 1], [s[0], s[3], 1, -1], [s[2], s[3], -1, -1]]) { g.moveTo(a + dx * c, b); g.lineTo(a, b); g.lineTo(a, b + dy * c); }
    g.stroke();
  }

  drawPings(now) {
    const { g } = this;
    this.pings = this.pings.filter(p => now < p.t + 800);
    for (const p of this.pings) for (const lag of [0, 0.22]) {
      const u = (now - p.t) / 800 - lag;
      if (u <= 0 || u >= 1 || still.matches) continue;
      const s = this.toScreen(p.box);
      g.globalAlpha = (1 - u) ** 1.5; g.strokeStyle = p.color; g.lineWidth = 3; g.beginPath();
      g.arc((s[0] + s[2]) / 2, (s[1] + s[3]) / 2, Math.max(s[2] - s[0], s[3] - s[1]) / 2 + 46 * ease(u), 0, 7); g.stroke(); g.globalAlpha = 1;
    }
  }

  drawLens() {
    const { g, image, view: v } = this, [cx, cy] = this.cursor, r = Math.min(104, this.w * 0.28), k = Math.max(v.k * 3.2, 3);
    g.save(); g.beginPath(); g.arc(cx, cy, r, 0, 7); g.clip();
    g.fillStyle = '#05130c'; g.fillRect(cx - r, cy - r, 2 * r, 2 * r);
    g.imageSmoothingEnabled = k < 9;
    g.drawImage(image, cx - (cx - v.x) / v.k * k, cy - (cy - v.y) / v.k * k, image.width * k, image.height * k);
    const shine = g.createRadialGradient(cx - r * 0.4, cy - r * 0.5, 0, cx, cy, r);
    shine.addColorStop(0, 'rgba(255,255,255,.16)'); shine.addColorStop(0.5, 'rgba(255,255,255,0)'); shine.addColorStop(1, 'rgba(0,0,0,.34)');
    g.fillStyle = shine; g.fillRect(cx - r, cy - r, 2 * r, 2 * r); g.restore();
    for (const [w, c] of [[8, '#0b1a12'], [4, '#ecc66b']]) { g.lineWidth = w; g.strokeStyle = c; g.beginPath(); g.arc(cx, cy, r, 0, 7); g.stroke(); }
  }

  rect(s, color, width, dash = []) {
    const { g } = this;
    g.setLineDash(dash);
    g.strokeStyle = 'rgba(0,0,0,.6)'; g.lineWidth = width + 2.5; g.strokeRect(s[0], s[1], s[2] - s[0], s[3] - s[1]);
    g.strokeStyle = color; g.lineWidth = width; g.strokeRect(s[0], s[1], s[2] - s[0], s[3] - s[1]);
    g.setLineDash([]);
  }

  mark(m, i, now = performance.now()) {
    const { g } = this, on = i === this.active, color = LEVELS[levelOf(m.cls)].color, s = this.toScreen(m.box);
    if (s[2] < 0 || s[3] < 0 || s[0] > this.w || s[1] > this.h) return;
    const e = still.matches ? 1 : ease((now - this.born - i * 45) / 320);
    if (e <= 0) return;
    if (e < 1) { const o = 34 * (1 - e); g.globalAlpha = e; this.rect([s[0] - o, s[1] - o, s[2] + o, s[3] + o], color, 2); g.globalAlpha = 1; return; }
    this.rect(s, color, on ? 4 : 2);
    const text = this.layers.names || on ? `${i + 1} ${CLASSES[m.cls].name} ${Math.round(m.score * 100)}%` : `${i + 1}`;
    g.font = '600 13px "Be Vietnam Pro", sans-serif';
    const w = g.measureText(text).width + 10, x = Math.min(Math.max(s[0] - 1, 0), this.w - w), y = s[1] < 22 ? s[3] + 2 : s[1] - 21;
    g.fillStyle = color; g.fillRect(x, y, w, 19);
    g.fillStyle = '#1b0d08'; g.fillText(text, x + 5, y + 14);
  }

  drawHeat() {
    const { g } = this;
    g.save(); g.globalCompositeOperation = 'screen';
    for (const m of this.all) {
      const s = this.toScreen(m.box), cx = (s[0] + s[2]) / 2, cy = (s[1] + s[3]) / 2, r = Math.max(s[2] - s[0], s[3] - s[1], 16) * 1.7;
      const grad = g.createRadialGradient(cx, cy, 0, cx, cy, r);
      grad.addColorStop(0, `rgba(255,120,40,${0.25 + 0.75 * m.score})`); grad.addColorStop(0.5, `rgba(255,60,20,${0.4 * m.score})`); grad.addColorStop(1, 'rgba(255,40,0,0)');
      g.fillStyle = grad; g.fillRect(cx - r, cy - r, 2 * r, 2 * r);
    }
    g.restore();
  }
}

// Cắt vùng quanh một lỗi thành ảnh nhỏ.
export function crop(image, box, size = 96, room = 2.4) {
  const W = image.width, H = image.height, cx = (box[0] + box[2]) / 2 * W, cy = (box[1] + box[3]) / 2 * H;
  const s = Math.min(Math.max((box[2] - box[0]) * W, (box[3] - box[1]) * H, 14) * room, W, H);
  const x = Math.min(Math.max(cx - s / 2, 0), W - s), y = Math.min(Math.max(cy - s / 2, 0), H - s);
  const c = Object.assign(document.createElement('canvas'), { width: size, height: size }), g = c.getContext('2d');
  g.imageSmoothingQuality = 'high';
  g.drawImage(image, x, y, s, s, 0, 0, size, size);
  return c;
}

// Vẽ ảnh kết quả cỡ lớn để lưu hoặc in.
export function render(image, marks, min = 1000) {
  const k = Math.max(1, min / Math.max(image.width, image.height)), c = document.createElement('canvas');
  const W = c.width = Math.round(image.width * k), H = c.height = Math.round(image.height * k), g = c.getContext('2d'), u = Math.max(W, H) / 1000;
  g.imageSmoothingQuality = 'high';
  g.drawImage(image, 0, 0, W, H);
  marks.forEach((m, i) => {
    const [x, y, X, Y] = [m.box[0] * W, m.box[1] * H, m.box[2] * W, m.box[3] * H], color = LEVELS[levelOf(m.cls)].color, text = `${i + 1} ${CLASSES[m.cls].name}`;
    for (const [line, style] of [[6, 'rgba(0,0,0,.6)'], [3, color]]) { g.lineWidth = line * u; g.strokeStyle = style; g.strokeRect(x, y, X - x, Y - y); }
    g.font = `600 ${15 * u}px "Be Vietnam Pro", sans-serif`;
    const w = g.measureText(text).width + 10 * u, tx = Math.min(Math.max(x, 0), W - w), ty = y < 24 * u ? Y + 2 * u : y - 23 * u;
    g.fillStyle = color; g.fillRect(tx, ty, w, 21 * u);
    g.fillStyle = '#1b0d08'; g.fillText(text, tx + 5 * u, ty + 16 * u);
  });
  return c;
}
