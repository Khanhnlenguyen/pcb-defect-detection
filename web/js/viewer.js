// Khung xem ảnh: phóng to, kéo, khung lỗi, bản đồ nhiệt, nhãn thật, vệt quét.
import { CLASSES, LEVELS, levelOf } from './data.js';

const still = matchMedia('(prefers-reduced-motion: reduce)');

export class Viewer {
  constructor(canvas, { onSelect }) {
    Object.assign(this, { canvas, g: canvas.getContext('2d'), onSelect, view: { k: 1, x: 0, y: 0 }, marks: [], truth: [], all: [], active: -1, scan: null,
      layers: { boxes: true, names: false, heat: false, truth: false }, image: null, pointers: new Map() });
    const observer = new ResizeObserver(() => { this.resize(); this.fit(false); });
    observer.observe(canvas.parentElement);
    canvas.addEventListener('wheel', e => { e.preventDefault(); this.zoom(Math.exp(-e.deltaY * 0.0015), e.offsetX, e.offsetY); }, { passive: false });
    canvas.addEventListener('pointerdown', e => { canvas.setPointerCapture(e.pointerId); this.pointers.set(e.pointerId, [e.offsetX, e.offsetY]); this.moved = 0; });
    canvas.addEventListener('pointermove', e => this.drag(e));
    for (const end of ['pointerup', 'pointercancel']) canvas.addEventListener(end, e => {
      this.pointers.delete(e.pointerId);
      if (end === 'pointerup' && this.moved < 6) this.onSelect(this.hit(e.offsetX, e.offsetY));
    });
    canvas.addEventListener('dblclick', e => this.zoom(2, e.offsetX, e.offsetY));
  }

  resize() {
    const r = this.canvas.parentElement.getBoundingClientRect(), d = devicePixelRatio || 1;
    this.w = r.width; this.h = r.height; this.d = d;
    this.canvas.width = Math.round(r.width * d); this.canvas.height = Math.round(r.height * d);
  }

  show(image) { this.image = image; this.active = -1; this.scan = null; this.resize(); this.fit(false); }
  set(props) { Object.assign(this, props); this.draw(); }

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
    const [x1, y1, x2, y2] = this.toPixels(m.box), size = Math.max(x2 - x1, y2 - y1, 12);
    const k = Math.min(Math.max(this.home().k, Math.min(this.w, this.h) / (size * 5)), 14);
    this.go({ k, x: this.w / 2 - (x1 + x2) / 2 * k, y: this.h / 2 - (y1 + y2) / 2 * k });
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
    g.drawImage(image, v.x, v.y, image.width * v.k, image.height * v.k);
    if (this.layers.heat) this.drawHeat();
    if (this.layers.truth) this.truth.forEach(t => this.rect(this.toScreen(t.slice(1)), '#fff', 2, [6, 5]));
    if (this.scan) {
      const [x, y, w, h] = this.scan, s = this.toScreen([x, y, x + w, y + h]);
      g.fillStyle = 'rgba(230,189,98,.22)'; g.fillRect(s[0], s[1], s[2] - s[0], s[3] - s[1]);
      this.rect(s, '#e6bd62', 2);
    }
    if (this.layers.boxes) this.marks.forEach((m, i) => i !== this.active && this.mark(m, i));
    if (this.marks[this.active]) this.mark(this.marks[this.active], this.active);
  }

  rect(s, color, width, dash = []) {
    const { g } = this;
    g.setLineDash(dash);
    g.strokeStyle = 'rgba(0,0,0,.6)'; g.lineWidth = width + 2.5; g.strokeRect(s[0], s[1], s[2] - s[0], s[3] - s[1]);
    g.strokeStyle = color; g.lineWidth = width; g.strokeRect(s[0], s[1], s[2] - s[0], s[3] - s[1]);
    g.setLineDash([]);
  }

  mark(m, i) {
    const { g } = this, on = i === this.active, color = LEVELS[levelOf(m.cls)].color, s = this.toScreen(m.box);
    if (s[2] < 0 || s[3] < 0 || s[0] > this.w || s[1] > this.h) return;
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
