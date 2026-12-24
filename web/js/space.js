// Bo mạch 3D bằng CSS: kéo để xoay, cột càng cao thì mô hình càng chắc chắn.
import { $, CLASSES, LEVELS, el, levelOf, pct } from './data.js';

const still = matchMedia('(prefers-reduced-motion: reduce)');
let host, scene, slab, pins = [], turn = { rx: 56, rz: -32, k: 1 }, idle = true, raf = 0, onPick;
export let active = false;

const apply = () => { scene.style.setProperty('--rx', `${turn.rx}deg`); scene.style.setProperty('--rz', `${turn.rz}deg`); scene.style.setProperty('--k', turn.k); };
function spin() {
  raf = 0;
  if (!active || !idle || still.matches) return;
  turn.rz += 0.12; apply();
  raf = requestAnimationFrame(spin);
}

export function mount(pick) {
  host = $('space'); onPick = pick;
  slab = el('div', { className: 'slab' }); scene = el('div', { className: 'scene' }, slab);
  host.append(scene, el('p', { className: 'legend', textContent: `Kéo để xoay${matchMedia('(pointer: coarse)').matches ? '' : ', lăn chuột để phóng to'}. Cột càng cao, mô hình càng chắc chắn.` }));
  let from = null;
  host.addEventListener('pointerdown', e => { if (e.target.closest('button')) return; host.setPointerCapture(e.pointerId); from = [e.clientX, e.clientY]; idle = false; });
  host.addEventListener('pointermove', e => {
    if (!from) return;
    turn.rz -= (e.clientX - from[0]) * 0.4; turn.rx = Math.min(82, Math.max(8, turn.rx - (e.clientY - from[1]) * 0.35));
    from = [e.clientX, e.clientY]; apply();
  });
  for (const end of ['pointerup', 'pointercancel']) host.addEventListener(end, () => { from = null; });
  host.addEventListener('wheel', e => { e.preventDefault(); turn.k = Math.min(2.6, Math.max(0.5, turn.k * Math.exp(-e.deltaY * 0.0012))); apply(); }, { passive: false });
  host.addEventListener('keydown', e => {
    const d = { ArrowLeft: [0, 8], ArrowRight: [0, -8], ArrowUp: [6, 0], ArrowDown: [-6, 0] }[e.key];
    if (d) { e.preventDefault(); idle = false; turn.rx = Math.min(82, Math.max(8, turn.rx + d[0])); turn.rz += d[1]; apply(); }
  });
  new ResizeObserver(size).observe(host);
}

let image = null;
function size() {
  if (!image || !active) return;
  const s = Math.min(host.clientWidth, host.clientHeight) * 0.78 / Math.max(image.width, image.height);
  slab.style.width = `${image.width * s}px`; slab.style.height = `${image.height * s}px`;
}

export function update(img, dets) {
  if (!active) return;
  if (img !== image) {
    image = img;
    const k = Math.max(1, 900 / Math.max(img.width, img.height)), c = el('canvas', { className: 'face', width: img.width * k, height: img.height * k }), g = c.getContext('2d');
    g.imageSmoothingQuality = 'high'; g.drawImage(img, 0, 0, c.width, c.height);
    slab.replaceChildren(el('i', { className: 'shade' }), el('i', { className: 'back' }), ...['n', 'e', 's', 'w'].map(d => el('i', { className: `side ${d}` })), c, el('i', { className: 'gloss' }));
  }
  pins.forEach(p => p.remove());
  pins = dets.map((d, i) => {
    const color = LEVELS[levelOf(d.cls)].color, h = 26 + d.score * 110, [a, b, x, y] = d.box;
    const tag = el('button', { type: 'button', className: 'tag', textContent: i + 1, title: `${CLASSES[d.cls].name}, ${pct(d.score)}`, onclick: () => onPick(i) });
    tag.setAttribute('aria-label', `Lỗi ${i + 1}: ${CLASSES[d.cls].name}, ${pct(d.score)}`);
    const p = el('div', { className: 'pin' }, el('i', { className: 'ring' }), el('i', { className: 'beam' }), el('i', { className: 'beam cross' }), tag);
    p.style.cssText = `left:${(a + x) * 50}%;top:${(b + y) * 50}%;--c:${color};--h:${h}px;--w:${Math.max(12, (x - a) * 100)}px;--d:${i * 60}ms`;
    return p;
  });
  slab.append(...pins);
  size(); apply();
}
export const select = i => pins.forEach((p, k) => p.classList.toggle('on', k === i));

export function toggle(on, img, dets) {
  active = on; host.hidden = !on; idle = true;
  if (!on) return;
  image = null; Object.assign(turn, { rx: 56, rz: -32, k: 1 });
  update(img, dets);
  // Bo mạch nằm phẳng như trong ảnh rồi mới nghiêng ra
  if (!still.matches) { scene.style.transition = 'none'; scene.style.setProperty('--rx', '0deg'); scene.style.setProperty('--rz', '0deg'); scene.offsetWidth; scene.style.transition = ''; scene.classList.add('tilt'); apply(); setTimeout(() => { scene.classList.remove('tilt'); if (!raf) spin(); }, 950); }
}
