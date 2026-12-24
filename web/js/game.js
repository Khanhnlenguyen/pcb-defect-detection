// Phần "Thử mắt": người chơi và mô hình cùng tìm lỗi trên một ảnh, chấm theo cùng một luật.
import { $, CLASSES, el, vn } from './data.js';
import { Viewer, crop } from './viewer.js';
import { centre, inside, tally } from './score.js';
import { analyse } from './state.js';
import { beep } from './sound.js';

const ROUNDS = { closeup: 4, board: 2 }, SECONDS = { closeup: 12, board: 30 }, ROOM = { closeup: 0.035, board: 0.022 }, KEY = 'pcb-best-v1';
let all = null, rounds = [], at = 0, clicks = [], phase = 'intro', clock = 0, ends = 0, board = [];
const round = () => rounds[at];

const viewer = new Viewer($('gCanvas'), {
  onSelect() {},
  onTap(x, y) {
    if (phase !== 'play' || x < 0 || y < 0 || x > 1 || y > 1) return;
    const r = round(), before = tally(clicks, r.boxes, ROOM[r.kind]);
    clicks.push([x, y]);
    const now = tally(clicks, r.boxes, ROOM[r.kind]), last = now.match.at(-1);
    if (last === null) clicks.pop();
    else if (last >= 0) { viewer.ping(r.boxes[last], '#5fd690'); beep('hit'); } else { viewer.ping([x - 0.01, y - 0.01, x + 0.01, y + 0.01], '#ff4a38'); beep('fail'); }
    status(now);
    if (now.hit === r.boxes.length && before.hit < now.hit) finish();
  },
  overlay(g, v) {
    if (!round()) return;
    const res = tally(clicks, round().boxes, ROOM[round().kind]);
    if (phase === 'answer') round().boxes.forEach(b => v.rect(v.toScreen(b), '#ffffff', 2, [6, 5]));
    clicks.forEach(([x, y], i) => {
      const [a, b] = v.toScreen([x, y, x, y]), good = res.match[i] >= 0;
      g.lineCap = 'round';
      for (const [w, c] of [[8, 'rgba(0,0,0,.65)'], [4, good ? '#5fd690' : '#ff4a38']]) {
        g.lineWidth = w; g.strokeStyle = c; g.beginPath();
        if (good) { g.moveTo(a - 8, b); g.lineTo(a - 2, b + 7); g.lineTo(a + 10, b - 8); } else { g.moveTo(a - 7, b - 7); g.lineTo(a + 7, b + 7); g.moveTo(a + 7, b - 7); g.lineTo(a - 7, b + 7); }
        g.stroke();
      }
    });
  },
});

const best = () => { try { return JSON.parse(localStorage.getItem(KEY)); } catch { return null; } };
const shuffle = a => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };

function status(now) {
  const r = round();
  $('gFound').textContent = `Tìm được ${now.hit} trên ${r.boxes.length} lỗi${now.wrong ? `, chỉ nhầm ${now.wrong} chỗ` : ''}`;
}

function side(title, text, ...buttons) { $('gTitle').textContent = title; $('gText').textContent = text; $('gActs').replaceChildren(...buttons); }
const button = (text, onclick, main) => el('button', { type: 'button', className: main ? 'main' : '', textContent: text, onclick });

async function begin() {
  all ??= await fetch('game.json').then(r => r.json());
  const take = kind => shuffle(all.filter(x => x.kind === kind)).slice(0, ROUNDS[kind]);
  rounds = [...take('closeup'), ...take('board')].map(x => ({ kind: x.kind, name: x.file, boxes: x.truth.map(t => t.slice(1)), cls: x.truth.map(t => t[0]), blob: async () => (await fetch(`game/${x.file}`)).blob() }));
  at = 0; board = [];
  play();
}

async function play() {
  const r = round();
  clicks = []; phase = 'load';
  $('gBoard').replaceChildren(); $('game').dataset.phase = 'play';
  viewer.marks = [];
  side(`Ảnh ${at + 1} trên ${rounds.length}`, `Có ${r.boxes.length} lỗi trong ảnh này. Chạm vào từng lỗi bạn thấy. Chỉ nhầm bị trừ điểm.`, button('Xong', finish, true));
  status({ hit: 0, wrong: 0 });
  // Mô hình giải cùng ảnh ở phía sau, kết quả chỉ hiện sau khi bạn trả lời
  r.answer = analyse(r).catch(() => null);
  const image = await import('./state.js').then(m => m.pixels(r));
  if (r !== round()) return;
  viewer.show(image);
  phase = 'play'; ends = performance.now() + SECONDS[r.kind] * 1000;
  cancelAnimationFrame(clock); tick();
}

function tick() {
  if (phase !== 'play') return;
  const left = Math.max(0, ends - performance.now()), total = SECONDS[round().kind] * 1000, sec = Math.ceil(left / 1000);
  $('gBar').style.transform = `scaleX(${left / total})`; $('gBar').classList.toggle('low', left < 4000);
  if ($('gTime').textContent !== `${sec}`) { $('gTime').textContent = sec; if (left < 4000 && left > 0) beep('tick'); }
  if (!left) return finish();
  clock = requestAnimationFrame(tick);
}

async function finish() {
  if (phase !== 'play') return;
  phase = 'wait'; cancelAnimationFrame(clock);
  const r = round(), room = ROOM[r.kind], you = tally(clicks, r.boxes, room);
  side(`Ảnh ${at + 1} trên ${rounds.length}`, 'Đang chờ mô hình trả lời.');
  const result = await r.answer, { shown } = await import('./state.js');
  if (r !== round()) return;
  const dets = result ? shown(r) : [], ai = tally(dets.map(d => centre(d.box)), r.boxes, room);
  board.push({ you, ai, miss: r.boxes.filter(b => !clicks.some(([x, y]) => inside(b, x, y, room))).map(b => ({ item: r, box: b, cls: r.cls[r.boxes.indexOf(b)] })) });
  phase = 'answer';
  viewer.set({ marks: dets, active: -1 }); viewer.reveal();
  const last = at === rounds.length - 1, line = t => `đúng ${t.hit}, nhầm ${t.wrong}`;
  side(you.points > ai.points ? 'Bạn thắng ảnh này' : you.points === ai.points ? 'Hòa ở ảnh này' : 'Mô hình thắng ảnh này',
    `Bạn ${line(you)}. Mô hình ${line(ai)}${result ? `, mất ${vn(result.ms / 1000, 1)} giây` : ''}. Khung nét đứt trắng là nhãn thật: ${[...new Set(r.cls)].map(c => CLASSES[c].name.toLowerCase()).join(', ')}.`,
    button(last ? 'Xem kết quả' : 'Ảnh tiếp theo', () => { if (last) end(); else { at++; play(); } }, true));
  $('gFound').textContent = ''; totals(); $('gActs').firstChild.focus({ preventScroll: true });
}

const sum = who => board.reduce((a, b) => a + b[who].points, 0);
function totals() {
  $('gBoard').replaceChildren(...[['Bạn', 'you'], ['Mô hình', 'ai']].map(([name, who]) => el('div', {}, el('span', { textContent: name }), el('strong', { className: 'figure', textContent: sum(who) }), el('span', { className: 'pips' }, ...board.map(b => el('i', { textContent: b[who].points }))))));
}

function end() {
  phase = 'end'; $('game').dataset.phase = 'end';
  const you = sum('you'), ai = sum('ai'), total = rounds.reduce((a, r) => a + r.boxes.length, 0), old = best()?.score ?? -1, missed = board.flatMap(b => b.miss);
  if (you > old) try { localStorage.setItem(KEY, JSON.stringify({ score: you, total })); } catch { /* không nhớ được cũng không sao */ }
  beep(you >= ai ? 'pass' : 'review');
  side(you > ai ? 'Bạn tinh mắt hơn mô hình' : you === ai ? 'Hòa, ngang tài ngang sức' : 'Mô hình thắng lần này',
    `Bạn được ${you} trên ${total} điểm, mô hình được ${ai}.${old >= 0 ? (you > old ? ' Đây là điểm cao nhất của bạn.' : ` Điểm cao nhất của bạn là ${old}.`) : ''}`, button('Chơi lại với ảnh khác', begin, true));
  $('gMissed').replaceChildren(...(missed.length ? [el('h3', { textContent: 'Những lỗi bạn bỏ sót' }), el('div', { className: 'missed' }, ...missed.map(m => el('figure', {}, crop(m.item.image, m.box, 220), el('figcaption', { textContent: CLASSES[m.cls].name }))))] : [el('h3', { textContent: 'Bạn không bỏ sót lỗi nào' })]));
}

$('gWall').append(...CLASSES.flatMap(c => ['', '-1']).map((_, i) => el('img', { src: `classes/${CLASSES[i % 10].id}${i > 9 ? '-2' : ''}.jpg`, alt: '', loading: 'lazy' })));
$('gStart').onclick = begin;
export function leave() { if (phase === 'play') { phase = 'paused'; cancelAnimationFrame(clock); } }
export function enter() {
  const b = best();
  $('gBest').textContent = b ? `Điểm cao nhất của bạn trên máy này: ${b.score} trên ${b.total}.` : '';
  if (phase === 'paused') play();
}
