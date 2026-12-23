import { Detector } from './detector.js';

const CLASSES = [
  ['short', 'Chập mạch', 'Đồng thừa nối hai đường mạch vốn phải tách rời.'],
  ['spur', 'Gai đồng', 'Một mẩu đồng nhọn chìa ra từ cạnh đường mạch.'],
  ['spurious_copper', 'Đồng dư', 'Mảng đồng còn sót lại ở chỗ đáng lẽ đã được ăn mòn.'],
  ['open_circuit', 'Đứt mạch', 'Đường mạch bị gián đoạn, dòng điện không đi qua được.'],
  ['mouse_bite', 'Mẻ cạnh mạch', 'Cạnh đường mạch bị khuyết, làm đường mạch hẹp lại.'],
  ['hole_breakout', 'Lệch lỗ khoan', 'Lỗ khoan lệch tâm, chạm hoặc vượt ra ngoài vành đồng.'],
  ['conductor_scratch', 'Xước đường mạch', 'Vết xước trên bề mặt đồng.'],
  ['conductor_foreign_object', 'Dị vật trên mạch', 'Bụi, cặn hoặc vết bẩn bám trên phần đồng.'],
  ['base_foreign_object', 'Dị vật trên nền', 'Bụi hoặc cặn nằm trên phần nền, ngoài đường mạch.'],
  ['missing_hole', 'Thiếu lỗ', 'Chân linh kiện không được khoan lỗ.'],
];
const $ = id => document.getElementById(id);
const pct = v => Math.round(v * 100) + '%';
const vn = (v, k = 2) => v.toFixed(k).replace('.', ',');
const SVG = 'http://www.w3.org/2000/svg';

let detector, items = [], current = null, busy = false, queued = null, active = -1;

// ---------- Hiển thị ----------
const threshold = () => $('conf').value / 100;
const shown = () => (current?.result?.detections || []).filter(d => d.score >= threshold());

function fit() {
  if (!current?.img) return;
  const v = $('view'), w = current.img.width, h = current.img.height;
  const k = Math.min(v.clientWidth / w, v.clientHeight / h);
  $('frame').style.cssText = `width:${w * k}px;height:${h * k}px`;
}

function rect(box, cls) {
  const r = document.createElementNS(SVG, 'rect');
  r.setAttribute('class', cls);
  ['x', 'y', 'width', 'height'].forEach((a, i) => r.setAttribute(a, i < 2 ? box[i] : box[i] - box[i - 2]));
  return r;
}

function draw(scan) {
  const svg = $('marks'), tags = $('tags'), list = $('list');
  svg.replaceChildren(); tags.replaceChildren(); list.replaceChildren();
  if (scan) return svg.append(rect([scan[0], scan[1], scan[0] + scan[2], scan[1] + scan[3]], 'scan'));
  if (!current?.result) return;
  const dets = shown();
  if ($('truth').checked) (current.truth || []).forEach(t => svg.append(rect(t.slice(1), 'truth')));
  dets.forEach((d, i) => {
    const g = document.createElementNS(SVG, 'g'), hit = rect(d.box, 'hit');
    g.append(rect(d.box, 'halo'), hit);
    hit.onclick = () => focus(i, true);
    svg.append(g);
    const tag = document.createElement('div');
    tag.className = 'tag';
    tag.textContent = i + 1;
    tag.style.left = d.box[0] * 100 + '%';
    tag.style.top = `max(18px, ${d.box[1] * 100}%)`;
    tags.append(tag);
    const li = document.createElement('li'), b = document.createElement('button');
    b.innerHTML = `<b>${i + 1}</b><span>${CLASSES[d.cls][1]}</span><i><span style="width:${pct(d.score)}"></span></i><em>${pct(d.score)}</em>`;
    b.onmouseenter = b.onfocus = () => focus(i);
    li.append(b);
    list.append(li);
  });
  if (!dets.length) {
    const li = document.createElement('li');
    li.className = 'none';
    li.textContent = 'Không có lỗi nào vượt ngưỡng. Thử hạ ngưỡng tin cậy.';
    list.append(li);
  }
  const kinds = new Set(dets.map(d => d.cls)).size, r = current.result;
  $('verdict').textContent = dets.length ? `Tìm thấy ${dets.length} lỗi` : 'Không tìm thấy lỗi';
  $('sub').textContent = [dets.length ? `${kinds} loại` : '', current.truth ? `nhãn thật có ${current.truth.length} lỗi` : '',
    `xử lý ${vn(r.ms / 1000, 1)} giây`].filter(Boolean).join(', ');
  $('save').disabled = $('copy').disabled = !dets.length;
  if (active >= 0) focus(active);
}

function focus(i, scroll) {
  active = i;
  [...$('marks').querySelectorAll('g')].forEach((g, k) => g.classList.toggle('on', k === i));
  [...$('tags').children].forEach((t, k) => t.classList.toggle('on', k === i));
  [...$('list').querySelectorAll('button')].forEach((b, k) => {
    b.classList.toggle('on', k === i);
    if (scroll && k === i) b.scrollIntoView({ block: 'nearest' });
  });
}

const status = text => { $('status').hidden = !text; if (text) $('status').textContent = text; };

// ---------- Xử lý ảnh ----------
async function open(item, rerun) {
  current = item; active = -1;
  [...$('strip').querySelectorAll('button')].forEach(b => b.setAttribute('aria-pressed', b === item.thumb));
  try { item.img ||= await createImageBitmap(await item.blob()); }
  catch { if (current === item) { status('Không đọc được ảnh này. Hãy thử file JPG hoặc PNG.'); $('verdict').textContent = 'Ảnh không hợp lệ'; $('sub').textContent = item.name; $('marks').replaceChildren(); $('tags').replaceChildren(); $('list').replaceChildren(); } return; }
  if (current !== item) return;
  const c = $('photo'), k = Math.min(1, 1600 / Math.max(item.img.width, item.img.height));
  c.width = item.img.width * k; c.height = item.img.height * k;
  c.getContext('2d').drawImage(item.img, 0, 0, c.width, c.height);
  $('truthRow').hidden = !item.truth;
  fit();
  if (rerun) item.result = null;
  if (!item.result) await detect(item); else { status(''); draw(); }
}

async function detect(item) {
  if (!detector) return;
  if (busy) { queued = item; return; }
  busy = true;
  $('verdict').textContent = 'Đang kiểm tra'; $('sub').textContent = item.name;
  const t0 = performance.now();
  try {
    const r = await detector.detect(item.img, {
      mode: $('mode').value,
      onTile: async (i, n, box) => {
        if (n < 2 || current !== item) return;
        status(`Đang quét ô ${i + 1}/${n}`); draw(box);
        await new Promise(f => setTimeout(f, 0));
      },
    });
    item.result = { ...r, ms: performance.now() - t0 };
    status('');
  } catch (e) { console.error(e); status('Không chạy được mô hình trên trình duyệt này.'); }
  busy = false;
  if (current === item && item.result) draw();
  if (queued) { const q = queued; queued = null; if (current === q) await open(q); }
}

function addItem(item, before) {
  const b = document.createElement('button');
  b.style.backgroundImage = `url("${item.url}")`;
  b.setAttribute('aria-label', item.name);
  b.setAttribute('aria-pressed', false);
  b.onclick = () => open(item);
  item.thumb = b;
  items.push(item);
  before ? $('strip').insertBefore(b, $('up').nextSibling) : $('strip').append(b);
  return item;
}

function addFiles(files) {
  const added = [...files].filter(f => f.type.startsWith('image/')).map(f => addItem({ name: f.name, url: URL.createObjectURL(f), blob: async () => f }, true));
  if (added.length) open(added[0]); else status('Hãy chọn file ảnh JPG hoặc PNG.');
}

// ---------- Điều khiển ----------
$('conf').oninput = () => { $('confOut').textContent = $('conf').value + '%'; active = -1; if (!busy) draw(); };
$('truth').onchange = () => !busy && draw();
$('mode').onchange = () => { items.forEach(i => i.result = null); if (current) open(current, true); };
$('file').onchange = e => { addFiles(e.target.files); e.target.value = ''; };
const view = $('view');
addEventListener('dragover', e => { e.preventDefault(); view.classList.add('drop'); });
addEventListener('dragleave', e => { if (!e.relatedTarget) view.classList.remove('drop'); });
addEventListener('drop', e => { e.preventDefault(); view.classList.remove('drop'); addFiles(e.dataTransfer.files); });
addEventListener('paste', e => { if (e.clipboardData?.files.length) addFiles(e.clipboardData.files); });
const viewObserver = new ResizeObserver(fit);
viewObserver.observe(view);

let downloads = null;
window.claude?.use?.('downloads').then(d => { downloads = d; });
const base = () => current.name.replace(/\.\w+$/, '').replace(/[^\p{L}\d_-]+/gu, '_');
function flash(button, text) { const old = button.textContent; button.textContent = text; setTimeout(() => button.textContent = old, 1800); }

$('save').onclick = async () => {
  const k = Math.max(1, 900 / Math.max(current.img.width, current.img.height)), c = document.createElement('canvas');
  const W = c.width = current.img.width * k, H = c.height = current.img.height * k, g = c.getContext('2d'), u = Math.max(W, H) / 900;
  g.drawImage(current.img, 0, 0, W, H);
  g.font = `600 ${15 * u}px "Be Vietnam Pro",sans-serif`;
  shown().forEach(d => {
    const [x, y, X, Y] = [d.box[0] * W, d.box[1] * H, d.box[2] * W, d.box[3] * H], t = `${CLASSES[d.cls][1]} ${pct(d.score)}`;
    g.lineWidth = 3 * u; g.strokeStyle = '#ffe100'; g.strokeRect(x, y, X - x, Y - y);
    const tw = g.measureText(t).width + 8 * u, tx = Math.min(x, W - tw), ty = Math.max(y, 20 * u);
    g.fillStyle = '#ffe100'; g.fillRect(tx, ty - 20 * u, tw, 20 * u);
    g.fillStyle = '#111'; g.fillText(t, tx + 4 * u, ty - 5 * u);
  });
  const data = await new Promise(f => c.toBlob(f, 'image/png')), filename = base() + '_ket_qua.png';
  try {
    if (downloads) await downloads.save({ filename, data });
    else { const a = document.createElement('a'); a.href = URL.createObjectURL(data); a.download = filename; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); }
  } catch { flash($('save'), 'Chưa lưu được'); }
};
$('copy').onclick = async () => {
  const { width: W, height: H } = current.result;
  const csv = ['stt,lop,ten,tin_cay,x1,y1,x2,y2', ...shown().map((d, i) => [i + 1, CLASSES[d.cls][0], CLASSES[d.cls][1], d.score.toFixed(3),
    ...d.box.map((v, k) => (v * (k % 2 ? H : W)).toFixed(1))].join(','))].join('\n');
  try { await navigator.clipboard.writeText(csv); flash($('copy'), 'Đã chép'); } catch { flash($('copy'), 'Không chép được'); }
};

// ---------- Nội dung tĩnh ----------
$('kindList').innerHTML = CLASSES.map(([id, name, text]) => `<article><img src="classes/${id}.jpg" alt="Ví dụ ${name.toLowerCase()}" loading="lazy" width="104" height="104"><div><h3>${name}</h3><p class="soft">${id}</p><p>${text}</p></div></article>`).join('');

async function loadMetrics() {
  const m = await (await fetch('metrics.json')).json();
  const show = key => {
    const s = m[key], rows = CLASSES.filter(c => s.classes[c[0]]).map(c => [c[1], s.classes[c[0]].ap50]).sort((a, b) => b[1] - a[1]);
    $('mBig').textContent = vn(s.mean.ap50);
    $('mNote').textContent = `mAP@0.5 trên ${s.images.toLocaleString('vi')} ảnh, ${s.defects.toLocaleString('vi')} lỗi. ` +
      `Ở ngưỡng 25%, mô hình tìm được ${pct(s.mean.recall)} số lỗi và ${pct(s.mean.precision)} cảnh báo là đúng (trung bình các lớp). ` +
      (key === 'closeup' ? 'Đây là tập kiểm tra chính thức của DsPCBSD+.' : 'Đây là các bo mạch HRIPCB hoàn toàn vắng mặt khi huấn luyện.');
    $('bars').innerHTML = rows.map(([n, v]) => `<div><span>${n}</span><i><span style="width:${v * 100}%"></span></i><em>${vn(v)}</em></div>`).join('');
    document.querySelectorAll('.pick button').forEach(b => b.setAttribute('aria-pressed', b.dataset.set === key));
  };
  document.querySelectorAll('.pick button').forEach(b => b.onclick = () => show(b.dataset.set));
  show('closeup');
}

async function fetchModel(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(r.status);
  const total = +r.headers.get('content-length') || 12.3e6, bar = $('status').querySelector('progress'), parts = [];
  let got = 0;
  for (const rd = r.body.getReader(); ;) {
    const { done, value } = await rd.read();
    if (done) break;
    parts.push(value); got += value.length; if (bar) bar.value = Math.min(1, got / total);
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

loadMetrics().catch(console.error);
try {
  const samples = await (await fetch('samples.json')).json();
  samples.forEach(s => addItem({ ...s, url: 'samples/' + s.file, blob: async () => (await fetch('samples/' + s.file)).blob() }));
  const ready = open(items[0]);
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = new URL('vendor/', location.href).href;
  // Nơi nào không phục vụ file .onnx thì dùng bản JSON {"base64": "..."} đặt cạnh nó.
  const weights = await fetchModel('model/pcb10_yolov8n.onnx').catch(async () => {
    const { base64 } = JSON.parse(new TextDecoder().decode(await fetchModel('model/pcb10_yolov8n.json')));
    return Uint8Array.from(atob(base64), c => c.charCodeAt(0));
  });
  const session = await ort.InferenceSession.create(weights, { executionProviders: ['wasm'] });
  await ready;
  detector = new Detector(ort, session);
  await open(current);
} catch (e) { console.error(e); status('Không tải được mô hình. Hãy tải lại trang.'); $('verdict').textContent = 'Chưa sẵn sàng'; }
