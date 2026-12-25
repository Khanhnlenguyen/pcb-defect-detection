// Suy luận YOLOv8 thuần JavaScript, không phụ thuộc DOM. Khớp với src/pcbdefect/infer.py.
export const TILE = 226, BOARD = 640, PATCH_MAX = 320;

export function tileStarts(length, tile, overlap = 0.25) {
  if (length <= tile) return [0];
  const stride = Math.max(1, Math.floor(tile * (1 - overlap))), out = [];
  for (let s = 0; s < length - tile; s += stride) out.push(s);
  out.push(length - tile);
  return out;
}

export function iou(a, b) {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  const inter = w * h;
  return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter);
}

export function nms(dets, thr = 0.45) {
  const left = [...dets].sort((a, b) => b.score - a.score), keep = [];
  while (left.length) {
    const d = left.shift();
    keep.push(d);
    for (let i = left.length - 1; i >= 0; i--)
      if (left[i].cls === d.cls && iou(left[i].box, d.box) > thr) left.splice(i, 1);
  }
  return keep;
}

// data: mảng (4 + số lớp) x n của YOLOv8
export function decode(data, dims, conf) {
  const [rows, n] = [dims[1], dims[2]], out = [];
  for (let i = 0; i < n; i++) {
    let cls = 0, score = 0;
    for (let c = 4; c < rows; c++) if (data[c * n + i] > score) { score = data[c * n + i]; cls = c - 4; }
    if (score < conf) continue;
    const cx = data[i], cy = data[n + i], w = data[2 * n + i], h = data[3 * n + i];
    out.push({ cls, score, box: [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2] });
  }
  return out;
}

// Hợp nhất dự đoán của nhiều bản lật cùng một ô (Weighted Boxes Fusion).
export function fuse(views, thr = 0.6) {
  const all = views.flatMap((v, view) => v.map(d => ({ ...d, view, used: false }))).sort((a, b) => b.score - a.score), out = [];
  for (const top of all) {
    if (top.used) continue;
    const best = new Map([[top.view, top]]);
    top.used = true;
    for (const d of all) {
      if (d.used || d.cls !== top.cls || iou(d.box, top.box) <= thr) continue;
      d.used = true;
      if (!best.has(d.view)) best.set(d.view, d);   // đã sắp giảm dần nên cái đầu tiên là tốt nhất
    }
    const group = [...best.values()], sum = group.reduce((s, d) => s + d.score, 0);
    out.push({ cls: top.cls, score: sum / views.length, box: [0, 1, 2, 3].map(k => group.reduce((s, d) => s + d.box[k] * d.score, 0) / sum) });
  }
  return out;
}

// Lấy mẫu song tuyến vùng (x, y, w, h) của ảnh RGBA thành tensor side x side, có thể lật.
export function sample(px, W, H, [x, y, w, h], side, flipX, flipY) {
  const n = side * side, t = new Float32Array(3 * n), sx = w / side, sy = h / side;
  const axis = (scale, start, limit, flip) => {
    const at = new Int32Array(side), next = new Int32Array(side), f = new Float32Array(side);
    for (let i = 0; i < side; i++) {
      const j = flip ? side - 1 - i : i, p = Math.min(limit - 1, Math.max(0, (j + 0.5) * scale - 0.5)), a = Math.floor(p);
      at[i] = start + a; next[i] = start + Math.min(limit - 1, a + 1); f[i] = p - a;
    }
    return [at, next, f];
  };
  const [x0, x1, fx] = axis(sx, x, w, flipX), [y0, y1, fy] = axis(sy, y, h, flipY);
  for (let r = 0, i = 0; r < side; r++) {
    const a = y0[r] * W, b = y1[r] * W, v = fy[r];
    for (let c = 0; c < side; c++, i++) {
      const u = fx[c], p = (a + x0[c]) * 4, q = (a + x1[c]) * 4, s = (b + x0[c]) * 4, k = (b + x1[c]) * 4;
      for (let z = 0; z < 3; z++)
        t[z * n + i] = ((px[p + z] * (1 - u) + px[q + z] * u) * (1 - v) + (px[s + z] * (1 - u) + px[k + z] * u) * v) / 255;
    }
  }
  return t;
}

export const layout = (mode, W, H) => mode === 'closeup' ? [[0, 0, W, H]]
  : tileStarts(H, TILE).flatMap(y => tileStarts(W, TILE).map(x => [x, y, TILE, TILE]));

// Mỗi lượt nhìn: [lật ngang, lật dọc, số thứ tự mô hình].
export const VIEWS = { fast: [[0, 0, 0]], thorough: [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]] };

// run(tensor, mô hình) -> {data, dims}. onTile(i, tổng, ô theo tỉ lệ 0-1, lỗi ở ô vừa xong) được gọi trước mỗi ô.
export async function detect(run, { pixels, width: W, height: H, mode, side, floor = 0.05, thr = 0.45, thorough = true, views: all = VIEWS }, onTile) {
  const tiles = layout(mode, W, H), found = [];
  const plan = all[thorough ? 'thorough' : 'fast'];
  for (let i = 0, last = 0; i < tiles.length; i++) {
    const [x, y, w, h] = tiles[i], views = [];
    onTile?.(i, tiles.length, [x / W, y / H, w / W, h / H], found.slice(last).filter(d => d.score >= 0.4));
    last = found.length;
    for (const [fx, fy, m] of plan) {
      const out = await run(sample(pixels, W, H, tiles[i], side, fx, fy), m);
      views.push(decode(out.data, out.dims, floor / plan.length).map(d => {
        const [a, b, c, e] = d.box;
        return { ...d, box: [fx ? side - c : a, fy ? side - e : b, fx ? side - a : c, fy ? side - b : e] };
      }));
    }
    for (const d of plan.length > 1 ? fuse(views) : views[0]) {
      if (d.score < floor) continue;
      const b = [d.box[0] / side * w + x, d.box[1] / side * h + y, d.box[2] / side * w + x, d.box[3] / side * h + y];
      found.push({ cls: d.cls, score: d.score, box: b.map((v, k) => Math.min(1, Math.max(0, v / (k % 2 ? H : W)))) });
    }
  }
  return nms(found, thr);
}
