// Suy luận YOLOv8 trên trình duyệt. Logic khớp với src/pcbdefect/infer.py.
export const TILE = 226, INPUT = 320, BOARD = 640, PATCH_MAX = 320;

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

// data: Float32Array dạng (4 + số lớp) x n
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

const makeCanvas = (w, h) => Object.assign(document.createElement('canvas'), { width: w, height: h });

export class Detector {
  constructor(ort, session) { this.ort = ort; this.session = session; this.input = makeCanvas(INPUT, INPUT); }

  async run(source, x, y, size) {
    const g = this.input.getContext('2d', { willReadFrequently: true });
    g.imageSmoothingQuality = 'high';
    g.drawImage(source, x, y, size, size, 0, 0, INPUT, INPUT);
    const px = g.getImageData(0, 0, INPUT, INPUT).data, n = INPUT * INPUT, t = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) for (let c = 0; c < 3; c++) t[c * n + i] = px[4 * i + c] / 255;
    const feeds = { [this.session.inputNames[0]]: new this.ort.Tensor('float32', t, [1, 3, INPUT, INPUT]) };
    return (await this.session.run(feeds))[this.session.outputNames[0]];
  }

  // mode: 'patch', 'board' hoặc 'auto'. onTile(i, tổng, [x, y, w, h] theo tỉ lệ 0-1) được gọi trước mỗi ô.
  async detect(image, { mode = 'auto', conf = 0.05, thr = 0.45, onTile } = {}) {
    const W = image.naturalWidth || image.width, H = image.naturalHeight || image.height;
    if (mode === 'auto') mode = Math.max(W, H) <= PATCH_MAX ? 'patch' : 'board';
    const side = mode === 'patch' ? INPUT : BOARD, size = mode === 'patch' ? INPUT : TILE;
    const work = makeCanvas(side, side), g = work.getContext('2d');
    g.fillStyle = '#fff'; g.fillRect(0, 0, side, side);
    g.imageSmoothingQuality = 'high';
    g.drawImage(image, 0, 0, side, side);
    const starts = mode === 'patch' ? [0] : tileStarts(BOARD, TILE), found = [];
    let i = 0;
    for (const y of starts) for (const x of starts) {
      if (onTile) await onTile(i++, starts.length ** 2, [x / side, y / side, size / side, size / side]);
      const out = await this.run(work, x, y, size), k = size / INPUT;
      for (const d of decode(out.data, out.dims, conf)) {
        const b = [d.box[0] * k + x, d.box[1] * k + y, d.box[2] * k + x, d.box[3] * k + y];
        found.push({ ...d, box: b.map(v => Math.min(1, Math.max(0, v / side))) });
      }
    }
    return { mode, width: W, height: H, detections: nms(found, thr) };
  }
}
