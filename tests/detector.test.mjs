import test from 'node:test';
import assert from 'node:assert/strict';
import { tally } from '../web/js/score.js';
import { decode, detect, fuse, iou, layout, nms, sample, tileStarts } from '../web/js/detector.js';

const near = (a, b, eps = 1e-4) => assert.ok(Math.abs(a - b) < eps, `${a} khác ${b}`);

test('các ô phủ kín ảnh 640 và khớp với bản Python', () => {
  assert.deepEqual(tileStarts(640, 226), [0, 169, 338, 414]);
  assert.deepEqual(tileStarts(100, 226), [0]);
  assert.equal(layout('board', 640, 640).length, 16);
  assert.deepEqual(layout('closeup', 200, 120), [[0, 0, 200, 120]]);
});
test('iou', () => {
  assert.equal(iou([0, 0, 2, 2], [0, 0, 2, 2]), 1);
  assert.equal(iou([0, 0, 1, 1], [2, 2, 3, 3]), 0);
});
test('nms gộp theo từng lớp và giữ điểm cao nhất', () => {
  const box = [0, 0, 1, 1];
  const out = nms([{ cls: 0, score: 0.5, box }, { cls: 0, score: 0.9, box }, { cls: 1, score: 0.4, box }]);
  assert.deepEqual(out.map(d => [d.cls, d.score]), [[0, 0.9], [1, 0.4]]);
});
test('decode lấy lớp tốt nhất và lọc theo ngưỡng', () => {
  const data = Float32Array.from([10, 50, 10, 50, 4, 8, 4, 8, 0.1, 0.02, 0.8, 0.03]);   // 4 tọa độ + 2 lớp, 2 dự đoán
  const out = decode(data, [1, 6, 2], 0.25);
  assert.equal(out.length, 1);
  assert.equal(out[0].cls, 1);
  assert.deepEqual(out[0].box, [8, 8, 12, 12]);
});
test('fuse: lỗi thấy ở một trong bốn bản bị hạ điểm, thấy ở cả bốn giữ nguyên', () => {
  const d = (score, x = 0) => ({ cls: 2, score, box: [x, 0, x + 10, 10] });
  const all = fuse([[d(0.8)], [d(0.8)], [d(0.8)], [d(0.8)]]);
  assert.equal(all.length, 1); near(all[0].score, 0.8);
  const one = fuse([[d(0.8)], [], [], []]);
  near(one[0].score, 0.2);
  const mix = fuse([[d(0.6, 0)], [d(0.2, 2)]]);
  near(mix[0].box[0], 0.5);   // trung bình có trọng số theo điểm
});
test('sample: ảnh phẳng giữ nguyên màu, lật ngang đảo trái phải', () => {
  const W = 4, H = 2, px = new Uint8ClampedArray(W * H * 4);
  for (let i = 0; i < W * H; i++) px[4 * i] = i % W < 2 ? 0 : 255;
  const a = sample(px, W, H, [0, 0, W, H], 4, false, false), b = sample(px, W, H, [0, 0, W, H], 4, true, false);
  assert.deepEqual([...a.slice(0, 4)], [0, 0, 1, 1]);
  assert.deepEqual([...b.slice(0, 4)], [1, 1, 0, 0]);
});
test('detect: tọa độ được đưa về đúng chỗ sau khi lật', async () => {
  // Mô hình giả: khung nằm ở vùng sáng của tensor, giống mô hình thật nhìn thấy lỗi.
  const side = 32, W = 32, H = 32, px = new Uint8ClampedArray(W * H * 4);
  for (let y = 4; y < 10; y++) for (let x = 20; x < 28; x++) px[4 * (y * W + x)] = 255;
  const run = async t => {
    let a = side, b = side, c = 0, d = 0;
    for (let y = 0; y < side; y++) for (let x = 0; x < side; x++) if (t[y * side + x] > 0.5) { a = Math.min(a, x); b = Math.min(b, y); c = Math.max(c, x + 1); d = Math.max(d, y + 1); }
    return { data: Float32Array.from([(a + c) / 2, (b + d) / 2, c - a, d - b, 0.9]), dims: [1, 5, 1] };
  };
  const [hit, ...rest] = await detect(run, { pixels: px, width: W, height: H, mode: 'closeup', side });
  assert.equal(rest.length, 0);
  near(hit.score, 0.9);
  [20 / 32, 4 / 32, 28 / 32, 10 / 32].forEach((v, i) => near(hit.box[i], v));
});

test('detect báo cho giao diện các lỗi vừa thấy ở ô trước', async () => {
  const side = 32, px = new Uint8ClampedArray(640 * 640 * 4), seen = [];
  const run = async () => ({ data: Float32Array.from([16, 16, 8, 8, 0.9]), dims: [1, 5, 1] });
  await detect(run, { pixels: px, width: 640, height: 640, mode: 'board', side, thorough: false }, (i, n, tile, hits) => seen.push([i, n, tile.length, hits.length]));
  assert.equal(seen.length, 16);
  assert.deepEqual(seen[0], [0, 16, 4, 0]);
  assert.deepEqual(seen[5], [5, 16, 4, 1]);
});
test('thử mắt: đúng được cộng, nhầm bị trừ, chỉ lại lỗi cũ không tính', () => {
  const truth = [[0.1, 0.1, 0.2, 0.2], [0.5, 0.5, 0.6, 0.6]];
  const r = tally([[0.15, 0.15], [0.16, 0.14], [0.9, 0.9], [0.62, 0.55]], truth, 0.03);
  assert.deepEqual(r.match, [0, null, -1, 1]);
  assert.deepEqual([r.hit, r.wrong, r.missed, r.points], [2, 1, 0, 1]);
  assert.equal(tally([[0.9, 0.9], [0.8, 0.1]], truth, 0.03).points, 0);
});
test('thử mắt: hai lỗi sát nhau, chỉ hai lần thì tính hai lỗi', () => {
  const truth = [[0.1, 0.1, 0.2, 0.2], [0.18, 0.1, 0.28, 0.2]];
  assert.equal(tally([[0.19, 0.15], [0.19, 0.15]], truth, 0.03).hit, 2);
});
test('detect: mỗi lượt nhìn dùng đúng mô hình đã khai báo', async () => {
  const used = [], run = async (t, m) => { used.push(m); return { data: Float32Array.from([16, 16, 8, 8, m ? 0.6 : 0.8]), dims: [1, 5, 1] }; };
  const job = { pixels: new Uint8ClampedArray(32 * 32 * 4), width: 32, height: 32, mode: 'closeup', side: 32 };
  const views = { fast: [[0, 0, 1]], thorough: [[0, 0, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1]] };
  const [both] = await detect(run, { ...job, views }), [fast] = await detect(run, { ...job, views, thorough: false });
  assert.deepEqual(used, [0, 0, 1, 1, 1]);
  near(both.score, 0.7); near(fast.score, 0.6);
});
