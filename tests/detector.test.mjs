import test from 'node:test';
import assert from 'node:assert/strict';
import { decode, iou, nms, tileStarts } from '../web/detector.js';

test('các ô phủ kín ảnh 640 và khớp với bản Python', () => {
  assert.deepEqual(tileStarts(640, 226), [0, 169, 338, 414]);
  assert.deepEqual(tileStarts(100, 226), [0]);
});
test('iou', () => {
  assert.equal(iou([0, 0, 2, 2], [0, 0, 2, 2]), 1);
  assert.equal(iou([0, 0, 1, 1], [2, 2, 3, 3]), 0);
});
test('nms gộp theo từng lớp và giữ điểm cao nhất', () => {
  const box = [0, 0, 1, 1];
  const out = nms([{ cls: 0, score: .5, box }, { cls: 0, score: .9, box }, { cls: 1, score: .4, box }]);
  assert.deepEqual(out.map(d => [d.cls, d.score]), [[0, .9], [1, .4]]);
});
test('decode lấy lớp tốt nhất và lọc theo ngưỡng', () => {
  // 4 tọa độ + 2 lớp, 2 dự đoán
  const data = Float32Array.from([10, 50, 10, 50, 4, 8, 4, 8, .1, .02, .8, .03]);
  const out = decode(data, [1, 6, 2], .25);
  assert.equal(out.length, 1);
  assert.equal(out[0].cls, 1);
  assert.deepEqual(out[0].box, [8, 8, 12, 12]);
});
