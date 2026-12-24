// Luật chấm của phần "Thử mắt". Người và mô hình dùng chung một luật:
// chỉ trúng vùng lỗi (nới thêm một chút cho dễ bấm) là đúng, chỉ chỗ khác là nhầm.
export const inside = (box, x, y, room) => x >= box[0] - room && x <= box[2] + room && y >= box[1] - room && y <= box[3] + room;

// points: [[x, y], ...]. Trả về chỉ số lỗi ứng với từng điểm, -1 là nhầm, null là chỉ lại lỗi đã tìm.
export function match(points, truth, room) {
  const found = new Set();
  return points.map(([x, y]) => {
    const at = truth.map((b, i) => [i, Math.hypot((b[0] + b[2]) / 2 - x, (b[1] + b[3]) / 2 - y)]).filter(([i]) => inside(truth[i], x, y, room)).sort((a, b) => a[1] - b[1]).map(v => v[0]);
    if (!at.length) return -1;
    const fresh = at.find(i => !found.has(i));
    if (fresh == null) return null;
    found.add(fresh);
    return fresh;
  });
}
export function tally(points, truth, room) {
  const m = match(points, truth, room), hit = m.filter(v => v != null && v >= 0).length, wrong = m.filter(v => v === -1).length;
  return { hit, wrong, missed: truth.length - hit, points: Math.max(0, hit - wrong), match: m };
}
export const centre = b => [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2];
