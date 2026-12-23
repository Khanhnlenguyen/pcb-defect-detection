// Danh mục lỗi. Thứ tự trùng với ID lớp của mô hình.
// level: mức mặc định trong tiêu chí phán định (fail = loại, review = xem lại, ignore = bỏ qua).
export const CLASSES = [
  { id: 'short', name: 'Chập mạch', level: 'fail',
    look: 'Một mảng đồng thừa nối hai đường mạch vốn phải tách rời.',
    cause: 'Ăn mòn chưa hết đồng, bụi hoặc xước trên phim làm lớp cản quang che nhầm chỗ.',
    effect: 'Dòng điện đi sai đường, mạch có thể nóng, cháy hoặc không hoạt động.',
    fix: 'Cắt bỏ phần đồng thừa nếu quy định cho phép sửa, rồi đo thông mạch lại.' },
  { id: 'spur', name: 'Gai đồng', level: 'review',
    look: 'Một mẩu đồng nhọn chìa ra từ cạnh đường mạch.',
    cause: 'Cạnh lớp cản quang không gọn hoặc ăn mòn không đều.',
    effect: 'Thu hẹp khoảng cách an toàn giữa hai đường mạch, dễ thành chập mạch.',
    fix: 'Đo khoảng cách còn lại tới đường mạch bên cạnh. Quá hẹp thì cạo bỏ hoặc loại.' },
  { id: 'spurious_copper', name: 'Đồng dư', level: 'review',
    look: 'Mảng đồng nằm riêng ở chỗ đáng lẽ đã được ăn mòn sạch.',
    cause: 'Cản quang còn sót hoặc dung dịch ăn mòn yếu.',
    effect: 'Có thể bong ra gây chập, hoặc làm giảm khoảng cách điện.',
    fix: 'Cạo bỏ nếu nằm gần đường mạch, kiểm tra lại bể ăn mòn.' },
  { id: 'open_circuit', name: 'Đứt mạch', level: 'fail',
    look: 'Đường mạch bị gián đoạn hoàn toàn.',
    cause: 'Ăn mòn quá mức, cản quang bị xước hoặc bong trước khi ăn mòn.',
    effect: 'Tín hiệu hoặc nguồn không đi qua được.',
    fix: 'Nối lại bằng dây hoặc đồng dán nếu được phép, nếu không thì loại.' },
  { id: 'mouse_bite', name: 'Mẻ cạnh mạch', level: 'review',
    look: 'Cạnh đường mạch bị khuyết như vết gặm, làm mạch hẹp lại.',
    cause: 'Cản quang bong ở mép hoặc có bọt khí khi ép phim.',
    effect: 'Điện trở tăng, chỗ hẹp nóng lên và có thể đứt khi tải lớn.',
    fix: 'Đo bề rộng còn lại của đường mạch và so với mức tối thiểu của thiết kế.' },
  { id: 'hole_breakout', name: 'Lệch lỗ khoan', level: 'fail',
    look: 'Lỗ khoan lệch tâm, chạm hoặc vượt ra ngoài vành đồng.',
    cause: 'Bo xê dịch khi khoan, lệch lớp khi ép hoặc mũi khoan bị cong.',
    effect: 'Vành đồng mỏng một bên, mối hàn yếu, dễ mất kết nối.',
    fix: 'Kiểm tra vành đồng còn lại, căn chỉnh lại máy khoan.' },
  { id: 'conductor_scratch', name: 'Xước đường mạch', level: 'review',
    look: 'Vết xước dài và mảnh trên bề mặt đồng.',
    cause: 'Va chạm khi vận chuyển, xếp chồng hoặc thao tác bằng dụng cụ cứng.',
    effect: 'Vết nông chỉ ảnh hưởng thẩm mỹ, vết sâu làm mạch mỏng đi.',
    fix: 'Soi độ sâu. Vết sâu thì đo lại điện trở đường mạch.' },
  { id: 'conductor_foreign_object', name: 'Dị vật trên mạch', level: 'review',
    look: 'Bụi, cặn hoặc vết bẩn bám trên phần đồng.',
    cause: 'Rửa chưa sạch sau ăn mòn, bụi trong xưởng, dấu tay.',
    effect: 'Hàn không bám, lớp phủ bong ra sau này.',
    fix: 'Làm sạch rồi soi lại. Nếu vẫn còn thì là vết ăn mòn, không phải bụi.' },
  { id: 'base_foreign_object', name: 'Dị vật trên nền', level: 'review',
    look: 'Bụi hoặc cặn nằm trên phần nền, ngoài đường mạch.',
    cause: 'Bụi sợi, mạt khoan hoặc cặn hóa chất còn sót.',
    effect: 'Thường vô hại, nhưng mạt kim loại có thể gây chập.',
    fix: 'Thổi sạch hoặc rửa lại rồi soi lần hai.' },
  { id: 'missing_hole', name: 'Thiếu lỗ', level: 'fail',
    look: 'Vị trí chân linh kiện không có lỗ khoan.',
    cause: 'Mũi khoan gãy hoặc chương trình khoan bỏ sót.',
    effect: 'Không cắm được chân linh kiện.',
    fix: 'Khoan bổ sung nếu bo chưa mạ lỗ, nếu không thì loại.' },
];

export const LEVELS = {
  fail: { name: 'Loại', color: '#ff4a38' },
  review: { name: 'Xem lại', color: '#ffc933' },
  ignore: { name: 'Bỏ qua', color: '#dfe7e1' },
};

const KEY = 'pcb-criteria-v1';
let custom = {};
try { custom = JSON.parse(localStorage.getItem(KEY)) || {}; } catch { /* trình duyệt chặn bộ nhớ */ }

export const levelOf = cls => LEVELS[custom[CLASSES[cls].id]] ? custom[CLASSES[cls].id] : CLASSES[cls].level;
export function setLevel(cls, level) {
  custom[CLASSES[cls].id] = level;
  try { localStorage.setItem(KEY, JSON.stringify(custom)); } catch { /* chỉ mất khi tải lại */ }
}
export function resetLevels() {
  custom = {};
  try { localStorage.removeItem(KEY); } catch { /* không có gì để xóa */ }
}
export const isCustom = () => CLASSES.some((c, i) => levelOf(i) !== c.level);

export function judge(detections) {
  const n = { fail: 0, review: 0, ignore: 0 };
  detections.forEach(d => n[levelOf(d.cls)]++);
  const verdict = n.fail ? 'fail' : n.review ? 'review' : 'pass';
  const parts = [];
  if (n.fail) parts.push(`${n.fail} lỗi phải loại`);
  if (n.review) parts.push(`${n.review} lỗi cần xem lại`);
  if (n.ignore) parts.push(`${n.ignore} lỗi bỏ qua`);
  return { verdict, ...n, text: parts.join(', ') || 'Không có lỗi nào vượt ngưỡng tin cậy' };
}
export const VERDICTS = { fail: 'Loại', review: 'Xem lại', pass: 'Đạt' };

// ---------- Tiện ích dùng chung ----------
export const $ = id => document.getElementById(id);
export const pct = v => `${Math.round(v * 100)}%`;
export const vn = (v, k = 2) => v.toFixed(k).replace('.', ',');
export function el(tag, props = {}, ...children) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...children.filter(c => c != null));
  return e;
}
export function save(blob, name) {
  const a = el('a', { href: URL.createObjectURL(blob), download: name });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 10000);
}
let toastTimer;
export function toast(text) {
  $('toast').textContent = text;
  $('toast').classList.add('on');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => $('toast').classList.remove('on'), 2600);
}
