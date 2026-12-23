# Nhật ký thay đổi

## 3.0.0 (24/12/2026)

**Mô hình**
- mAP@0.5 trên ảnh cận cảnh tăng từ 0,756 lên 0,798, trên ảnh cả bo từ 0,925 lên 0,956 (cùng tập kiểm tra).
- Huấn luyện thêm 6 epoch ở 416 px.
- Thêm chế độ quét kỹ: nhìn mỗi ô ở bốn hướng rồi gộp bằng Weighted Boxes Fusion.
- Ngưỡng tin cậy được chọn trên validation thay vì đặt sẵn 0,25.

**Ứng dụng web**
- Giao diện mới với bốn phần: Kiểm tra, Hàng loạt, Thư viện lỗi, Mô hình.
- Phán định đạt, xem lại, loại theo tiêu chí người dùng tự đặt.
- Đặt bo chuẩn để bỏ qua các vị trí mô hình hay báo nhầm.
- Kiểm tra hàng loạt, in phiếu kiểm tra và báo cáo, chụp bằng camera, bản đồ nhiệt, phóng to, dùng được khi mất mạng.
- Mô hình chạy trong luồng riêng nên trang không bị đứng.

**Báo cáo và tài liệu**
- Slide báo cáo cập nhật và notebook kết quả đã chạy sẵn.
- README viết lại, hiện sẵn mọi nội dung, thêm hình và 27 tài liệu tham khảo có ghi chỗ dùng.
- Thêm model card và nhật ký này.

**Mã nguồn**
- Lệnh `pcbdefect` cho toàn bộ quy trình.
- Script huấn luyện trên Windows có GPU (chưa chạy thử).
- Kiểm tra bằng Ruff, chạy thử trên Python 3.10 và 3.13.

## 2.0.0 (23/12/2026)

- Gộp hai bộ dữ liệu thành 10 lớp, sửa tên lớp gán sai và nhãn HRIPCB bị lệch.
- Chia lại tập theo ảnh gốc và mẫu bo.
- Huấn luyện lại YOLOv8n, xuất ONNX, đưa trang web đầu tiên lên Netlify.

## 1.0.0 (báo cáo lần 1)

- Notebook và slide bài thường kỳ 1: YOLOv8n với 6 lớp.
