# Nhật ký thay đổi

## 3.2.1 (25/12/2026)

Mô hình và số liệu giữ nguyên như bản 3.2.0.

- `notebooks/bao_cao_ket_qua.ipynb` được viết lại: chấm lại mô hình trên tập kiểm tra và tự vẽ mọi biểu đồ trong README bằng Matplotlib và seaborn. Trước đây notebook chỉ nhúng hình có sẵn.
- Thay các sơ đồ phối cảnh bằng hình ghép từ ảnh thật, bảng và danh sách. Bỏ mã vẽ cũ và lệnh `pcbdefect figures`.
- Thêm log huấn luyện của giai đoạn 3 và 4 trên CPU vào `docs/cpu`.
- Thay các hình trong slide báo cáo bằng hình mới.
- Sửa số ảnh bị loại khi làm sạch dữ liệu: 13.778, trước đây ghi thiếu 1.

## 3.2.0 (25/12/2026)

**Mô hình**
- Huấn luyện lại YOLOv8n (150 epoch) và YOLOv8s (80 epoch) trên GPU của Kaggle, notebook giữ nguyên kết quả đã chạy.
- Ảnh cận cảnh chuyển sang mô hình học trên GPU: mAP@0.5 trên tập kiểm tra tăng từ 0,798 lên 0,821, mAP@0.5:0.95 từ 0,422 lên 0,456.
- Ảnh cả bo khi quét kỹ giữ mô hình cũ (0,956), vì phần hơn của mô hình mới trên validation chưa vượt qua sai số.
- Quy tắc chọn mô hình dựa trên bootstrap theo cặp, ghi trong `docs/selection.json`.
- Trọng số ONNX lưu ở 16 bit: hai mô hình gộp lại 12,8 MB, xấp xỉ một mô hình trước đây. Điểm số không đổi.
- Đánh giá thêm tỉ lệ tìm được theo kích thước lỗi.

**Web**
- Trang được đăng lên GitHub Pages sau mỗi lần push, bản Netlify vẫn giữ.
- Service worker tự thêm hai header để WebAssembly chạy đa luồng ở nơi không cho đặt header.

**Mã nguồn**
- `train_gpu.bat` được viết lại và chạy thử trên máy Windows của GitHub Actions sau mỗi lần push.
- `pcbdefect export` nhận nhiều mô hình, `pcbdefect evaluate` tự chọn mô hình cho từng kiểu ảnh trên validation.

**Tài liệu**
- Vẽ lại sơ đồ phương pháp theo lối phối cảnh, dùng ảnh thật của từng bước.
- Thêm sơ đồ dòng dữ liệu, bên trong mạng, đường đi khi quét, cách chấm điểm và kiến trúc trang web.
- Thêm bản đồ lỗi trên mười mẫu bo, đường học trên GPU, so sánh các phương án và ảnh hưởng của kích thước lỗi.
- Biểu đồ dùng chung màu và phông chữ với trang web. Slide và notebook báo cáo cập nhật theo.

## 3.1.0 (24/12/2026)

Mô hình và số liệu giữ nguyên như bản 3.0.0. Bản này chỉ thay đổi ứng dụng web và tài liệu.

**Ứng dụng web**
- Thử mắt: người chơi và mô hình cùng tìm lỗi trên sáu ảnh, chấm theo cùng một luật.
- Xem 3D: bo mạch dựng đứng, mỗi lỗi là một cột cao theo độ tin cậy.
- Trình chiếu: tự chạy qua các ảnh mẫu và phóng tới từng lỗi.
- Khung quét chạy theo từng ô, lỗi hiện ra ngay khi tìm thấy. Thêm kính lúp.
- Trang Mô hình có thêm biểu đồ mAP qua từng giai đoạn.
- Nút đổi giao diện sáng tối, âm báo tùy chọn, bảng phím tắt.
- Hiệu ứng tắt khi máy đặt chế độ giảm chuyển động.
- Chừa chỗ cho huy hiệu của Netlify để không che nút.

**Tài liệu**
- Thêm `CITATION.cff`, hình mới trong README và slide.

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
