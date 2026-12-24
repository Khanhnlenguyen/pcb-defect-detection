# Model card: YOLOv8n 10 lớp cho lỗi bo mạch in

| | |
|:---|:---|
| **Kiến trúc** | YOLOv8n, 3 triệu tham số, tinh chỉnh từ trọng số COCO |
| **File** | [`weights/pcb10.pt`](weights/pcb10.pt) (PyTorch), [`web/model/pcb10.onnx`](web/model/pcb10.onnx) (ONNX, opset 17, 13 MB) |
| **Đầu vào** | Ảnh RGB, 416×416 pixel, giá trị 0 đến 1 |
| **Đầu ra** | Khung, tên lớp và độ tin cậy cho 10 loại lỗi |
| **Ngưỡng khuyên dùng** | 0,25 cho ảnh cận cảnh, 0,475 cho ảnh cả bo (quét kỹ), lưu trong [`web/model/config.json`](web/model/config.json) |
| **Phiên bản** | 3.0.0, tháng 12 năm 2026 (dùng trong ứng dụng 3.1.0) |

## Dùng để làm gì

- Học tập và minh họa bài toán phát hiện lỗi trên bo mạch trần (chưa gắn linh kiện).
- Gợi ý vùng nghi ngờ để người kiểm tra xem lại.

**Không nên dùng** để tự động nghiệm thu sản phẩm, để kiểm tra lỗi hàn hoặc linh kiện, hay cho ảnh chụp nghiêng, mờ, thiếu sáng.

## Dữ liệu huấn luyện

- DsPCBSD+: 7.397 ảnh cận cảnh 226×226 của lỗi thật.
- HRIPCB: 3.577 ô 226×226 cắt từ 7 mẫu bo mạch, lỗi được ghép nhân tạo.

Mô tả cách làm sạch và chia tập nằm ở [mục 3 của README](README.md#3-dữ-liệu-và-các-lỗi-dữ-liệu-đã-sửa).

## Kết quả

| Tập kiểm tra | Ảnh | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
|:---|---:|:---:|:---:|:---:|:---:|
| Ảnh cận cảnh, quét kỹ | 2.051 | 0,798 | 0,421 | 0,78 | 0,75 |
| Ảnh cận cảnh, quét nhanh | 2.051 | 0,763 | 0,399 | 0,71 | 0,76 |
| Ảnh cả bo, quét kỹ | 120 | 0,956 | 0,496 | 0,85 | 0,94 |
| Ảnh cả bo, quét nhanh | 120 | 0,930 | 0,472 | 0,74 | 0,94 |

## Rủi ro đã biết

- Còn bỏ sót nhiều ở ảnh cận cảnh: mô hình chỉ tìm được 58% số lỗi dị vật trên mạch, 64% gai đồng và 65% xước đường mạch.
- Hay báo nhầm **thiếu lỗ** trên ảnh cả bo: recall 0,98 nhưng precision chỉ 0,25. Bo mẫu 08 luôn bị báo ở đúng 5 chân vuông. Bỏ riêng lớp này ra thì precision trung bình của 5 lớp còn lại là 0,97. Trên web có thể đặt bo chuẩn để bỏ qua các vị trí này.
- Chỉ kiểm tra trên hai mẫu bo mạch màu xanh lá. Bo màu khác chưa được đo.
- Điểm tin cậy không phải xác suất đúng. Hãy chọn ngưỡng theo đường cong ở [mục 6.3](README.md#63-chọn-ngưỡng-tin-cậy).

## Giấy phép

Mô hình được huấn luyện bằng Ultralytics (AGPL-3.0) trên dữ liệu của bên thứ ba. Người dùng lại cần tuân theo điều khoản của các bên đó.
