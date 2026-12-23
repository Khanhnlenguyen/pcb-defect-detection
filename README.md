<div align="center">

# 🔍 Nhận dạng lỗi trong ảnh PCB

**Phát hiện vị trí và phân loại 6 loại lỗi trên bo mạch in bằng Deep Learning**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.9-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8n-111F68)
![Kaggle](https://img.shields.io/badge/Kaggle-Tesla_T4-20BEFF?logo=kaggle&logoColor=white)

Kiểm tra thường kỳ 1 · Môn Học sâu (Deep Learning) · Nhóm 08 · Lớp DHKHMT19A

[Notebook](Nhom08_KiemTraThuongKy01.ipynb) · [Slide](Nhom08_KiemTraThuongKy01.pptx) · [Kết quả](#-kết-quả) · [Chạy lại](#-chạy-lại-dự-án)

<img src="docs/bbox_samples_hripcb.png" alt="Ảnh PCB có bounding box nhãn lỗi" width="100%">

<sub>Nhãn gốc (ground truth) trên ba ảnh của bộ HRIPCB</sub>

</div>

## 📌 Giới thiệu

Kiểm tra lỗi bo mạch in (PCB) bằng mắt thường tốn thời gian, phụ thuộc con người và dễ sai sót. Dự án xây dựng mô hình object detection nhận vào một ảnh PCB và trả về:

- **bounding box** của từng vùng lỗi;
- **nhãn** của lỗi, thuộc một trong 6 lớp.

| Kết quả YOLOv8n | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
|:---|:---:|:---:|:---:|:---:|
| 25 epoch, ảnh 640×640, tập validation | **0.731** | **0.365** | **0.840** | **0.538** |

## 🏷️ Các lớp lỗi

| ID | Lớp | Ý nghĩa | Số mẫu |
|:---:|:---|:---|---:|
| 0 | `missing_hole` | Thiếu lỗ | 3.857 |
| 1 | `mouse_bite` | Răng cưa (mẻ cạnh đường mạch) | 14.811 |
| 2 | `open_circuit` | Đứt mạch | 5.888 |
| 3 | `short_circuit` | Chập mạch | 6.475 |
| 4 | `spur` | Gai nhọn | 8.686 |
| 5 | `spurious_copper` | Đồng dư | 9.711 |

<div align="center">
<img src="docs/class_distribution.png" alt="Biểu đồ phân bố 6 lớp lỗi" width="70%">
</div>

Dữ liệu mất cân bằng: `mouse_bite` nhiều gần gấp 4 lần `missing_hole`.

## 💾 Dữ liệu

Số ảnh dưới đây lấy theo lần chạy trong notebook. Tất cả nhãn đều ở định dạng YOLO (`class x_center y_center width height`, chuẩn hóa về [0, 1]).

| Thư mục | Nguồn | Số ảnh |
|:---|:---|---:|
| `PCB/` | [PCB Defect Detection Dataset](https://www.kaggle.com/datasets/liuxiaolong1/pcb-defect-detection-dataset) (Kaggle, trong báo cáo gọi là DeepPCB) | 21.340 |
| `DSPCBSD/` | [DsPCBSD+](https://figshare.com/articles/dataset/DsPCBSD_/24970329) (Figshare) | 10.259 |
| `HRIPCB/` | [HRIPCB](https://universe.roboflow.com/ma007/hripcb/dataset/3) (Roboflow, CC BY 4.0) | 1.386 |
| | **Tổng** | **32.985** |

> [!NOTE]
> Dữ liệu ảnh không nằm trong repo vì dung lượng lớn. Hãy tải từ các link trên. Bản quyền thuộc về tác giả của từng bộ dữ liệu.

## ⚙️ Quy trình

```mermaid
flowchart LR
    A[3 bộ dữ liệu PCB] --> B[Chuẩn hóa về<br/>6 lớp, định dạng YOLO]
    B --> C[Thống kê và<br/>trực quan bounding box]
    C --> D[Gộp dữ liệu<br/>chia 70 / 15 / 15]
    B --> E[Lấy ngẫu nhiên<br/>8.000 ảnh train từ PCB]
    E --> F[Huấn luyện YOLOv8n]
    F --> G[Đánh giá trên<br/>1.034 ảnh validation]
```

1. **Chuẩn hóa nhãn**: đưa về cùng 6 lớp, cắt các tọa độ bounding box vượt khoảng [0, 1].
2. **Gộp dữ liệu**: chia thành 23.089 ảnh train, 4.948 validation và 4.948 test.
3. **Tăng cường dữ liệu** (Albumentations): lật ngang/dọc, xoay ±20°, thay đổi độ sáng và tương phản, thêm nhiễu Gauss.
4. **Huấn luyện**: do giới hạn GPU, YOLOv8n được huấn luyện trên 8.000 ảnh lấy ngẫu nhiên từ bộ `PCB`, không phải toàn bộ dữ liệu gộp.

## 🧠 Mô hình

| Hướng tiếp cận | Mô hình | Trạng thái |
|:---|:---|:---|
| One-stage | YOLOv8n | ✅ Đã huấn luyện và đánh giá |
| Two-stage | Faster R-CNN (ResNet-50 FPN) | 🚧 Có mã nguồn, chưa huấn luyện |
| Transformer | DETR (ResNet-50) | 🚧 Có mã nguồn, chưa huấn luyện |

<details>
<summary><b>Cấu hình huấn luyện YOLOv8n</b></summary>

| Tham số | Giá trị |
|:---|:---|
| Trọng số khởi tạo | `yolov8n.pt` |
| Epoch | 25 |
| Kích thước ảnh | 640 × 640 |
| Batch size | 16 |
| Số tham số | 3.006.818 |
| GFLOPs | 8,1 |
| GPU | Tesla T4 (Kaggle) |
| Phiên bản | Ultralytics 8.4.19, PyTorch 2.9.0 |

</details>

## 📊 Kết quả

Kết quả của YOLOv8n trên tập validation (1.034 ảnh, 2.029 lỗi):

| Lớp | Số lỗi | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
|:---|---:|:---:|:---:|:---:|:---:|
| **Tất cả** | **2.029** | **0.840** | **0.538** | **0.731** | **0.365** |
| `missing_hole` | 130 | 0.858 | 0.606 | 0.767 | 0.341 |
| `mouse_bite` | 681 | 0.883 | 0.245 | 0.582 | 0.215 |
| `open_circuit` | 248 | 0.795 | 0.565 | 0.723 | 0.335 |
| `short_circuit` | 243 | 0.838 | 0.584 | 0.750 | 0.348 |
| `spur` | 288 | 0.684 | 0.562 | 0.635 | 0.250 |
| `spurious_copper` | 439 | 0.980 | 0.665 | 0.931 | 0.703 |

Tốc độ trên Tesla T4: 2,0 ms suy luận và 1,1 ms hậu xử lý cho mỗi ảnh.

<div align="center">
<img src="docs/yolov8n_training_results.png" alt="Đường cong loss và metric qua 25 epoch" width="100%">
</div>

**Nhận xét**

- Loss train và validation cùng giảm, mAP vẫn còn tăng ở các epoch cuối, chưa thấy dấu hiệu overfitting rõ ràng.
- Precision cao nhưng recall thấp: khi mô hình báo lỗi thì thường đúng, nhưng vẫn bỏ sót gần một nửa số lỗi.
- `spurious_copper` được nhận dạng tốt nhất. `mouse_bite` yếu nhất, chỉ tìm được khoảng 25% số lỗi dù là lớp có nhiều mẫu nhất.

## 🚀 Chạy lại dự án

**1. Cài đặt** (nên dùng máy có GPU, Google Colab hoặc Kaggle)

```bash
pip install -r requirements.txt
```

**2. Tải dữ liệu** theo các link ở phần [Dữ liệu](#-dữ-liệu) và sắp xếp như sau:

```text
PCB/
├── train/
│   ├── images/
│   └── labels/
└── valid/
    ├── images/
    └── labels/
```

`DSPCBSD/` và `HRIPCB/` có cấu trúc tương tự; `HRIPCB/` có thêm thư mục `test/`.

**3. Chạy notebook** `Nhom08_KiemTraThuongKy01.ipynb`. Phần xử lý dữ liệu dùng đường dẫn Google Colab, phần huấn luyện dùng đường dẫn Kaggle, vì vậy cần sửa lại đường dẫn cho phù hợp với môi trường của bạn.

Nếu chỉ muốn huấn luyện YOLOv8n trên máy cá nhân, tạo `pcb.yaml`:

```yaml
path: /duong/dan/toi/PCB
train: train/images
val: valid/images
names:
  0: missing_hole
  1: mouse_bite
  2: open_circuit
  3: short_circuit
  4: spur
  5: spurious_copper
```

rồi chạy:

```python
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
model.train(data="pcb.yaml", epochs=25, imgsz=640, batch=16)

results = model.predict("anh_pcb.jpg", conf=0.25)
results[0].show()
```

## 📁 Cấu trúc repo

```text
.
├── Nhom08_KiemTraThuongKy01.ipynb   # Toàn bộ mã nguồn và kết quả chạy
├── Nhom08_KiemTraThuongKy01.pptx    # Slide báo cáo
├── Link Datasets.txt                # Link các bộ dữ liệu
├── docs/                            # Hình ảnh dùng trong README
├── requirements.txt
└── README.md
```

## ⚠️ Hạn chế và hướng phát triển

**Hạn chế**

- Mới huấn luyện YOLOv8n; Faster R-CNN và DETR chưa chạy nên chưa có bảng so sánh.
- Chỉ dùng một phần dữ liệu và 25 epoch; chưa đánh giá trên tập test.
- Phần lớn ảnh trong `PCB/` trùng ảnh gốc với `DSPCBSD/`. Cần loại trùng trước khi gộp và chia tập để tránh rò rỉ dữ liệu.

**Hướng phát triển**

- [ ] Loại ảnh trùng, chia lại tập theo ảnh gốc
- [ ] Huấn luyện trên toàn bộ dữ liệu với nhiều epoch hơn
- [ ] Hoàn thiện và huấn luyện Faster R-CNN, DETR
- [ ] So sánh các mô hình theo mAP, FPS và dung lượng
- [ ] Cải thiện recall cho `mouse_bite` và `spur`

## 👥 Nhóm thực hiện

**Nhóm 08**, lớp DHKHMT19A, Trường Đại học Công nghiệp TP.HCM (IUH)

- Nguyễn Lê Nguyên Khánh
- Huỳnh Quốc Anh
- Trần Quang Hưng

Giảng viên hướng dẫn: **TS. Đặng Thị Phúc**

## 📚 Tài liệu tham khảo

1. J. Redmon, S. Divvala, R. Girshick, A. Farhadi, "You Only Look Once: Unified, Real-Time Object Detection", CVPR, 2016.
2. Ultralytics, [YOLOv8 Documentation](https://docs.ultralytics.com), 2023.
3. Y. Zhang, X. Chen, "Deep Learning-Based PCB Defect Detection", Applied Sciences, vol. 10, no. 18, 2020.
4. T. Tang et al., [DeepPCB](https://github.com/tangsanli5201/DeepPCB), GitHub.
5. K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition", CVPR, 2016.
