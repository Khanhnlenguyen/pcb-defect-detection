<div align="center">

# 🔍 Nhận dạng lỗi trong ảnh PCB

**Phát hiện và phân loại 10 loại lỗi trên bo mạch in bằng YOLOv8, chạy ngay trên trình duyệt**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.9-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8n-111F68)
![ONNX](https://img.shields.io/badge/ONNX_Runtime-Web-005CED?logo=onnx&logoColor=white)

Đồ án môn Học sâu · Nhóm 08 · DHKHMT19A · IUH

[**Dùng thử web**](https://pcb-defect-detection.netlify.app) · [Kết quả](#-kết-quả) · [Dữ liệu](#-dữ-liệu) · [Chạy lại](#-chạy-lại) · [Báo cáo lần 1](#-báo-cáo-lần-1-và-các-lỗi-dữ-liệu-đã-sửa)

<img src="docs/web_demo.png" alt="Web demo đang nhận dạng lỗi trên ảnh bo mạch" width="100%">

</div>

## 📌 Tóm tắt

| Tập test | Ảnh | Lỗi | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall |
|:---|---:|---:|:---:|:---:|:---:|:---:|
| **Ảnh cận cảnh** (DsPCBSD+, 9 lớp) | 2.051 | 4.092 | **0,756** | 0,401 | 0,732 | 0,736 |
| **Ảnh cả bo mạch** (HRIPCB, 6 lớp, bo chưa từng thấy) | 120 | 601 | **0,925** | 0,432 | 0,602 | 0,930 |

<sub>Trung bình theo lớp. Precision và recall đo ở ngưỡng tin cậy 0,25 và IoU 0,5. Số liệu đầy đủ: <a href="docs/metrics.json"><code>docs/metrics.json</code></a>.</sub>

- **10 lớp lỗi** từ hai bộ dữ liệu, thống nhất về một bảng nhãn.
- **Dữ liệu được kiểm tra kỹ**: sửa bảng nhãn sai, bỏ ảnh trùng và 660 ảnh có nhãn lệch ([chi tiết](#-báo-cáo-lần-1-và-các-lỗi-dữ-liệu-đã-sửa)).
- **Tập test tách biệt**: không trùng ảnh gốc với tập train; ảnh bo mạch được chia theo từng bo.
- **Quét cửa sổ trượt** để tìm lỗi chỉ rộng khoảng 15 pixel trên ảnh cả bo.
- **Web không cần máy chủ**: mô hình 12 MB chạy bằng WebAssembly, ảnh không rời khỏi máy người dùng.

## 📊 Kết quả

### Ảnh cận cảnh

<div align="center"><img src="docs/ap_per_class.png" alt="AP từng lớp trên tập test DsPCBSD+" width="78%"></div>

Mô hình làm tốt nhất với lệch lỗ khoan (0,97), chập mạch (0,86), đứt mạch (0,81). Ba lớp khó nhất là dị vật trên mạch (0,60), mẻ cạnh mạch (0,67), gai đồng (0,68): vết lỗi nhỏ hoặc ranh giới mờ.

<div align="center"><img src="docs/predictions_closeup.jpg" alt="So sánh nhãn thật và dự đoán trên 5 ảnh test ngẫu nhiên" width="100%">
<sub>Năm ảnh lấy ngẫu nhiên từ tập test</sub></div>

<details>
<summary><b>Ma trận nhầm lẫn</b></summary>

<div align="center"><img src="docs/confusion_matrix.png" alt="Ma trận nhầm lẫn" width="75%"></div>

Mô hình ít khi gọi nhầm tên lỗi. Phần lớn sai sót là bỏ sót, thể hiện ở cột cuối.

</details>

### Ảnh cả bo mạch

| Lớp | Số lỗi | AP@0.5 | Precision | Recall |
|:---|---:|:---:|:---:|:---:|
| Đứt mạch (`open_circuit`) | 100 | 0,970 | 0,623 | 0,960 |
| Thiếu lỗ (`missing_hole`) | 101 | 0,966 | 0,244 | 0,990 |
| Đồng dư (`spurious_copper`) | 100 | 0,925 | 0,420 | 0,940 |
| Chập mạch (`short`) | 99 | 0,913 | 0,585 | 0,970 |
| Mẻ cạnh mạch (`mouse_bite`) | 100 | 0,905 | 0,864 | 0,890 |
| Gai đồng (`spur`) | 101 | 0,873 | 0,875 | 0,832 |

<div align="center"><img src="docs/predictions_board.jpg" alt="Nhãn thật và dự đoán trên một bo mạch test" width="100%"></div>

Hai bo mạch test không xuất hiện trong tập train. Mô hình tìm được 93% số lỗi, nhưng ở ngưỡng 0,25 còn báo nhầm nhiều (precision 0,60), nhất là lớp thiếu lỗ và đồng dư. Nâng ngưỡng tin cậy sẽ giảm báo nhầm. mAP@0.5:0.95 chỉ đạt 0,43 vì vết lỗi rất nhỏ nên khung khó khít.

## 🌐 Web demo

**Dùng thử: [pcb-defect-detection.netlify.app](https://pcb-defect-detection.netlify.app)**

Mã nguồn nằm trong [`web/`](web/), là trang tĩnh thuần HTML và JavaScript. Người dùng có thể:

- chọn ảnh mẫu, tải lên, kéo thả hoặc dán ảnh;
- chỉnh ngưỡng tin cậy, xem từng lỗi trên ảnh và trong danh sách;
- so kết quả với nhãn thật trên ảnh mẫu;
- lưu ảnh kết quả hoặc chép bảng CSV.

Chạy trên máy:

```bash
python -m http.server 8000 --directory web
# mở http://localhost:8000
```

Bản trực tuyến chạy trên Netlify, cấu hình trong [`netlify.toml`](netlify.toml). Để trang tự cập nhật sau mỗi lần push, vào Netlify và nối dự án với repo này.

## 💾 Dữ liệu

<div align="center"><img src="docs/class_gallery.jpg" alt="Ví dụ của 10 lớp lỗi" width="100%"></div>

| ID | Lớp | Tên tiếng Việt | Mô tả | Nguồn |
|:---:|:---|:---|:---|:---|
| 0 | `short` | Chập mạch | Đồng thừa nối hai đường mạch | Cả hai |
| 1 | `spur` | Gai đồng | Mẩu đồng nhọn chìa ra từ cạnh mạch | Cả hai |
| 2 | `spurious_copper` | Đồng dư | Mảng đồng còn sót lại | Cả hai |
| 3 | `open_circuit` | Đứt mạch | Đường mạch bị gián đoạn | Cả hai |
| 4 | `mouse_bite` | Mẻ cạnh mạch | Cạnh đường mạch bị khuyết | Cả hai |
| 5 | `hole_breakout` | Lệch lỗ khoan | Lỗ khoan lệch, chạm mép vành đồng | DsPCBSD+ |
| 6 | `conductor_scratch` | Xước đường mạch | Vết xước trên mặt đồng | DsPCBSD+ |
| 7 | `conductor_foreign_object` | Dị vật trên mạch | Bụi, cặn trên phần đồng | DsPCBSD+ |
| 8 | `base_foreign_object` | Dị vật trên nền | Bụi, cặn trên phần nền | DsPCBSD+ |
| 9 | `missing_hole` | Thiếu lỗ | Chân linh kiện thiếu lỗ khoan | HRIPCB |

| Bộ dữ liệu | Ảnh gốc | Vai trò |
|:---|---:|:---|
| [DsPCBSD+](https://figshare.com/articles/dataset/DsPCBSD_/24970329) ([bài báo](https://doi.org/10.1038/s41597-024-03656-8)) | 10.259 | Ảnh cận cảnh 226×226 của bo mạch thật |
| [HRIPCB](https://universe.roboflow.com/ma007/hripcb/dataset/3) (CC BY 4.0) | 693 | Ảnh cả bo, 10 mẫu bo mạch, lỗi được ghép nhân tạo |

**Cách chia tập**

| | Train | Validation | Test |
|:---|:---|:---|:---|
| DsPCBSD+ | 7.397 ảnh | 809 ảnh, tách từ tập train gốc | 2.051 ảnh, đúng tập valid chính thức |
| HRIPCB | Bo 01, 04, 05, 07, 09, 10, 11 | Bo 06 | Bo 08 và 12 |

<table><tr>
<td width="50%"><img src="docs/class_distribution.png" alt="Số lỗi theo lớp"></td>
<td width="50%"><img src="docs/defect_sizes.png" alt="Kích thước lỗi theo lớp"></td>
</tr></table>

> [!NOTE]
> Ảnh gốc không nằm trong repo vì dung lượng lớn. Hãy tải từ các link trên. Bản quyền thuộc về tác giả của từng bộ dữ liệu.

## 🧠 Phương pháp

```mermaid
flowchart LR
    A[DsPCBSD+<br/>9 lớp] --> C[Thống nhất<br/>10 lớp]
    B[HRIPCB<br/>6 lớp] --> C
    C --> D[Loại ảnh trùng<br/>chia theo ảnh gốc và bo]
    D --> E[Cắt ô 226×226]
    E --> F[Huấn luyện<br/>YOLOv8n]
    F --> G[Xuất ONNX]
    G --> H[Đánh giá<br/>trên tập test]
    G --> I[Web demo]
```

1. **Đưa hai bộ về cùng tỉ lệ.** Ảnh HRIPCB chụp cả bo nên được cắt thành ô 226×226, đúng cỡ ảnh DsPCBSD+. Nhờ vậy một mô hình học được cả hai.
2. **Huấn luyện ba giai đoạn** từ trọng số `yolov8n.pt`: 16 epoch ở 256 px, 7 epoch ở 320 px, rồi 8 epoch ở 320 px. Hai giai đoạn đầu chạy trước khi phát hiện nhãn HRIPCB bị lệch; giai đoạn cuối học lại trên nhãn đã sửa. Tăng cường bằng lật hai trục, xoay 90°, mosaic, đổi tỉ lệ và màu.
3. **Suy luận.** Ảnh cận cảnh đi thẳng vào mô hình. Ảnh cả bo được đưa về 640×640, quét 16 ô chồng nhau 25%, rồi gộp bằng NMS theo lớp.

<div align="center"><img src="docs/training_curves.png" alt="Loss và mAP qua các epoch" width="100%">
<sub>Đường nét đứt: ranh giới giữa các giai đoạn. Giai đoạn 3 dùng nhãn HRIPCB đã sửa nên tập validation cũng khác.</sub></div>

Toàn bộ quá trình huấn luyện chạy trên 2 nhân CPU, tổng cộng khoảng 3,7 giờ. Có GPU thì nên dùng [`notebooks/train_gpu.ipynb`](notebooks/train_gpu.ipynb) để thử mô hình lớn hơn.

## 🚀 Chạy lại

**Chỉ nhận dạng** (không cần PyTorch):

```bash
pip install -e .
python -m pcbdefect.infer web/samples/12_open_circuit_05.jpg --out ket_qua.jpg
```

```python
from PIL import Image
from pcbdefect.infer import Detector

for d in Detector()(Image.open("anh_pcb.jpg"), conf=0.25):
    print(d["class"], d["score"], d["box"])
```

**Huấn luyện từ đầu**: tải dữ liệu, đặt `DSPCBSD/` và `HRIPCB/` ở thư mục gốc, mỗi bộ có `train/images`, `train/labels`, `valid/...`.

```bash
pip install -r requirements.txt
python -m pcbdefect.prepare --raw . --out data/pcb10
python -m pcbdefect.train --data data/pcb10/data.yaml --epochs 30 --imgsz 320
python -m pcbdefect.evaluate --data data/pcb10
python -m pcbdefect.figures --data data/pcb10
python -m pcbdefect.webassets --data data/pcb10
```

**Kiểm thử**

```bash
pytest -q
node --test tests/detector.test.mjs
```

## 📁 Cấu trúc

```text
├── src/pcbdefect/
│   ├── classes.py      # bảng 10 lớp và ánh xạ ID của từng bộ
│   ├── prepare.py      # làm sạch, chia tập, cắt ô
│   ├── train.py        # huấn luyện
│   ├── infer.py        # suy luận ONNX, cửa sổ trượt
│   ├── evaluate.py     # đánh giá trên tập test
│   ├── figures.py      # vẽ các hình trong docs/
│   └── ...
├── web/                # web demo và mô hình ONNX
├── weights/            # trọng số PyTorch
├── notebooks/          # notebook huấn luyện trên GPU
├── tests/              # kiểm thử Python và JavaScript
├── docs/               # hình và số liệu
└── Nhom08_KiemTraThuongKy01.*   # báo cáo lần 1
```

## 🧾 Báo cáo lần 1 và các lỗi dữ liệu đã sửa

[Notebook](Nhom08_KiemTraThuongKy01.ipynb) và [slide](Nhom08_KiemTraThuongKy01.pptx) của bài thường kỳ 1 được giữ nguyên. Khi làm phiên bản này, nhóm phát hiện bốn vấn đề:

**1. Tên lớp bị gán sai.** Hai thư mục `PCB/` và `DSPCBSD/` đánh số theo bảng 9 lớp của DsPCBSD+, nhưng notebook đọc theo bảng 6 lớp của HRIPCB. Kết quả cũ (mAP@0.5 = 0,731) vì vậy đúng về số nhưng sai về tên:

| ID | Tên trong báo cáo cũ | Lỗi thật sự | AP@0.5 cũ | AP@0.5 mới |
|:---:|:---|:---|:---:|:---:|
| 0 | `missing_hole` | `short` (Chập mạch) | 0,767 | 0,856 |
| 1 | `mouse_bite` | `spur` (Gai đồng) | 0,582 | 0,675 |
| 2 | `open_circuit` | `spurious_copper` (Đồng dư) | 0,723 | 0,739 |
| 3 | `short` | `open_circuit` (Đứt mạch) | 0,750 | 0,811 |
| 4 | `spur` | `mouse_bite` (Mẻ cạnh mạch) | 0,635 | 0,671 |
| 5 | `spurious_copper` | `hole_breakout` (Lệch lỗ khoan) | 0,931 | 0,972 |

Ultralytics còn tự loại các ảnh có ID từ 6 đến 8, nên chỉ 1.034 trên 1.642 ảnh validation được dùng. Lọc lại theo đúng quy tắc này cho ra chính xác số lỗi từng lớp trong log cũ. Hai cột AP đo trên hai tập ảnh khác nhau nên chỉ để tham khảo.

**2. Dữ liệu bị trùng.** 5.453 trên 5.456 ảnh gốc của `PCB/` cũng có trong `DSPCBSD/`, và 333 trên 693 ảnh gốc của HRIPCB nằm ở nhiều tập cùng lúc. Phiên bản này bỏ `PCB/` và chia lại từ đầu.

**3. Nửa số nhãn HRIPCB bị lệch.** Bản HRIPCB trên Roboflow có mỗi ảnh hai bản: bản gốc và bản xoay. Nhãn của bản xoay được chép nguyên từ bản gốc (651 trên 651 cặp giống hệt), nên khung không còn nằm trên vết lỗi. `prepare.py` tự phát hiện và bỏ các ảnh xoay. Ảnh hưởng rất lớn: cùng một mô hình được chấm 0,49 mAP@0.5 với nhãn lệch và 0,88 với nhãn đúng.

**4. Một số hình không phải của nhóm.** Biểu đồ ở mục 6.1, 6.3, 6.7 của notebook và slide 17, 18 là kết quả tham khảo từ nhóm khác. Mọi hình và số liệu trong README này đều do mã nguồn trong repo tạo ra.

## ⚠️ Hạn chế

- Vẫn bỏ sót khoảng 26% lỗi trên ảnh cận cảnh ở ngưỡng 0,25, nhiều nhất là dị vật trên mạch.
- Chỉ mới huấn luyện mô hình nhỏ nhất (YOLOv8n) trên CPU; Faster R-CNN và DETR chưa được huấn luyện nên chưa có so sánh giữa các kiến trúc.
- Lỗi trong HRIPCB được ghép nhân tạo, nên kết quả trên bo mạch thật chụp ở điều kiện khác có thể thấp hơn.
- Ảnh cả bo cần chụp thẳng từ trên xuống và bo chiếm gần hết khung hình.
- Đây là sản phẩm học tập, chưa phù hợp để nghiệm thu bo mạch.

**Hướng phát triển:** huấn luyện mô hình lớn hơn trên GPU, thêm nhiều mẫu bo mạch, so sánh với Faster R-CNN và RT-DETR trên cùng tập test.

## 👥 Nhóm thực hiện

**Nhóm 08**, lớp DHKHMT19A, Trường Đại học Công nghiệp TP.HCM (IUH)

- Nguyễn Lê Nguyên Khánh
- Huỳnh Quốc Anh
- Trần Quang Hưng

Giảng viên hướng dẫn: **TS. Đặng Thị Phúc**

## 📚 Tài liệu tham khảo

1. J. Redmon et al., "You Only Look Once: Unified, Real-Time Object Detection", CVPR, 2016.
2. Ultralytics, [YOLOv8 Documentation](https://docs.ultralytics.com).
3. "A dataset for deep learning based detection of printed circuit board surface defect" (DsPCBSD+), [Scientific Data, 2024](https://doi.org/10.1038/s41597-024-03656-8).
4. "A PCB Dataset for Defects Detection and Classification" (HRIPCB), [arXiv:1901.08204](https://arxiv.org/abs/1901.08204).
