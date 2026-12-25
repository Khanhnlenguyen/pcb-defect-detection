<div align="center">

# Nhận dạng lỗi trong ảnh PCB

**Tìm vị trí và gọi tên 10 loại lỗi trên bo mạch in bằng YOLOv8, chạy ngay trên trình duyệt**

[![Web](https://img.shields.io/badge/web-dùng_thử-1f77b4?logo=githubpages&logoColor=white)](https://khanhnlenguyen.github.io/pcb-defect-detection/)
[![Kiểm thử](https://github.com/Khanhnlenguyen/pcb-defect-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Khanhnlenguyen/pcb-defect-detection/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-huấn_luyện-EE4C2C?logo=pytorch&logoColor=white)
![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8n-111F68)
![ONNX](https://img.shields.io/badge/ONNX_Runtime-suy_luận-005CED?logo=onnx&logoColor=white)

Đồ án môn Học sâu, Nhóm 08, lớp DHKHMT19A, Trường Đại học Công nghiệp TP.HCM

[**Dùng thử web**](https://khanhnlenguyen.github.io/pcb-defect-detection/) &nbsp;|&nbsp; [**Slide báo cáo**](bao-cao/Nhom08_BaoCaoCapNhat.pptx) &nbsp;|&nbsp; [**Notebook kết quả**](notebooks/bao_cao_ket_qua.ipynb) &nbsp;|&nbsp; [Model card](MODEL_CARD.md) &nbsp;|&nbsp; [Nhật ký thay đổi](CHANGELOG.md)

<img src="docs/images/web_demo.gif" alt="Web quét một bo mạch, phóng tới lỗi, xem 3D, chơi Thử mắt và mở thư viện lỗi" width="92%">
<br><em>Quay từ trang thật, đoạn quét được tua nhanh</em>

</div>

## Mục lục

1. [Tóm tắt](#1-tóm-tắt)
2. [Bài toán và 10 loại lỗi](#2-bài-toán-và-10-loại-lỗi)
3. [Dữ liệu và các lỗi dữ liệu đã sửa](#3-dữ-liệu-và-các-lỗi-dữ-liệu-đã-sửa)
4. [Phương pháp](#4-phương-pháp)
5. [Huấn luyện](#5-huấn-luyện)
6. [Kết quả](#6-kết-quả)
7. [Ứng dụng web](#7-ứng-dụng-web)
8. [Cài đặt và chạy lại](#8-cài-đặt-và-chạy-lại)
9. [Cấu trúc thư mục](#9-cấu-trúc-thư-mục)
10. [Hạn chế và hướng phát triển](#10-hạn-chế-và-hướng-phát-triển)
11. [Nhóm thực hiện](#11-nhóm-thực-hiện)
12. [Tài liệu tham khảo](#12-tài-liệu-tham-khảo)

## 1. Tóm tắt

| Tập kiểm tra | Ảnh | Lỗi | mAP@0.5 | mAP@0.5:0.95 | Precision | Recall | F1 |
|:---|---:|---:|:---:|:---:|:---:|:---:|:---:|
| **Ảnh cận cảnh** (DsPCBSD+, 9 lớp) | 2.051 | 4.092 | **0,82** | 0,46 | 0,78 | 0,79 | 0,78 |
| **Ảnh cả bo** (HRIPCB, 6 lớp, bo chưa từng thấy) | 120 | 601 | **0,96** | 0,50 | 0,85 | 0,94 | 0,89 |

Chỉ số là trung bình theo lớp. Precision, recall và F1 đo ở ngưỡng tin cậy 0,25 (cận cảnh) và 0,475 (cả bo). Hai ngưỡng này được chọn trên tập validation, không nhìn vào tập kiểm tra. Số liệu đầy đủ nằm trong [`docs/metrics.json`](docs/metrics.json).

Các biểu đồ và ảnh kết quả bên dưới do [`notebooks/bao_cao_ket_qua.ipynb`](notebooks/bao_cao_ket_qua.ipynb) vẽ ra khi chạy thật trên dữ liệu và mô hình của nhóm. Mở notebook là thấy mã và kết quả của từng ô.

- **10 loại lỗi** gộp từ hai bộ dữ liệu, dùng chung một bảng nhãn.
- **Dữ liệu được kiểm tra lại từ đầu**: sửa bảng tên lớp bị gán sai, bỏ thư mục ảnh trùng, bỏ 660 ảnh có nhãn lệch.
- **Tập kiểm tra tách biệt**: không trùng ảnh gốc với tập huấn luyện, ảnh cả bo được chia theo mẫu bo.
- **Quét cửa sổ trượt và nhìn bốn lần** để bắt được các vết lỗi chỉ rộng hơn chục pixel.
- **Huấn luyện trên cả CPU lẫn GPU**, so ba mô hình, chỉ thay mô hình đang dùng khi validation cho thấy phần hơn là thật.
- **Ứng dụng web không cần máy chủ**: có phán định đạt hay loại, kiểm tra hàng loạt, in phiếu kiểm tra, xem 3D, trình chiếu và trò chơi thi tìm lỗi với mô hình.

## 2. Bài toán và 10 loại lỗi

Trên dây chuyền sản xuất, mỗi bo mạch phải được kiểm tra sau khi ăn mòn và trước khi xuất xưởng [16]. Kiểm tra bằng mắt chậm và dễ sót, vì một vết đứt có thể chỉ rộng hơn chục pixel giữa hàng trăm đường mạch.

- **Đầu vào**: ảnh cận cảnh một vùng nhỏ, hoặc ảnh chụp cả bo.
- **Đầu ra**: vị trí từng lỗi (khung chữ nhật), tên lỗi và độ tin cậy.

<div align="center"><img src="docs/images/class_gallery.jpg" alt="Mỗi cột là một loại lỗi với bốn ví dụ lấy từ tập huấn luyện" width="100%"></div>

| ID | Lớp | Tên tiếng Việt | Nhận ra bằng mắt | Hậu quả thường gặp | Nguồn |
|:---:|:---|:---|:---|:---|:---|
| 0 | `short` | Chập mạch | Đồng thừa nối hai đường mạch | Dòng điện đi sai đường | Cả hai |
| 1 | `spur` | Gai đồng | Mẩu đồng nhọn chìa ra từ cạnh mạch | Dễ chập với mạch bên cạnh | Cả hai |
| 2 | `spurious_copper` | Đồng dư | Mảng đồng còn sót trên nền | Giảm khoảng cách cách điện | Cả hai |
| 3 | `open_circuit` | Đứt mạch | Đường mạch bị gián đoạn | Mất kết nối | Cả hai |
| 4 | `mouse_bite` | Mẻ cạnh mạch | Cạnh đường mạch bị khuyết | Mạch yếu, dễ đứt khi tải lớn | Cả hai |
| 5 | `hole_breakout` | Lệch lỗ khoan | Lỗ khoan chạm hoặc vượt mép vành đồng | Chân linh kiện tiếp xúc kém | DsPCBSD+ |
| 6 | `conductor_scratch` | Xước đường mạch | Vết xước trên mặt đồng | Mạch mỏng đi, dễ oxy hóa | DsPCBSD+ |
| 7 | `conductor_foreign_object` | Dị vật trên mạch | Bụi hoặc cặn trên phần đồng | Ảnh hưởng lớp phủ và hàn | DsPCBSD+ |
| 8 | `base_foreign_object` | Dị vật trên nền | Bụi hoặc cặn trên phần nền | Có thể gây chập nếu dẫn điện | DsPCBSD+ |
| 9 | `missing_hole` | Thiếu lỗ | Vành đồng không có lỗ khoan | Không cắm được linh kiện | HRIPCB |

## 3. Dữ liệu và các lỗi dữ liệu đã sửa

### 3.1. Nguồn dữ liệu

| Bộ dữ liệu | Ảnh gốc | Mô tả | Vai trò |
|:---|---:|:---|:---|
| [DsPCBSD+](https://figshare.com/articles/dataset/DsPCBSD_/24970329) [16] | 10.259 | Ảnh 226×226 của lỗi thật trên dây chuyền sản xuất, 9 loại lỗi | Huấn luyện, validation, kiểm tra cận cảnh |
| [HRIPCB](https://universe.roboflow.com/ma007/hripcb/dataset/3) [17] | 693 | Ảnh cả bo của 10 mẫu bo mạch, lỗi được ghép nhân tạo, 6 loại lỗi | Huấn luyện, validation, kiểm tra cả bo |

<table><tr>
<td width="50%"><img src="docs/images/class_distribution.png" alt="Số lỗi của từng loại trong ba tập"></td>
<td width="50%"><img src="docs/images/defect_sizes.png" alt="Kích thước lỗi của từng loại"></td>
</tr><tr>
<td align="center">Gai đồng nhiều gấp hơn 5 lần thiếu lỗ</td>
<td align="center">Quá nửa số loại lỗi có kích thước trung vị dưới 20 pixel</td>
</tr></table>

> [!NOTE]
> Ảnh gốc không nằm trong repo vì dung lượng lớn. Bản quyền thuộc về tác giả của từng bộ dữ liệu.

### 3.2. Lỗi thứ nhất: tên lớp bị gán sai

Báo cáo lần 1 đọc cả ba thư mục `PCB/`, `DSPCBSD/` và `HRIPCB/` bằng cùng một bảng 6 lớp. Thật ra `PCB/` và `DSPCBSD/` đánh số theo bảng 9 lớp của DsPCBSD+, chỉ `HRIPCB/` dùng bảng 6 lớp.

<div align="center"><img src="docs/images/wrong_names.jpg" alt="Sáu ID với tên cũ và tên đúng, ví dụ ID 0 từng được gọi là missing_hole nhưng thật ra là chập mạch" width="100%"></div>

Khi `data.yaml` khai báo 6 lớp, Ultralytics còn bỏ qua mọi ảnh có ID từ 6 trở lên. Lọc lại `PCB/valid` theo đúng quy tắc đó cho ra số liệu trùng hoàn toàn với log cũ, nên đây chính là điều đã xảy ra:

| | Số ảnh | ID 0 | ID 1 | ID 2 | ID 3 | ID 4 | ID 5 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Log của báo cáo lần 1 | 1.034 | 130 | 681 | 248 | 243 | 288 | 439 |
| Đếm lại sau khi lọc | 1.034 | 130 | 681 | 248 | 243 | 288 | 439 |

### 3.3. Lỗi thứ hai: nửa số nhãn HRIPCB nằm sai chỗ

Bản HRIPCB trên Roboflow có hai bản cho mỗi ảnh: bản gốc và bản xoay một góc ngẫu nhiên. Nhãn của bản xoay được chép nguyên từ bản gốc, giống hệt nhau ở **656 trên 656 cặp**, nên khung không còn nằm trên vết lỗi.

<div align="center"><img src="docs/images/rotated_labels.jpg" alt="Bên trái khung nằm đúng vết đứt, bên phải ảnh đã xoay nên khung lệch" width="92%"></div>

`prepare.py` tự tìm và bỏ 660 ảnh xoay bằng cách so từng ảnh với ảnh đại diện của cùng mẫu bo. Ảnh hưởng của lỗi này rất lớn: **cùng một mô hình** được chấm 0,49 mAP@0.5 với nhãn lệch và 0,88 với nhãn đúng.

### 3.4. Lỗi thứ ba: ảnh trùng giữa các thư mục

<div align="center"><img src="docs/images/duplicate_images.jpg" alt="Một ảnh gốc trong DSPCBSD và ba bản sao đã biến đổi của nó trong PCB" width="78%"></div>

- 5.453 trên 5.456 ảnh gốc của `PCB/` cũng có trong `DSPCBSD/`. Thư mục `PCB/` chỉ là bản tăng cường của bộ kia.
- 1.639 trên 1.642 ảnh của `PCB/valid` có bản gốc nằm trong `DSPCBSD/train`. Gộp các thư mục như dự định ban đầu sẽ làm lộ ảnh kiểm tra cho mô hình, một dạng rò rỉ dữ liệu rất phổ biến trong nghiên cứu học máy [21].
- 333 trên 693 ảnh gốc của HRIPCB nằm ở nhiều hơn một tập.

Phiên bản này bỏ hẳn `PCB/` và chia lại từ đầu. Trong 24.726 ảnh tải về, 13.778 ảnh (56%) bị loại, gồm 13.081 ảnh của `PCB/`, 660 ảnh xoay lệch nhãn và 37 ảnh lặp lại:

<div align="center"><img src="docs/images/data_split.png" alt="Số ảnh của ba thư mục tải về: phần bỏ, phần huấn luyện, validation và kiểm tra" width="100%"></div>

<div align="center"><em>Đếm theo ảnh tải về. Sau đó mỗi ảnh cả bo trong tập huấn luyện được cắt thành 7 ô.</em></div>

### 3.5. Cách chia tập

| | Huấn luyện | Validation | Kiểm tra |
|:---|:---|:---|:---|
| **DsPCBSD+** | 7.397 ảnh | 809 ảnh, tách từ tập train gốc | 2.051 ảnh, đúng tập valid chính thức |
| **HRIPCB** | Bo 01, 04, 05, 07, 09, 10, 11 (3.577 ô) | Bo 06 (60 ảnh, 251 ô) | Bo 08 và 12 (120 ảnh, 601 lỗi) |

Chia theo mẫu bo thay vì theo ảnh giúp phép đo trả lời đúng câu hỏi cần biết: mô hình làm việc ra sao trên một bo mạch nó chưa từng thấy.

<div align="center"><img src="docs/images/board_map.jpg" alt="Mười mẫu bo của HRIPCB, mỗi chấm vàng là một lỗi, tên bo ghi kèm tập" width="100%">
<br><em>Mỗi chấm vàng là vị trí một lỗi, gộp từ mọi ảnh của cùng mẫu bo. Bảy bo để học, một bo để chọn mô hình, hai bo chỉ dùng để chấm.</em></div>

## 4. Phương pháp

<div align="center"><img src="docs/images/pipeline.jpg" alt="Sáu bước: hai bộ dữ liệu, bỏ ảnh có nhãn lệch, chia theo mẫu bo, cắt ô 226 x 226, chạy YOLOv8n, gộp ô và ra kết quả" width="100%"></div>

Mọi hình trong sơ đồ là ảnh thật của dự án. Bước 2: khung đỏ là nhãn bị lệch vì ảnh đã xoay. Bước 3: màu viền cho biết bo thuộc tập train, valid hay test. Bước 5: phản ứng của tầng 2 trong mạng với ô viền đỏ ở bước 4. Bước 6: các vết đứt mô hình tìm được trên bo 12, bo không có trong tập huấn luyện.

### 4.1. Mô hình

YOLOv8n [2] kế thừa ý tưởng một giai đoạn của YOLO [1]: một lần chạy cho ra cả khung lẫn tên lớp. Mạng xương sống dùng kết nối tắt kiểu ResNet [5], phần cổ kết hợp đặc trưng nhiều tỉ lệ kiểu FPN [4] nên phù hợp với lỗi có kích thước rất khác nhau. Bản `n` có 3 triệu tham số, đủ nhẹ để chạy trong trình duyệt.

| Thành phần | Lựa chọn | Tài liệu |
|:---|:---|:---:|
| Gán mẫu dương | Task-aligned assigner | [6] |
| Loss tọa độ | CIoU và Distribution Focal Loss | [7], [8] |
| Bộ tối ưu | AdamW, tốc độ học giảm theo cosine | [9], [10] |
| Tăng cường | Mosaic, lật ngang, lật dọc, dịch, đổi tỉ lệ, đổi màu | [11] |
| Khởi tạo | Trọng số huấn luyện trước trên COCO | [3], [12] |

Hình dưới cho thấy mạng nhìn một ảnh cận cảnh ra sao. Tầng 2 bắt các cạnh của đường mạch, tầng 4 và 6 sáng lên ở đúng năm chỗ mạch bị đứt, tầng 9 chỉ còn 13×13 ô nhưng mỗi ô nhìn được cả một vùng rộng.

<div align="center"><img src="docs/images/network.jpg" alt="Ảnh vào, bản đồ kích hoạt của bốn tầng, và kết quả với các khung lỗi" width="100%"></div>

### 4.2. Cắt ô cho ảnh cả bo

Lỗi trong ảnh cả bo nhỏ hơn nhiều so với cả ảnh. Theo ý tưởng của SAHI [14], ảnh được đưa về 640×640 rồi chia thành 16 ô 226×226 chồng nhau 25%. Mỗi ô có cùng tỉ lệ với ảnh DsPCBSD+, nhờ vậy mô hình học được từ cả hai bộ dữ liệu cùng lúc.

<div align="center"><img src="docs/images/sliding_window.jpg" alt="Ba bước: chia ô, nhận dạng từng ô phóng to, gộp kết quả" width="100%"></div>

### 4.3. Nhìn bốn lần rồi gộp

Ảnh bo mạch không có chiều trên dưới cố định, nên mỗi ô được nhận dạng ở bốn hướng: gốc, lật ngang, lật dọc và lật cả hai. Kết quả được gộp bằng Weighted Boxes Fusion [15]: tọa độ lấy trung bình theo điểm tin cậy, còn khung chỉ xuất hiện ở một hướng thì bị hạ điểm.

<div align="center"><img src="docs/images/four_views.jpg" alt="Một ảnh ở bốn hướng, quét một lần bỏ sót lỗi mà gộp bốn lần tìm thấy" width="100%"></div>

| mAP@0.5 trên tập kiểm tra | Quét nhanh (1 lần) | Quét kỹ (4 lần) | Tăng thêm |
|:---|:---:|:---:|:---:|
| Ảnh cận cảnh | 0,796 | **0,821** | 2,5 điểm |
| Ảnh cả bo | 0,923 | **0,956** | 3,3 điểm |

### 4.4. Cả quy trình quét

Hai kiểu ảnh đi qua cùng một đoạn mã, chỉ khác bước cắt ô và mô hình được dùng. Bảng ghi chế độ quét kỹ, cách chọn mô hình nằm ở [mục 5.3](#53-mỗi-kiểu-ảnh-dùng-mô-hình-nào).

| Bước | Ảnh cận cảnh | Ảnh cả bo |
|:---|:---|:---|
| 1. Cắt ô | Không cần, ảnh đã nhỏ | 16 ô 226×226, chồng nhau 25% |
| 2. Nhìn bốn hướng | Gốc, lật ngang, lật dọc, lật cả hai | Như bên trái, cho từng ô |
| 3. Nhận dạng | YOLOv8n số 1, học 150 epoch trên GPU | YOLOv8n số 2, học bốn giai đoạn trên CPU |
| 4. Gộp khung | Weighted Boxes Fusion giữa bốn hướng | Weighted Boxes Fusion, rồi NMS giữa các ô |

## 5. Huấn luyện

<div align="center"><img src="docs/images/augmentation.jpg" alt="Các ảnh huấn luyện sau khi ghép mosaic, lật và đổi màu" width="88%">
<br><em>Một phần batch huấn luyện sau khi tăng cường. Số trên khung là ID lớp.</em></div>

### 5.1. Bốn giai đoạn trên CPU

| Giai đoạn | Epoch | Kích thước ảnh | Tốc độ học đầu | Ghi chú |
|:---:|:---:|:---:|:---:|:---|
| 1 | 16 | 256×256 | 0,001 | Khởi đầu từ trọng số COCO |
| 2 | 7 | 320×320 | 0,0006 | Tăng độ phân giải |
| 3 | 8 | 320×320 | 0,0008 | Học lại với nhãn HRIPCB đã sửa |
| 4 | 6 | 416×416 | 0,0006 | Tăng độ phân giải lần cuối |

Giai đoạn sau học tiếp từ trọng số tốt nhất của giai đoạn trước. Toàn bộ chạy trên 2 nhân CPU, tổng cộng khoảng 5,3 giờ. Phép tính bfloat16 (`--cpu-bf16`) giúp mỗi epoch nhanh hơn trên CPU có hỗ trợ.

<div align="center"><img src="docs/images/training_curves.png" alt="Loss và mAP qua các epoch của giai đoạn 3 và 4" width="100%">
<br><em>Log của giai đoạn 3 (8 epoch) và giai đoạn 4 (6 epoch), đường nét đứt là ranh giới.</em></div>

Log từng epoch của giai đoạn 1 và 2 không còn giữ. Kết quả cuối mỗi giai đoạn nằm ở [mục 5.4](#54-mỗi-bước-đóng-góp-bao-nhiêu).

<div align="center"><img src="docs/images/notebook_log.png" alt="Ảnh chụp JupyterLab: bảng log huấn luyện và biểu đồ" width="100%">
<br><em>Ảnh chụp màn hình notebook, phần đọc log huấn luyện</em></div>

### 5.2. Học lại từ đầu trên GPU

Khi quy trình đã ổn định, nhóm huấn luyện lại hai mô hình từ trọng số COCO trên Kaggle, mỗi mô hình một GPU T4, cùng dữ liệu và cùng cách chia tập. Notebook [`train_gpu.ipynb`](notebooks/train_gpu.ipynb) còn nguyên kết quả của lần chạy này.

<div align="center"><img src="docs/images/gpu_curves.png" alt="mAP theo epoch, mAP theo thời gian và box loss của YOLOv8n và YOLOv8s" width="100%">
<br><em>Đo trên validation. Cả hai mô hình đạt mAP@0.5 cao nhất là 0,818.</em></div>

| | YOLOv8n trên CPU | YOLOv8n trên GPU | YOLOv8s trên GPU |
|:---|:---:|:---:|:---:|
| Đầu vào | 416×416 | 416×416 | 640×640 |
| Số tham số | 3,0 triệu | 3,0 triệu | 11,1 triệu |
| Phép tính cho mỗi ô ảnh | 3,5 GFLOPs | 3,5 GFLOPs | 28,7 GFLOPs |
| Epoch | 37 | 150 | 80 |
| Thời gian | 5,3 giờ | 2,6 giờ | 3,4 giờ |
| mAP@0.5 cận cảnh, quét kỹ | 0,798 | 0,821 | 0,823 |
| mAP@0.5 cả bo, quét kỹ | 0,956 | 0,937 | 0,973 |

- **Mô hình lớn gấp gần 4 lần chỉ hơn 0,2 điểm trên ảnh cận cảnh.** Loss trên validation ngừng giảm từ khoảng epoch 60 trong khi loss huấn luyện vẫn giảm. Với loại ảnh này, thêm dữ liệu có lẽ giúp nhiều hơn tăng kích thước mô hình.
- **Học lâu hơn không phải lúc nào cũng tốt.** Bản GPU của YOLOv8n hơn bản CPU 2,3 điểm trên ảnh cận cảnh, nhưng kém 1,9 điểm trên hai mẫu bo lạ.
- **YOLOv8s tốt nhất trên bo lạ**, đổi lại cần gấp khoảng 8 lần phép tính nên quá chậm cho trình duyệt. Trọng số của nó có sẵn ở [`weights/yolov8s_640.pt`](weights/yolov8s_640.pt).

### 5.3. Mỗi kiểu ảnh dùng mô hình nào

Trang web tải được cả hai bản YOLOv8n, nên nhóm đo ba phương án trên **validation**: chỉ dùng mô hình 2 (bản CPU, đang dùng từ phiên bản 3), chỉ dùng mô hình 1 (bản GPU), và chia bốn hướng nhìn cho cả hai rồi gộp. Số phép tính của ba phương án bằng nhau.

Mô hình đang dùng chỉ bị thay khi có bằng chứng rõ. Nhóm bốc lại ngẫu nhiên các ảnh validation 2.000 lần (bootstrap theo cặp [28]) và yêu cầu khoảng 95% của phần hơn nằm trọn trên 0:

| mAP@0.5 trên validation | Mô hình 2 (đang dùng) | Mô hình 1 | Phối hợp |
|:---|:---:|:---:|:---:|
| Ảnh cận cảnh, quét kỹ | 0,766 | **0,811** (+2,8 đến +5,9) | 0,807 (+3,0 đến +5,1) |
| Ảnh cận cảnh, quét nhanh | 0,734 | **0,775** (+2,0 đến +5,9) | – |
| Ảnh cả bo, quét kỹ | **0,928** | 0,945 (−0,3 đến +4,1) | 0,944 (−0,1 đến +3,4) |
| Ảnh cả bo, quét nhanh | 0,867 | **0,930** (+3,0 đến +9,5) | – |

Trong ngoặc là khoảng 95% của phần hơn so với mô hình 2, tính bằng điểm. In đậm là phương án được chọn, ghi trong [`config.json`](web/model/config.json).

- **Ảnh cận cảnh chuyển sang mô hình 1.** Phần hơn rõ ràng ở cả hai chế độ quét.
- **Ảnh cả bo khi quét kỹ vẫn giữ mô hình 2.** Hai phương án kia có điểm cao hơn trên bo 06, nhưng validation chỉ có một mẫu bo với 302 lỗi nên phần hơn chưa vượt qua sai số. Trên hai mẫu bo của tập kiểm tra, mô hình 1 đạt 0,937, thấp hơn 0,956 của mô hình 2.

> [!NOTE]
> Notebook trên Kaggle in sẵn điểm kiểm tra của từng mô hình riêng lẻ, nên khi đặt ra quy tắc trên, nhóm đã thấy các số đó. Vì vậy điểm ảnh cả bo có thể hơi lạc quan.

So trên tập kiểm tra, bộ hai mô hình gần bằng YOLOv8s ở ảnh cận cảnh và kém 1,7 điểm ở ảnh cả bo, nhưng chỉ cần khoảng một phần tám số phép tính:

<div align="center"><img src="docs/images/candidates.png" alt="mAP@0.5 của bốn phương án trên hai tập kiểm tra" width="100%"></div>

Để cả hai mô hình vừa với một trang web, trọng số được lưu ở 16 bit thay vì 32 bit. Hai file cộng lại 12,8 MB, xấp xỉ một file trước đây, và điểm số không đổi. Trung bình trọng số của hai giai đoạn CPU [27] cũng đã được thử, nhưng không hơn khi quét kỹ (0,925 so với 0,928 trên validation ảnh cả bo).

### 5.4. Mỗi bước đóng góp bao nhiêu

Biểu đồ dưới chấm lại mô hình sau mỗi bước trên **cùng một tập kiểm tra** với nhãn đúng:

<div align="center"><img src="docs/images/progress.png" alt="mAP@0.5 của từng bước trên hai tập kiểm tra" width="100%"></div>

## 6. Kết quả

<div align="center"><img src="docs/images/iou.jpg" alt="Ba dự đoán thật với IoU thấp, vừa đủ và cao so với nhãn thật" width="82%"></div>

Một khung được tính là đúng khi trùng loại lỗi và IoU với khung thật từ 0,5 trở lên. Precision là tỉ lệ khung báo đúng, recall là tỉ lệ lỗi tìm được. AP@0.5 của một loại là diện tích dưới đường precision và recall của loại đó.

<div align="center"><img src="docs/images/notebook_danh_gia.png" alt="Ảnh chụp JupyterLab: ô mã chấm điểm và kết quả in ra" width="100%">
<br><em>Ảnh chụp màn hình notebook sau khi chấm trên tập kiểm tra</em></div>

### 6.1. Độ chính xác từng loại lỗi

<div align="center"><img src="docs/images/ap_per_class.png" alt="AP@0.5 của từng loại lỗi ở hai tập kiểm tra" width="100%"></div>

Ba loại dễ nhận nhất là lệch lỗ khoan (0,98), chập mạch (0,90) và dị vật trên nền (0,87). Ba loại khó nhất là dị vật trên mạch (0,70), xước đường mạch (0,74) và mẻ cạnh mạch (0,77): vết lỗi thường nhỏ, mờ hoặc ranh giới với loại khác không rõ.

| Loại lỗi | Số lỗi | AP@0.5 | AP@0.5:0.95 | Precision | Recall | AP@0.5 trên ảnh cả bo |
|:---|---:|:---:|:---:|:---:|:---:|:---:|
| Lệch lỗ khoan (`hole_breakout`) | 608 | **0,98** | 0,81 | 0,86 | 0,97 | – |
| Chập mạch (`short`) | 169 | **0,90** | 0,52 | 0,85 | 0,89 | 0,96 |
| Dị vật trên nền (`base_foreign_object`) | 346 | **0,87** | 0,41 | 0,82 | 0,87 | – |
| Đứt mạch (`open_circuit`) | 338 | **0,85** | 0,45 | 0,72 | 0,86 | 0,99 |
| Đồng dư (`spurious_copper`) | 285 | **0,80** | 0,43 | 0,77 | 0,79 | 0,98 |
| Gai đồng (`spur`) | 929 | **0,78** | 0,32 | 0,78 | 0,71 | 0,94 |
| Mẻ cạnh mạch (`mouse_bite`) | 546 | **0,77** | 0,32 | 0,81 | 0,73 | 0,98 |
| Xước đường mạch (`conductor_scratch`) | 448 | **0,74** | 0,46 | 0,68 | 0,71 | – |
| Dị vật trên mạch (`conductor_foreign_object`) | 423 | **0,70** | 0,39 | 0,70 | 0,61 | – |
| Thiếu lỗ (`missing_hole`) | – | – | – | – | – | 0,89 |

Kích thước lỗi cũng ảnh hưởng rõ. Mô hình tìm được 87% số lỗi trên 40 pixel, nhưng chỉ 54% số lỗi dưới 12 pixel.

<div align="center"><img src="docs/images/recall_by_size.png" alt="Tỉ lệ lỗi tìm được, chia theo năm khoảng kích thước" width="82%"></div>

### 6.2. Đường precision và recall

<div align="center"><img src="docs/images/pr_curves.png" alt="Đường precision-recall của từng loại lỗi trên ảnh cận cảnh" width="100%"></div>

### 6.3. Chọn ngưỡng tin cậy

<div align="center"><img src="docs/images/threshold_curves.png" alt="Precision, recall và F1 thay đổi theo ngưỡng" width="100%"></div>

Ngưỡng thấp tìm được nhiều lỗi hơn nhưng báo nhầm cũng tăng. Ngưỡng mặc định là điểm có F1 cao nhất trên validation. Web cho phép kéo ngưỡng và xem ngay sự đánh đổi này.

### 6.4. Ma trận nhầm lẫn

<div align="center"><img src="docs/images/confusion_matrix.png" alt="Ma trận nhầm lẫn trên ảnh cận cảnh" width="88%"></div>

Mô hình ít khi gọi nhầm tên lỗi. Hàng cuối (`background`) là số lỗi bị bỏ sót, cột cuối là số khung báo nhầm.

### 6.5. Dự đoán trên ảnh cận cảnh

<div align="center"><img src="docs/images/predictions_closeup.jpg" alt="Nhãn thật ở hàng trên, dự đoán ở hàng dưới" width="100%">
<br><em>Ảnh lấy ngẫu nhiên từ tập kiểm tra. Hàng trên là nhãn thật, hàng dưới là kết quả của mô hình.</em></div>

### 6.6. Dự đoán trên bo chưa từng thấy

<div align="center"><img src="docs/images/predictions_board.jpg" alt="Nhãn thật và dự đoán trên hai mẫu bo của tập kiểm tra" width="100%"></div>

Hai mẫu bo 08 và 12 không xuất hiện khi huấn luyện. Loại thấp nhất trên ảnh cả bo là thiếu lỗ với AP@0.5 bằng 0,89, cao nhất là đứt mạch với 0,99. Ở ảnh bo 08 phía trên, mô hình tìm đủ 5 lỗi thật nhưng báo nhầm thêm 5 chỗ thiếu lỗ ở các chân vuông.

### 6.7. Những ca còn sai

<div align="center"><img src="docs/images/failures.jpg" alt="Các ca bỏ sót hoặc báo nhầm lấy từ tập kiểm tra" width="100%"></div>

### 6.8. So với kết quả đã công bố

Cả bảng đo trên cùng 2.051 ảnh valid chính thức của DsPCBSD+:

| Mô hình | mAP@0.5 | mAP@0.5:0.95 | Nguồn số liệu |
|:---|:---:|:---:|:---|
| YOLOv6-L6, đầu vào 1280×1280 | 0,851 | 0,514 | Tác giả bộ dữ liệu [16] |
| Co-DETR, đầu vào 1333×800 | 0,848 | 0,492 | Tác giả bộ dữ liệu [16] |
| RT-DETR | 0,848 | 0,492 | Wang và cộng sự [22] |
| YOLOv8s | 0,841 | 0,507 | Wang và cộng sự [22] |
| **YOLOv8n của nhóm, đầu vào 416×416** | **0,821** | **0,456** | Tự đo |
| YOLOv8s của nhóm, đầu vào 640×640 | 0,823 | 0,456 | Tự đo |

Mô hình của nhóm thấp hơn các mô hình trên từ 2 đến 3 điểm. YOLOv8s do nhóm huấn luyện cũng dừng ở mức gần đó, nên khoảng cách còn lại có lẽ đến từ cách huấn luyện và cách tính điểm của mỗi nhóm hơn là từ kích thước mô hình. Bảng này chỉ cho biết còn cách bao xa. Đổi lại, mô hình đang dùng chạy được trong trình duyệt điện thoại.

### 6.9. So với báo cáo lần 1

| ID | Tên trong báo cáo lần 1 | Lỗi thật sự | AP@0.5 lần 1 | AP@0.5 hiện tại |
|:---:|:---|:---|:---:|:---:|
| 0 | `missing_hole` | `short` (chập mạch) | 0,77 | 0,90 |
| 1 | `mouse_bite` | `spur` (gai đồng) | 0,58 | 0,78 |
| 2 | `open_circuit` | `spurious_copper` (đồng dư) | 0,72 | 0,80 |
| 3 | `short_circuit` | `open_circuit` (đứt mạch) | 0,75 | 0,85 |
| 4 | `spur` | `mouse_bite` (mẻ cạnh mạch) | 0,64 | 0,77 |
| 5 | `spurious_copper` | `hole_breakout` (lệch lỗ khoan) | 0,93 | 0,98 |

Hai cột AP đo trên hai tập ảnh khác nhau nên chỉ để tham khảo.

## 7. Ứng dụng web

**Dùng thử: [khanhnlenguyen.github.io/pcb-defect-detection](https://khanhnlenguyen.github.io/pcb-defect-detection/)**

Mô hình được tải về một lần rồi chạy bằng WebAssembly ngay trong trình duyệt [26]. Ảnh không gửi lên máy chủ nào, và trang vẫn dùng được khi mất mạng.

Đường đi của một ảnh:

1. Người dùng tải ảnh lên, kéo thả, dán hoặc chụp bằng camera.
2. Web Worker cắt ô (`detector.js`), chạy ONNX Runtime WebAssembly (`runtime.js`) rồi gộp khung. Phần này chạy riêng nên trang không bị đứng.
3. `inspect.js` đưa ra phán định đạt, xem lại hoặc loại theo tiêu chí người dùng đặt.
4. Kết quả xem được dưới dạng 3D, bản đồ nhiệt, CSV, JSON hoặc phiếu in.

Máy chủ chỉ gửi trang web, ONNX Runtime và hai mô hình (12,8 MB). Service worker giữ một bản trên máy để mở lại khi mất mạng.

<div align="center"><img src="docs/images/web_inspect.png" alt="Màn hình kiểm tra: ảnh bo mạch với các khung lỗi, phán định và danh sách lỗi bên phải" width="100%"></div>

**Kiểm tra một ảnh.** Tải lên, kéo thả, dán hoặc chụp bằng camera. Khung quét chạy qua từng ô của bo và lỗi hiện ra ngay khi được tìm thấy. Quét xong, trang đưa ra phán định đạt, xem lại hoặc loại, liệt kê từng lỗi kèm hình phóng to. Có thể bật bản đồ nhiệt, tên lỗi, nhãn thật, kính lúp, kéo ngưỡng để danh sách thay đổi tức thì.

**Đặt bo chuẩn.** Mô hình có thể báo nhầm ở cùng một chỗ trên mọi bo cùng mẫu. Người dùng đánh dấu chỗ đó một lần, các ảnh cả bo sau sẽ bỏ qua, và phiếu in ghi rõ đã bỏ qua bao nhiêu cảnh báo.

### 7.1. Xem 3D, thử mắt và trình chiếu

<table><tr>
<td width="50%"><img src="docs/images/web_3d.png" alt="Bo mạch dựng 3D, mỗi lỗi là một cột cắm trên bo"></td>
<td width="50%"><img src="docs/images/web_game.png" alt="Trò chơi Thử mắt: người chơi và mô hình cùng tìm lỗi trên một bo mạch"></td>
</tr><tr>
<td><b>Xem 3D.</b> Bo mạch dựng đứng, xoay và phóng to được. Mỗi lỗi là một cột cắm đúng vị trí, cột càng cao thì mô hình càng chắc chắn.</td>
<td><b>Thử mắt.</b> Người chơi và mô hình cùng tìm lỗi trên sáu ảnh của tập kiểm tra, có giới hạn giờ. Hai bên được chấm theo cùng một luật, và ảnh được chọn mà không nhìn vào kết quả của mô hình.</td>
</tr></table>

<div align="center"><img src="docs/images/web_show.png" alt="Chế độ trình chiếu phóng tới một vết đứt mạch, tên lỗi và độ tin cậy hiện cỡ lớn" width="78%">
<br><em>Trình chiếu: trang tự chạy qua các ảnh mẫu, phóng tới từng lỗi và đọc tên lỗi, dùng khi thuyết trình</em></div>

Đưa chuột lên phần đầu trang để soi đèn và thấy lớp đồng bên dưới lớp phủ xanh. Trang có giao diện sáng và tối, âm báo tùy chọn và phím tắt (nhấn <kbd>?</kbd> để xem). Nếu máy đặt chế độ giảm chuyển động, các hiệu ứng sẽ tắt.

### 7.2. Kiểm tra hàng loạt, tiêu chí và phiếu in

<table><tr>
<td width="50%"><img src="docs/images/web_batch.png" alt="Bảng kết quả kiểm tra hàng loạt và biểu đồ loại lỗi gặp nhiều"></td>
<td width="50%"><img src="docs/images/web_library.png" alt="Thư viện lỗi với ví dụ, nguyên nhân, hậu quả và cách xử lý"></td>
</tr><tr>
<td><b>Kiểm tra hàng loạt.</b> Chạy lần lượt nhiều ảnh, tổng hợp tỉ lệ đạt, loại lỗi gặp nhiều nhất, xuất CSV và in báo cáo.</td>
<td><b>Thư viện lỗi và tiêu chí.</b> Ví dụ, nguyên nhân, cách xử lý của từng loại. Người dùng tự đặt loại nào phải loại, loại nào chỉ cần xem lại.</td>
</tr><tr>
<td><img src="docs/images/web_model.png" alt="Trang mô hình với AP từng lớp, đường đánh đổi ngưỡng và ma trận nhầm lẫn"></td>
<td><img src="docs/images/web_sheet.png" alt="Phiếu kiểm tra khổ A4 với ảnh, danh sách lỗi và chỗ ký"></td>
</tr><tr>
<td><b>Mô hình.</b> Kéo ngưỡng để xem precision và recall thay đổi, đọc ma trận nhầm lẫn tương tác, xem mAP tăng qua từng giai đoạn.</td>
<td><b>Phiếu kiểm tra.</b> In ra giấy hoặc lưu PDF, có chỗ cho người kiểm tra và người duyệt ký.</td>
</tr></table>

<div align="center"><img src="docs/images/web_phone.png" alt="Bốn màn hình của trang trên điện thoại ở chế độ tối" width="92%">
<br><em>Trên điện thoại, chế độ tối</em></div>

### 7.3. Chạy trang trên máy

```bash
python -m http.server 8000 --directory web
# mở http://localhost:8000
```

GitHub Actions đăng thư mục `web/` lên GitHub Pages sau mỗi lần push có thay đổi, xem [`pages.yml`](.github/workflows/pages.yml). WebAssembly đa luồng cần hai header mà GitHub Pages không cho đặt, nên service worker tự thêm chúng từ lần mở thứ hai. Trang cũng chạy được trên Netlify với cấu hình ở [`netlify.toml`](netlify.toml), bản đặt tại [pcb-defect-detection.netlify.app](https://pcb-defect-detection.netlify.app) có thể cập nhật chậm hơn.

## 8. Cài đặt và chạy lại

### 8.1. Chỉ nhận dạng, không cần PyTorch

```bash
pip install -e .
pcbdefect detect web/samples/12_open_circuit_05.jpg --out ket_qua
```

```python
from PIL import Image
from pcbdefect.infer import Detector

for d in Detector()(Image.open("anh_pcb.jpg")):
    print(d["class"], d["score"], d["box"])
```

### 8.2. Huấn luyện từ đầu

Tải dữ liệu ở [mục 3.1](#31-nguồn-dữ-liệu), đặt `DSPCBSD/` và `HRIPCB/` ở thư mục gốc, mỗi bộ có `train/images`, `train/labels`, `valid/images`, `valid/labels`.

```bash
pip install -e ".[train]"
pcbdefect prepare --raw . --out data/pcb10          # làm sạch, chia tập, cắt ô
pcbdefect train --epochs 30 --imgsz 320             # huấn luyện
pcbdefect export runs/pcb10/weights/best.pt --imgsz 320   # nhận được nhiều file .pt cùng lúc
pcbdefect evaluate                                  # chọn ngưỡng, đo trên tập kiểm tra
pcbdefect webassets                                 # cập nhật ảnh mẫu và số liệu cho web
```

Chấm lại và vẽ mọi biểu đồ trong README (cần thêm thư mục `PCB/`, mất khoảng 15 phút trên 2 nhân CPU):

```bash
pip install -e ".[train,notebook]"
jupyter nbconvert --to notebook --execute --inplace notebooks/bao_cao_ket_qua.ipynb
```

Có GPU thì dùng một trong hai cách:

- **Kaggle**: [mở `train_gpu.ipynb` trên Kaggle](https://kaggle.com/kernels/welcome?src=https://github.com/Khanhnlenguyen/pcb-defect-detection/blob/main/notebooks/train_gpu.ipynb), thêm bộ dữ liệu, chọn GPU T4 x2 và bật Internet.
- **Windows có card NVIDIA**: bấm đúp [`scripts/train_gpu.bat`](scripts/train_gpu.bat). File tự tạo môi trường, cài PyTorch cho GPU, làm sạch dữ liệu rồi huấn luyện.

### 8.3. Kiểm thử

```bash
pip install -e ".[dev]"
ruff check .
pytest -q
node --test tests/detector.test.mjs
```

GitHub Actions chạy các lệnh trên sau mỗi lần push, và chạy cả `train_gpu.bat` trên một máy Windows với bộ dữ liệu giả. Bản Python và bản JavaScript dùng chung một thuật toán và đã được đối chiếu trên 45 ảnh mẫu: 123 trên 124 khung trùng nhau về lớp và vị trí (IoU từ 0,8), điểm tin cậy chênh trung bình 0,003.

## 9. Cấu trúc thư mục

```text
├── bao-cao/                     # slide báo cáo cập nhật
├── docs/
│   ├── images/                  # hình trong README
│   ├── cpu/, gpu/               # log huấn luyện từng epoch
│   ├── metrics.json             # số liệu trên tập kiểm tra
│   ├── selection.json           # điểm validation dùng để chọn mô hình
│   └── history.json             # kết quả của từng giai đoạn
├── notebooks/
│   ├── bao_cao_ket_qua.ipynb    # chấm lại mô hình và vẽ mọi biểu đồ, đã chạy sẵn
│   └── train_gpu.ipynb          # huấn luyện trên Kaggle, kèm kết quả đã chạy
├── scripts/train_gpu.bat        # huấn luyện trên Windows có GPU
├── src/pcbdefect/
│   ├── classes.py               # bảng 10 lớp, ánh xạ ID của từng bộ
│   ├── prepare.py               # làm sạch, chia tập, cắt ô
│   ├── boxes.py                 # đổi tọa độ, NMS, gộp bốn hướng nhìn
│   ├── infer.py                 # suy luận bằng ONNX Runtime
│   ├── train.py                 # huấn luyện
│   ├── metrics.py, evaluate.py  # chỉ số và đánh giá
│   ├── export.py                # xuất ONNX, trọng số 16 bit
│   ├── webassets.py             # dữ liệu cho web
│   └── __main__.py              # lệnh pcbdefect
├── tests/                       # kiểm thử Python và JavaScript
├── web/                         # ứng dụng web, không cần bước build
│   ├── js/, css/                # từng phần của trang nằm trong một module riêng
│   ├── model/                   # hai mô hình ONNX, ngưỡng tin cậy và cách phân việc
│   ├── samples/, game/          # ảnh mẫu và ảnh cho phần Thử mắt
│   └── sw.js                    # để trang chạy khi mất mạng
├── weights/                     # trọng số PyTorch của hai mô hình đang dùng và YOLOv8s
├── Nhom08_KiemTraThuongKy01.*   # báo cáo lần 1, giữ nguyên
└── MODEL_CARD.md, CHANGELOG.md, CITATION.cff
```

## 10. Hạn chế và hướng phát triển

**Hạn chế**

- Còn bỏ sót nhiều ở ảnh cận cảnh: mô hình chỉ tìm được 61% số lỗi dị vật trên mạch, 71% gai đồng và 71% xước đường mạch.
- Hay báo nhầm **thiếu lỗ** trên ảnh cả bo: recall 0,98 nhưng precision chỉ 0,25. Bo mẫu 08 luôn bị báo ở đúng 5 chân vuông. Bỏ riêng lớp này ra thì precision trung bình của 5 lớp còn lại là 0,97. Trên web có thể đặt bo chuẩn để bỏ qua các vị trí này.
- Lỗi trong HRIPCB được ghép nhân tạo [17], nên kết quả trên bo mạch thật chụp ở điều kiện khác có thể thấp hơn.
- Tập kiểm tra ảnh cả bo chỉ có hai mẫu bo.
- Mô hình không nhận ra lỗi hàn, thiếu linh kiện hay sai linh kiện.
- Đây là sản phẩm học tập, chưa phù hợp để nghiệm thu bo mạch.

**Hướng phát triển**

- So sánh với Faster R-CNN [23], DETR [24] và RT-DETR [25] trên cùng tập kiểm tra.
- Bổ sung DeepPCB [18] và ảnh bo mạch thật do nhóm tự chụp.
- So trực tiếp với ảnh bo chuẩn, chẳng hạn bằng mạng tự mã hóa [20], để bắt những lỗi nằm ngoài 10 loại và bớt báo nhầm thiếu lỗ.

## 11. Nhóm thực hiện

**Nhóm 08**, lớp DHKHMT19A, Trường Đại học Công nghiệp TP.HCM

- Nguyễn Lê Nguyên Khánh
- Huỳnh Quốc Anh
- Trần Quang Hưng

Giảng viên hướng dẫn: **TS. Đặng Thị Phúc**

Muốn trích dẫn dự án, bấm **Cite this repository** ở trang GitHub hoặc dùng [`CITATION.cff`](CITATION.cff).

> [!NOTE]
> [Notebook](Nhom08_KiemTraThuongKy01.ipynb) và [slide](Nhom08_KiemTraThuongKy01.pptx) của lần 1 được giữ nguyên để đối chiếu. Biểu đồ ở mục 6.1, 6.3, 6.7 của notebook đó và slide 17, 18 là kết quả tham khảo từ nhóm khác. Mọi hình khác trong README này do notebook `bao_cao_ket_qua.ipynb` vẽ ra, chụp từ notebook hoặc chụp từ trang web, riêng ảnh ở đầu mục 5 do Ultralytics lưu lúc huấn luyện. Số liệu do mã nguồn trong repo tính, trừ bảng ở mục 6.8 có ghi nguồn.

Thư viện Ultralytics dùng giấy phép AGPL-3.0. Ai muốn dùng lại mô hình này cho sản phẩm thương mại cần xem điều khoản của Ultralytics và của từng bộ dữ liệu.

## 12. Tài liệu tham khảo

**Mô hình và huấn luyện**

| | Tài liệu | Dùng ở đâu |
|:---:|:---|:---|
| [1] | J. Redmon, S. Divvala, R. Girshick, A. Farhadi. *You Only Look Once: Unified, Real-Time Object Detection*. CVPR 2016. [arXiv:1506.02640](https://arxiv.org/abs/1506.02640) | Ý tưởng phát hiện một giai đoạn, mục 4.1 |
| [2] | G. Jocher, A. Chaurasia, J. Qiu. *Ultralytics YOLOv8*. 2023. [Mã nguồn](https://github.com/ultralytics/ultralytics), [tài liệu](https://docs.ultralytics.com) | Mô hình và thư viện huấn luyện |
| [3] | T.-Y. Lin và cộng sự. *Microsoft COCO: Common Objects in Context*. ECCV 2014. [arXiv:1405.0312](https://arxiv.org/abs/1405.0312) | Trọng số khởi tạo, cách tính mAP@0.5:0.95 |
| [4] | T.-Y. Lin và cộng sự. *Feature Pyramid Networks for Object Detection*. CVPR 2017. [arXiv:1612.03144](https://arxiv.org/abs/1612.03144) | Phần cổ của mô hình |
| [5] | K. He, X. Zhang, S. Ren, J. Sun. *Deep Residual Learning for Image Recognition*. CVPR 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385) | Kết nối tắt trong mạng xương sống |
| [6] | C. Feng và cộng sự. *TOOD: Task-aligned One-stage Object Detection*. ICCV 2021. [arXiv:2108.07755](https://arxiv.org/abs/2108.07755) | Cách gán mẫu dương khi huấn luyện |
| [7] | X. Li và cộng sự. *Generalized Focal Loss*. NeurIPS 2020. [arXiv:2006.04388](https://arxiv.org/abs/2006.04388) | Distribution Focal Loss |
| [8] | Z. Zheng và cộng sự. *Distance-IoU Loss: Faster and Better Learning for Bounding Box Regression*. AAAI 2020. [arXiv:1911.08287](https://arxiv.org/abs/1911.08287) | CIoU loss |
| [9] | I. Loshchilov, F. Hutter. *Decoupled Weight Decay Regularization*. ICLR 2019. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101) | Bộ tối ưu AdamW |
| [10] | I. Loshchilov, F. Hutter. *SGDR: Stochastic Gradient Descent with Warm Restarts*. ICLR 2017. [arXiv:1608.03983](https://arxiv.org/abs/1608.03983) | Tốc độ học giảm theo cosine |
| [11] | A. Bochkovskiy, C.-Y. Wang, H.-Y. M. Liao. *YOLOv4: Optimal Speed and Accuracy of Object Detection*. 2020. [arXiv:2004.10934](https://arxiv.org/abs/2004.10934) | Tăng cường mosaic |
| [12] | J. Yosinski, J. Clune, Y. Bengio, H. Lipson. *How transferable are features in deep neural networks?* NeurIPS 2014. [arXiv:1411.1792](https://arxiv.org/abs/1411.1792) | Lý do học chuyển tiếp |
| [13] | A. Buslaev và cộng sự. *Albumentations: Fast and Flexible Image Augmentations*. Information, 2020. [arXiv:1809.06839](https://arxiv.org/abs/1809.06839) | Tăng cường trong notebook lần 1 |

**Suy luận trên vật thể nhỏ**

| | Tài liệu | Dùng ở đâu |
|:---:|:---|:---|
| [14] | F. C. Akyon, S. O. Altinuc, A. Temizel. *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection*. ICIP 2022. [arXiv:2202.06934](https://arxiv.org/abs/2202.06934) | Cắt ô chồng nhau, mục 4.2 |
| [15] | R. Solovyev, W. Wang, T. Gabruseva. *Weighted boxes fusion: Ensembling boxes from different object detection models*. Image and Vision Computing, 2021. [arXiv:1910.13302](https://arxiv.org/abs/1910.13302) | Gộp bốn hướng nhìn, mục 4.3 |

**Dữ liệu và bài toán PCB**

| | Tài liệu | Dùng ở đâu |
|:---:|:---|:---|
| [16] | S. Lv và cộng sự. *A dataset for deep learning based detection of printed circuit board surface defect*. Scientific Data 11, 2024. [doi:10.1038/s41597-024-03656-8](https://doi.org/10.1038/s41597-024-03656-8) | Bộ DsPCBSD+, số liệu ở mục 6.8 |
| [17] | W. Huang, P. Wei. *A PCB Dataset for Defects Detection and Classification*. 2019. [arXiv:1901.08204](https://arxiv.org/abs/1901.08204) | Bộ HRIPCB |
| [18] | S. Tang, F. He, X. Huang, J. Yang. *Online PCB Defect Detector On A New PCB Defect Dataset*. 2019. [arXiv:1902.06197](https://arxiv.org/abs/1902.06197) | Bộ DeepPCB, khảo sát ở lần 1 |
| [19] | R. Ding, L. Dai, G. Li, H. Liu. *TDD-net: a tiny defect detection network for printed circuit boards*. CAAI Transactions on Intelligence Technology 4(2), 2019. [doi:10.1049/trit.2019.0019](https://doi.org/10.1049/trit.2019.0019) | Tham khảo về phát hiện lỗi rất nhỏ trên PCB |
| [20] | J. Kim, J. Ko, H. Choi, H. Kim. *Printed Circuit Board Defect Detection Using Deep Learning via A Skip-Connected Convolutional Autoencoder*. Sensors 21(15), 2021. [doi:10.3390/s21154968](https://doi.org/10.3390/s21154968) | Hướng so với bo chuẩn, mục 10 |
| [21] | S. Kapoor, A. Narayanan. *Leakage and the reproducibility crisis in machine-learning-based science*. Patterns 4(9), 2023. [doi:10.1016/j.patter.2023.100804](https://doi.org/10.1016/j.patter.2023.100804) | Cơ sở cho cách chia lại tập, mục 3.4 |
| [22] | P. Wang và cộng sự. *Structure-Guided Mixed Masked Pretraining and Spatial Continuity Regularization for Printed Circuit Board Defect Detection*. 2026. [arXiv:2606.03508](https://arxiv.org/abs/2606.03508) | Số liệu so sánh ở mục 6.8 |

**Các hướng tiếp cận khác**

| | Tài liệu | Dùng ở đâu |
|:---:|:---|:---|
| [23] | S. Ren, K. He, R. Girshick, J. Sun. *Faster R-CNN: Towards Real-Time Object Detection with Region Proposal Networks*. NeurIPS 2015. [arXiv:1506.01497](https://arxiv.org/abs/1506.01497) | Hướng hai giai đoạn, khảo sát ở lần 1 |
| [24] | N. Carion và cộng sự. *End-to-End Object Detection with Transformers*. ECCV 2020. [arXiv:2005.12872](https://arxiv.org/abs/2005.12872) | Hướng Transformer, khảo sát ở lần 1 |
| [25] | Y. Zhao và cộng sự. *DETRs Beat YOLOs on Real-time Object Detection*. CVPR 2024. [arXiv:2304.08069](https://arxiv.org/abs/2304.08069) | Hướng phát triển, mục 10 |
| [26] | Microsoft. *ONNX Runtime*. [onnxruntime.ai](https://onnxruntime.ai) | Chạy mô hình trong Python và trên web |
| [27] | M. Wortsman và cộng sự. *Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time*. ICML 2022. [arXiv:2203.05482](https://arxiv.org/abs/2203.05482) | Phương án trung bình trọng số, mục 5.3 |
| [28] | B. Efron, R. J. Tibshirani. *An Introduction to the Bootstrap*. Chapman & Hall/CRC, 1993. [doi:10.1201/9780429246593](https://doi.org/10.1201/9780429246593) | Khoảng tin cậy khi so mô hình, mục 5.3 |
