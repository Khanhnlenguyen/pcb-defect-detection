"""Các phép toán bounding box dùng chung (không phụ thuộc PyTorch)."""

from __future__ import annotations

import numpy as np


def parse_yolo(text: str) -> np.ndarray:
    """Đọc nhãn YOLO thành mảng (n, 5): class, cx, cy, w, h (chuẩn hóa)."""
    rows = [[float(v) for v in line.split()[:5]] for line in text.splitlines() if line.strip()]
    return np.array(rows, dtype=float).reshape(-1, 5)


def format_yolo(rows: np.ndarray) -> str:
    return "\n".join(f"{int(r[0])} " + " ".join(f"{v:.6f}" for v in r[1:5]) for r in rows)


def yolo_to_xyxy(rows: np.ndarray, width: int, height: int) -> np.ndarray:
    """Đổi (class, cx, cy, w, h) chuẩn hóa sang (class, x1, y1, x2, y2) pixel."""
    out = np.empty_like(rows)
    out[:, 0] = rows[:, 0]
    out[:, 1] = (rows[:, 1] - rows[:, 3] / 2) * width
    out[:, 2] = (rows[:, 2] - rows[:, 4] / 2) * height
    out[:, 3] = (rows[:, 1] + rows[:, 3] / 2) * width
    out[:, 4] = (rows[:, 2] + rows[:, 4] / 2) * height
    return out


def crop_labels(boxes: np.ndarray, x0: int, y0: int, size: int, min_visible: float = 0.4) -> np.ndarray:
    """Cắt nhãn pixel theo ô (x0, y0, size) và trả về nhãn YOLO của ô đó.

    Box còn thấy dưới `min_visible` diện tích sẽ bị bỏ.
    """
    if len(boxes) == 0:
        return np.zeros((0, 5))
    x1 = np.clip(boxes[:, 1] - x0, 0, size)
    y1 = np.clip(boxes[:, 2] - y0, 0, size)
    x2 = np.clip(boxes[:, 3] - x0, 0, size)
    y2 = np.clip(boxes[:, 4] - y0, 0, size)
    area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 4] - boxes[:, 2])
    seen = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    keep = seen >= min_visible * np.maximum(area, 1e-9)
    out = np.stack([boxes[:, 0], (x1 + x2) / 2 / size, (y1 + y2) / 2 / size, (x2 - x1) / size, (y2 - y1) / size], 1)
    return out[keep]


def tile_starts(length: int, tile: int, overlap: float = 0.25) -> list[int]:
    """Vị trí bắt đầu của các ô trượt, phủ kín `length` và ô cuối chạm biên."""
    if length <= tile:
        return [0]
    stride = max(1, int(tile * (1 - overlap)))
    starts = list(range(0, length - tile, stride))
    return starts + [length - tile]


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None] - inter, 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, classes: np.ndarray, iou: float = 0.5) -> np.ndarray:
    """NMS theo từng lớp. Trả về chỉ số giữ lại, điểm giảm dần."""
    order = np.argsort(-scores, kind="stable")
    keep: list[int] = []
    while len(order):
        i, rest = order[0], order[1:]
        keep.append(int(i))
        if not len(rest):
            break
        same = classes[rest] == classes[i]
        overlap = iou_matrix(boxes[i : i + 1], boxes[rest])[0]
        order = rest[~(same & (overlap > iou))]
    return np.array(keep, dtype=int)


def fuse_views(views: list[tuple[np.ndarray, np.ndarray, np.ndarray]], iou: float = 0.6):
    """Hợp nhất dự đoán của nhiều bản lật cùng một ảnh (Weighted Boxes Fusion).

    Tọa độ là trung bình có trọng số theo điểm; điểm là tổng điểm chia cho số bản,
    nên lỗi chỉ thấy ở một bản sẽ bị hạ điểm.
    """
    n = len(views)
    boxes, scores, classes = (np.concatenate([v[i] for v in views]) for i in range(3))
    source = np.concatenate([np.full(len(v[1]), i) for i, v in enumerate(views)])
    free, out = np.ones(len(scores), bool), []
    for i in np.argsort(-scores, kind="stable"):
        if not free[i]:
            continue
        group = free & (classes == classes[i])
        group[group] = iou_matrix(boxes[i : i + 1], boxes[group])[0] > iou
        group[i] = True
        free &= ~group
        best = [m[scores[m].argmax()] for k in range(n) if len(m := np.flatnonzero(group & (source == k)))]
        w = scores[best]
        out.append((*(boxes[best] * w[:, None]).sum(0) / w.sum(), w.sum() / n, classes[i]))
    a = np.array(out, float).reshape(-1, 6)
    return a[:, :4], a[:, 4], a[:, 5].astype(int)
