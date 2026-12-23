"""AP, precision, recall và ma trận nhầm lẫn cho object detection."""

from __future__ import annotations

import numpy as np

from .boxes import iou_matrix


def match(pred: np.ndarray, truth: np.ndarray, thr: float) -> np.ndarray:
    """Ghép tham lam theo điểm. pred đã sắp giảm dần; trả về True nếu là TP."""
    hit = np.zeros(len(pred), bool)
    if not len(pred) or not len(truth):
        return hit
    iou, used = iou_matrix(pred, truth), np.zeros(len(truth), bool)
    for i in range(len(pred)):
        row = np.where(used, -1, iou[i])
        j = int(row.argmax())
        if row[j] >= thr:
            used[j] = hit[i] = True
    return hit


def average_precision(hit: np.ndarray, score: np.ndarray, n_truth: int) -> float:
    """AP nội suy 101 điểm kiểu COCO."""
    if not n_truth:
        return float("nan")
    if not len(hit):
        return 0.0
    order = np.argsort(-score, kind="stable")
    tp = np.cumsum(hit[order])
    recall, precision = tp / n_truth, tp / np.arange(1, len(tp) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, np.linspace(0, 1, 101), side="left")
    return float(np.mean([precision[i] if i < len(precision) else 0.0 for i in idx]))


def evaluate(samples: list[tuple[np.ndarray, np.ndarray]], n_classes: int, conf: float = 0.25) -> dict:
    """samples: danh sách (pred, truth); pred = x1,y1,x2,y2,score,class; truth = x1,y1,x2,y2,class."""
    thresholds = np.arange(0.5, 0.96, 0.05)
    rows = []
    for c in range(n_classes):
        hits, scores, n = [[] for _ in thresholds], [], 0
        for pred, truth in samples:
            p = pred[pred[:, 5] == c]
            p = p[np.argsort(-p[:, 4], kind="stable")]
            t = truth[truth[:, 4] == c]
            n += len(t)
            scores.append(p[:, 4])
            for k, thr in enumerate(thresholds):
                hits[k].append(match(p, t, thr))
        s = np.concatenate(scores)
        ap = [average_precision(np.concatenate(h), s, n) for h in hits]
        at = np.concatenate(hits[0]) & (s >= conf)
        tp, used = int(at.sum()), int((s >= conf).sum())
        rows.append({
            "n": n, "ap50": ap[0], "ap50_95": float(np.mean(ap)),
            "precision": tp / used if used else float("nan"), "recall": tp / n if n else float("nan"),
        })
    return {"classes": rows}


def confusion(samples, n_classes: int, conf: float = 0.25, iou_thr: float = 0.5) -> np.ndarray:
    """Hàng: nhãn thật (dòng cuối = nền). Cột: dự đoán (cột cuối = bỏ sót)."""
    m = np.zeros((n_classes + 1, n_classes + 1), int)
    for pred, truth in samples:
        p = pred[pred[:, 4] >= conf]
        p = p[np.argsort(-p[:, 4], kind="stable")]
        used = np.zeros(len(truth), bool)
        iou = iou_matrix(p, truth) if len(p) and len(truth) else np.zeros((len(p), len(truth)))
        for i in range(len(p)):
            row = np.where(used, -1, iou[i])
            j = int(row.argmax()) if len(row) else -1
            if j >= 0 and row[j] >= iou_thr:
                used[j] = True
                m[int(truth[j, 4]), int(p[i, 5])] += 1
            else:
                m[n_classes, int(p[i, 5])] += 1
        for j in np.flatnonzero(~used):
            m[int(truth[j, 4]), n_classes] += 1
    return m
