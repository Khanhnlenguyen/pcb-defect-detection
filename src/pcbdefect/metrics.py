"""AP, precision, recall và ma trận nhầm lẫn cho object detection."""

from __future__ import annotations

import warnings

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


CONF_GRID = np.round(np.arange(0.05, 0.96, 0.025), 3)


def evaluate(samples: list[tuple[np.ndarray, np.ndarray]], n_classes: int, conf: float = 0.25) -> dict:
    """samples: danh sách (pred, truth); pred = x1,y1,x2,y2,score,class; truth = x1,y1,x2,y2,class.

    Trả về chỉ số từng lớp, đường precision/recall theo ngưỡng (trung bình lớp) và đường PR từng lớp.
    """
    thresholds = np.arange(0.5, 0.96, 0.05)
    rows, curves, pr = [], [], {}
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
        s, h50 = np.concatenate(scores), np.concatenate(hits[0])
        ap = [average_precision(np.concatenate(h), s, n) for h in hits]

        def at(level: float) -> tuple[float, float]:
            used = s >= level
            tp = int((h50 & used).sum())
            return (tp / used.sum() if used.any() else float("nan"), tp / n if n else float("nan"))

        p, r = at(conf)
        rows.append({"n": n, "ap50": ap[0], "ap50_95": float(np.mean(ap)), "precision": p, "recall": r})
        if n:
            curves.append([at(v) for v in CONF_GRID])
            pr[c] = pr_curve(h50, s, n)
    curve = np.array(curves, float).reshape(-1, len(CONF_GRID), 2)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # ngưỡng cao có thể không còn dự đoán nào
        precision, recall = np.nanmean(curve, 0).T
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return {"classes": rows, "curve": {"conf": CONF_GRID, "precision": precision, "recall": recall, "f1": f1}, "pr": pr}


def pr_curve(hit: np.ndarray, score: np.ndarray, n_truth: int, points: int = 51) -> np.ndarray:
    """Precision (đã nội suy) tại các mức recall cách đều từ 0 đến 1."""
    if not len(hit):
        return np.zeros(points)
    tp = np.cumsum(hit[np.argsort(-score, kind="stable")])
    recall, precision = tp / n_truth, tp / np.arange(1, len(tp) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, np.linspace(0, 1, points), side="left")
    return np.array([precision[i] if i < len(precision) else 0.0 for i in idx])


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


SIZES = (0, 12, 16, 24, 40, float("inf"))  # cạnh trung bình của khung, tính theo pixel


def recall_by_size(samples, conf: float, bounds: tuple = SIZES) -> list[dict]:
    """Tỉ lệ lỗi được tìm thấy đúng loại, chia theo kích thước của lỗi."""
    n, found = np.zeros(len(bounds) - 1, int), np.zeros(len(bounds) - 1, int)
    for pred, truth in samples:
        for c in np.unique(truth[:, 4]):
            t = truth[truth[:, 4] == c]
            p = pred[(pred[:, 5] == c) & (pred[:, 4] >= conf)]
            iou, used = iou_matrix(p, t), np.zeros(len(t), bool)
            for i in np.argsort(-p[:, 4], kind="stable"):
                row = np.where(used, -1, iou[i])
                if row.max() >= 0.5:
                    used[int(row.argmax())] = True
            side = np.sqrt((t[:, 2] - t[:, 0]) * (t[:, 3] - t[:, 1]))
            k = np.searchsorted(bounds, side, side="right") - 1
            np.add.at(n, k, 1)
            np.add.at(found, k[used], 1)
    return [
        {"from": a, "to": None if b == float("inf") else b, "n": int(x), "found": int(y)}
        for a, b, x, y in zip(bounds, bounds[1:], n, found)
    ]


def bootstrap_gain(new: list, old: list, n_classes: int, rounds: int = 2000, seed: int = 0) -> tuple[float, float]:
    """Khoảng 95% của phần mAP@0.5 mà `new` hơn `old`, khi bốc lại ngẫu nhiên các ảnh (bootstrap theo cặp).

    `new` và `old` là dự đoán của hai phương án trên cùng danh sách ảnh. Nếu cả khoảng nằm trên 0
    thì phần hơn không phải do may rủi của việc chọn ảnh.
    """
    n = len(new)
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), rounds).astype(np.float32)
    total = np.zeros((2, rounds))
    seen = np.zeros(rounds)
    for c in range(n_classes):
        count = np.array([(t[:, 4] == c).sum() for _, t in new], np.float32)
        if not count.any():
            continue
        truth = weights @ count
        valid = truth > 0
        seen += valid
        for k, samples in enumerate((new, old)):
            hit, score, image = [], [], []
            for i, (pred, t) in enumerate(samples):
                p = pred[pred[:, 5] == c]
                p = p[np.argsort(-p[:, 4], kind="stable")]
                hit.append(match(p, t[t[:, 4] == c], 0.5))
                score.append(p[:, 4])
                image.append(np.full(len(p), i))
            order = np.argsort(-np.concatenate(score), kind="stable")
            hits, images = np.concatenate(hit)[order], np.concatenate(image)[order]
            for r in np.flatnonzero(valid):
                w = weights[r, images]
                found, shown = np.cumsum(w * hits), np.cumsum(w)
                precision = np.maximum.accumulate((found / np.maximum(shown, 1e-9))[::-1])[::-1]
                at = np.searchsorted(found / truth[r], np.linspace(0, 1, 101) - 1e-6, side="left")
                total[k, r] += np.append(precision, 0.0)[np.minimum(at, len(precision))].mean()
    gain = (total[0] - total[1]) / np.maximum(seen, 1)
    return float(np.quantile(gain, 0.025)), float(np.quantile(gain, 0.975))
