"""Đánh giá mô hình ONNX.

Mô hình dùng cho từng kiểu ảnh và ngưỡng tin cậy (F1 cao nhất) được chọn trên validation,
sau đó mọi chỉ số được đo một lần trên test. Hai phép đo tách biệt:

- closeup: ảnh cận cảnh của DsPCBSD+ (test = tập valid chính thức, không dùng để train).
- board: ảnh cả bo HRIPCB, trên các bo mạch mô hình chưa từng thấy.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from .boxes import parse_yolo, yolo_to_xyxy
from .classes import CLASSES
from .infer import Detector
from .metrics import bootstrap_gain, confusion, evaluate, recall_by_size

SETS = {
    "closeup": {"val": ("val", "ds_*.jpg"), "test": ("test", "ds_*.jpg"), "floor": 0.001, "iou": 0.6},
    "board": {"val": ("boards/val", "*.jpg"), "test": ("boards/test", "*.jpg"), "floor": 0.01, "iou": 0.45},
}


def collect(detector: Detector, data: Path, mode: str, split: str, thorough: bool = True):
    """Danh sách (pred, truth) theo pixel ảnh gốc."""
    spec, samples = SETS[mode], []
    folder, pattern = data / spec[split][0], spec[split][1]
    for img in sorted((folder / "images").glob(pattern)):
        im = Image.open(img)
        rows = yolo_to_xyxy(parse_yolo((folder / "labels" / f"{img.stem}.txt").read_text()), *im.size)
        truth = np.concatenate([rows[:, 1:], rows[:, :1]], 1)
        dets = detector(im, conf=spec["floor"], iou=spec["iou"], mode=mode, thorough=thorough)
        samples.append((np.array([[*d["box"], d["score"], d["class_id"]] for d in dets], float).reshape(-1, 6), truth))
    return samples


def best_conf(samples) -> float:
    curve = evaluate(samples, len(CLASSES))["curve"]
    return float(curve["conf"][int(np.nan_to_num(curve["f1"]).argmax())])


def summarise(samples, conf: float) -> dict:
    result = evaluate(samples, len(CLASSES), conf)
    rows = result["classes"]
    used = [i for i, r in enumerate(rows) if r["n"]]
    mean = {k: round(float(np.nanmean([rows[i][k] for i in used])), 4) for k in ("ap50", "ap50_95", "precision", "recall")}
    mean["f1"] = round(2 * mean["precision"] * mean["recall"] / max(mean["precision"] + mean["recall"], 1e-9), 4)
    return {
        "images": len(samples),
        "defects": sum(r["n"] for r in rows),
        "conf": conf,
        "mean": mean,
        "classes": {CLASSES[i]: {k: v if k == "n" else round(v, 4) for k, v in rows[i].items()} for i in used},
        "curve": {k: [round(float(x), 4) for x in v] for k, v in result["curve"].items()},
        "pr": {CLASSES[c]: [round(float(x), 3) for x in v] for c, v in result["pr"].items()},
        "confusion": confusion(samples, len(CLASSES), conf).tolist(),
    }


def plans(n: int, thorough: bool) -> dict[str, list]:
    """Các cách phân việc cho n mô hình: mỗi lượt nhìn là (lật ngang, lật dọc, số thứ tự mô hình)."""
    flips = [(0, 0), (1, 0), (0, 1), (1, 1)] if thorough else [(0, 0)]
    out = {f"mô hình {m + 1}": [(x, y, m) for x, y in flips] for m in range(n)}
    if thorough and n == 2:  # mỗi mô hình nhìn hai hướng ngược nhau
        out["phối hợp"] = [(0, 0, 0), (1, 1, 0), (1, 0, 1), (0, 1, 1)]
    return out


def choose(tried: dict[str, tuple[float, list]]) -> tuple[str, dict]:
    """Chọn phương án từ {tên: (mAP@0.5, dự đoán)} trên validation.

    Phương án cuối cùng chỉ gồm mô hình đang dùng (mô hình cuối trong danh sách). Nó chỉ bị thay khi có phương án
    hơn nó rõ ràng, tức là khoảng 95% của phần hơn nằm trọn trên 0. Tập validation ảnh cả bo chỉ có một mẫu bo,
    nên hơn vài phần nghìn chưa nói lên điều gì.
    """
    current = [k for k in tried if k.startswith("mô hình")][-1]
    report = {k: {"ap50": ap} for k, (ap, _) in tried.items()}
    better = []
    for name, (ap, samples) in tried.items():
        if name != current:
            low, high = bootstrap_gain(samples, tried[current][1], len(CLASSES))
            report[name]["gain"] = [round(low, 4), round(high, 4)]
            better += [(ap, name)] if low > 0 else []
    best = max(better)[1] if better else current
    report[best]["chosen"] = True
    return best, report


def clean(x):
    """NaN không hợp lệ trong JSON."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return None if isinstance(x, float) and math.isnan(x) else x


def run(data: Path, model: Path, out: Path) -> dict:
    old = model.with_name("config.json")  # tên kiến trúc và danh sách mô hình do lệnh export ghi
    old = json.loads(old.read_text()) if old.exists() else {}
    detector, result = Detector(model), {}
    config = {"name": "YOLOv8", **old, "input": detector.side, "conf": {}, "conf_fast": {}}
    choices: dict = {}
    for mode in SETS:
        detector.views[mode], choices[mode] = {}, {}
        for thorough in (True, False):
            speed, tried = "thorough" if thorough else "fast", {}
            for name, plan in plans(len(detector.sessions), thorough).items():
                detector.views[mode][speed] = plan
                samples = collect(detector, data, mode, "val", thorough)
                tried[name] = (summarise(samples, 0.25)["mean"]["ap50"], samples)
                print(f"{mode:8} {'quét kỹ' if thorough else 'nhanh  '} validation, {name}: {tried[name][0]:.4f}", flush=True)
            best, choices[mode][speed] = choose(tried)
            detector.views[mode][speed] = plans(len(detector.sessions), thorough)[best]
            conf = best_conf(tried[best][1])
            samples = collect(detector, data, mode, "test", thorough)
            report = summarise(samples, conf)
            if thorough:
                result[mode], config["conf"][mode] = report, conf
                if mode == "closeup":  # mọi ảnh cận cảnh cùng cỡ nên pixel so được với nhau
                    report["sizes"] = recall_by_size(samples, conf)
            else:
                result[mode]["fast"], config["conf_fast"][mode] = {"conf": conf, "mean": report["mean"]}, conf
            print(f"{mode:8} {'quét kỹ' if thorough else 'nhanh  '} ngưỡng {conf:.3f}", report["mean"], flush=True)
    out.write_text(json.dumps(clean(result), separators=(",", ":")))
    if len(detector.sessions) > 1:
        config["views"] = detector.views
        out.with_name("selection.json").write_text(json.dumps(choices, indent=1, ensure_ascii=False), encoding="utf-8")
    model.with_name("config.json").write_text(json.dumps(config, indent=1))
    return result
