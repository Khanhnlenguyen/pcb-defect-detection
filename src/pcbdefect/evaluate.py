"""Đánh giá mô hình ONNX.

Ngưỡng tin cậy được chọn trên validation (F1 cao nhất), sau đó mọi chỉ số được đo
một lần trên test. Hai phép đo tách biệt:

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
from .metrics import confusion, evaluate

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


def clean(x):
    """NaN không hợp lệ trong JSON."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return None if isinstance(x, float) and math.isnan(x) else x


def run(data: Path, model: Path, out: Path) -> dict:
    detector, result, config = Detector(model), {}, {"name": "", "input": 0, "conf": {}, "conf_fast": {}}
    config["input"] = detector.side
    old = model.with_name("config.json")  # tên kiến trúc do lệnh export ghi
    config["name"] = json.loads(old.read_text()).get("name", "YOLOv8") if old.exists() else "YOLOv8"
    for mode in SETS:
        for thorough in (True, False):
            conf = best_conf(collect(detector, data, mode, "val", thorough))
            report = summarise(collect(detector, data, mode, "test", thorough), conf)
            if thorough:
                result[mode], config["conf"][mode] = report, conf
            else:
                result[mode]["fast"], config["conf_fast"][mode] = {"conf": conf, "mean": report["mean"]}, conf
            print(f"{mode:8} {'quét kỹ' if thorough else 'nhanh  '} ngưỡng {conf:.3f}", report["mean"], flush=True)
    out.write_text(json.dumps(clean(result), separators=(",", ":")))
    model.with_name("config.json").write_text(json.dumps(config, indent=1))
    return result
