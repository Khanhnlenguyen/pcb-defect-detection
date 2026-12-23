"""Đánh giá mô hình ONNX trên tập test.

    python -m pcbdefect.evaluate --data data/pcb10 --out docs/metrics.json

Hai phép đo tách biệt:
- closeup: ảnh cận cảnh của DsPCBSD+ (tập valid chính thức, không dùng để train).
- board: ảnh cả bo HRIPCB, trên các bo mạch mô hình chưa từng thấy.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .boxes import parse_yolo, yolo_to_xyxy
from .classes import CLASSES
from .infer import DEFAULT_MODEL, Detector
from .metrics import confusion, evaluate


def collect(detector: Detector, folder: Path, pattern: str, mode: str):
    samples = []
    for img in sorted((folder / "images").glob(pattern)):
        im = Image.open(img)
        rows = yolo_to_xyxy(parse_yolo((folder / "labels" / f"{img.stem}.txt").read_text()), *im.size)
        truth = np.concatenate([rows[:, 1:], rows[:, :1]], 1)
        dets = detector(im, conf=0.001 if mode == "patch" else 0.01, iou=0.6 if mode == "patch" else 0.45, mode=mode)
        pred = np.array([[*d["box"], d["score"], d["class_id"]] for d in dets], float).reshape(-1, 6)
        samples.append((pred, truth))
    return samples


def summarise(samples, conf: float) -> dict:
    rows = evaluate(samples, len(CLASSES), conf)["classes"]
    used = [i for i, r in enumerate(rows) if r["n"]]
    mean = {k: round(float(np.nanmean([rows[i][k] for i in used])), 4) for k in ("ap50", "ap50_95", "precision", "recall")}
    return {
        "images": len(samples),
        "defects": sum(r["n"] for r in rows),
        "conf": conf,
        "mean": mean,
        "classes": {CLASSES[i]: {k: v if k == "n" else round(v, 4) for k, v in rows[i].items()} for i in used},
        "confusion": confusion(samples, len(CLASSES), conf).tolist(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/pcb10"))
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--conf", type=float, default=0.25, help="ngưỡng cho precision, recall và ma trận nhầm lẫn")
    p.add_argument("--out", type=Path, default=Path("docs/metrics.json"))
    a = p.parse_args()
    det = Detector(a.model)
    result = {
        "closeup": summarise(collect(det, a.data / "test", "ds_*.jpg", "patch"), a.conf),
        "board": summarise(collect(det, a.data / "hripcb_full", "*.jpg", "board"), a.conf),
    }
    a.out.write_text(json.dumps(result, indent=1).replace("NaN", "null"))
    for k, v in result.items():
        print(k, v["images"], "ảnh", v["mean"])
