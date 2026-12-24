"""Huấn luyện YOLOv8 trên bộ dữ liệu 10 lớp.

    pcbdefect train --data data/pcb10/data.yaml --epochs 25
"""

from __future__ import annotations

import argparse
from pathlib import Path


def enable_cpu_bf16() -> None:
    """Chạy forward bằng bfloat16 trên CPU có AMX/AVX512-BF16 (nhanh gần gấp đôi).

    Loss vẫn tính ở float32 để tọa độ box không mất độ chính xác.
    """
    import torch
    from ultralytics.nn.tasks import DetectionModel

    def to_float(x):
        if torch.is_tensor(x):
            return x.float() if x.is_floating_point() else x
        if isinstance(x, dict):
            return {k: to_float(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(to_float(v) for v in x)
        return x

    original = DetectionModel.loss

    def loss(self, batch, preds=None):
        if preds is None:
            img = batch["img"].to(memory_format=torch.channels_last)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                preds = self.predict(img)
            preds = to_float(preds)
        return original(self, batch, preds)

    DetectionModel.loss = loss


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="pcbdefect train", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default="data/pcb10/data.yaml")
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--imgsz", type=int, default=256)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr0", type=float, default=0.001)
    p.add_argument("--close-mosaic", type=int, default=5)
    p.add_argument("--device", default=None, help="0 cho GPU đầu tiên, cpu cho CPU")
    p.add_argument("--name", default="pcb10")
    p.add_argument("--cpu-bf16", action="store_true", help="tăng tốc trên CPU đời mới")
    p.add_argument("--cache", choices=["ram", "disk"], help="ram nhanh hơn nhưng cần vài GB bộ nhớ")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args(argv)

    from ultralytics import YOLO

    if a.cpu_bf16:
        enable_cpu_bf16()
    model = YOLO(a.model)
    if a.resume:
        model.train(resume=True)
        return
    model.train(
        data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
        project=str(Path("runs").resolve()), name=a.name, exist_ok=True, seed=0, cache=a.cache or False,
        optimizer="AdamW", lr0=a.lr0, cos_lr=True, warmup_epochs=1,
        # Ảnh PCB không có chiều trên/dưới cố định nên lật cả hai trục.
        fliplr=0.5, flipud=0.5, mosaic=0.5, close_mosaic=a.close_mosaic, scale=0.3,
    )

