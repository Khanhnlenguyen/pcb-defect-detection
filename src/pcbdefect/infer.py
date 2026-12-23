"""Suy luận bằng ONNX Runtime, không cần PyTorch.

Mô hình học trên ô 226x226. Ảnh cận cảnh được đưa thẳng vào mô hình; ảnh cả bo
mạch được đưa về 640x640 rồi quét bằng cửa sổ trượt và gộp kết quả bằng NMS.

    python -m pcbdefect.infer anh.jpg --out ket_qua.jpg
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .boxes import nms, tile_starts
from .classes import CLASSES
from .prepare import TILE

INPUT = 320
BOARD = 640
PATCH_MAX = 320
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "web" / "model" / "pcb10_yolov8n.onnx"


def decode(raw: np.ndarray, conf: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Đầu ra YOLOv8 (4 + số lớp, n) -> xyxy theo pixel đầu vào, điểm, lớp."""
    scores = raw[4:]
    cls, best = scores.argmax(0), scores.max(0)
    k = best >= conf
    cx, cy, w, h = raw[:4, k]
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1), best[k], cls[k]


class Detector:
    def __init__(self, model: str | Path = DEFAULT_MODEL):
        import onnxruntime as ort

        self.session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        self.name = self.session.get_inputs()[0].name
        side = self.session.get_inputs()[0].shape[-1]
        self.side = side if isinstance(side, int) else INPUT

    def _run(self, tile: Image.Image) -> np.ndarray:
        if tile.size != (self.side, self.side):
            tile = tile.resize((self.side, self.side), Image.BILINEAR)
        x = np.asarray(tile, np.float32).transpose(2, 0, 1)[None] / 255
        return self.session.run(None, {self.name: x})[0][0]

    def __call__(self, image: Image.Image, conf: float = 0.25, iou: float = 0.45, mode: str = "auto") -> list[dict]:
        """mode: 'patch' (ảnh cận cảnh), 'board' (cả bo mạch) hoặc 'auto'."""
        image = image.convert("RGB")
        W, H = image.size
        if mode == "auto":
            mode = "patch" if max(W, H) <= PATCH_MAX else "board"
        if mode == "patch":
            tiles, work, size = [(0, 0)], image.resize((self.side, self.side), Image.BILINEAR), self.side
        else:
            work, size = image.resize((BOARD, BOARD), Image.BILINEAR), TILE
            starts = tile_starts(BOARD, TILE)
            tiles = [(x, y) for y in starts for x in starts]
        sx, sy = W / work.width, H / work.height
        found = [np.zeros((0, 4))], [np.zeros(0)], [np.zeros(0, int)]
        for x0, y0 in tiles:
            b, s, c = decode(self._run(work.crop((x0, y0, x0 + size, y0 + size))), conf)
            b = b * size / self.side + [x0, y0, x0, y0]
            for acc, v in zip(found, (b, s, c)):
                acc.append(v)
        b, s, c = (np.concatenate(v) for v in found)
        k = nms(b, s, c, iou)
        b = np.clip(b[k] * [sx, sy, sx, sy], 0, [W, H, W, H])
        return [
            {"class_id": int(ci), "class": CLASSES[ci], "score": round(float(si), 4), "box": [round(float(v), 1) for v in bi]}
            for bi, si, ci in zip(b, s[k], c[k])
        ]


def draw(image: Image.Image, detections: list[dict]) -> Image.Image:
    out = image.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    lw = max(1, round(max(out.size) / 400))
    for det in detections:
        x1, y1, x2, y2 = det["box"]
        d.rectangle([x1, y1, x2, y2], outline="#ffd400", width=lw)
        d.text((x1, max(0, y1 - 11)), f"{det['class']} {det['score']:.2f}", fill="#ffd400")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image", type=Path)
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--mode", choices=["auto", "patch", "board"], default="auto")
    p.add_argument("--out", type=Path, help="lưu ảnh đã vẽ kết quả")
    a = p.parse_args()
    im = Image.open(a.image)
    dets = Detector(a.model)(im, conf=a.conf, mode=a.mode)
    print(json.dumps(dets, indent=2, ensure_ascii=False))
    if a.out:
        draw(im, dets).save(a.out)
