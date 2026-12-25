"""Suy luận bằng ONNX Runtime, không cần PyTorch.

Mô hình học trên ô 226x226. Ảnh cận cảnh được đưa thẳng vào mô hình; ảnh cả bo
mạch được đưa về 640x640 rồi quét bằng cửa sổ trượt và gộp kết quả bằng NMS.
Chế độ quét kỹ nhìn mỗi ô 4 lần (gốc, lật ngang, lật dọc, lật cả hai) rồi hợp nhất.
config.json cạnh mô hình có thể khai báo nhiều mô hình và mỗi lượt nhìn dùng mô hình nào.

    pcbdefect detect anh.jpg --out ket_qua.jpg
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .boxes import fuse_views, nms, tile_starts
from .classes import CLASSES

TILE = 226
BOARD = 640
PATCH_MAX = 320
MODEL_DIR = Path(__file__).resolve().parents[2] / "web" / "model"
DEFAULT_MODEL = MODEL_DIR / "pcb10.onnx"


# Mỗi lượt nhìn: (lật ngang, lật dọc, số thứ tự mô hình).
VIEWS = {"fast": [(0, 0, 0)], "thorough": [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]}


def default_conf(mode: str, model: str | Path = DEFAULT_MODEL) -> float:
    """Ngưỡng tin cậy chọn trên tập validation, lưu cạnh mô hình."""
    config = Path(model).with_name("config.json")
    return json.loads(config.read_text())["conf"][mode] if config.exists() else 0.25


def decode(raw: np.ndarray, conf: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Đầu ra YOLOv8 (4 + số lớp, n) -> xyxy theo pixel đầu vào, điểm, lớp."""
    scores = raw[4:]
    cls, best = scores.argmax(0), scores.max(0)
    k = best >= conf
    cx, cy, w, h = raw[:4, k]
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], 1), best[k], cls[k]


class Detector:
    def __init__(self, model: str | Path = DEFAULT_MODEL, threads: int = 0):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.model = Path(model)
        config = self.model.with_name("config.json")
        config = json.loads(config.read_text()) if config.exists() else {}
        files = config.get("models", [])
        if files[:1] != [self.model.name]:  # mô hình lẻ, không thuộc bộ khai báo trong config.json
            config, files = {}, [self.model.name]
        self.views = config.get("views", {})
        self.sessions = [
            ort.InferenceSession(str(self.model.with_name(f)), options, providers=["CPUExecutionProvider"]) for f in files
        ]
        meta = self.sessions[0].get_inputs()[0]
        self.name, self.side = meta.name, int(meta.shape[-1])

    def _tile(self, tile: Image.Image, conf: float, plan: list):
        """Dự đoán một ô, tọa độ theo pixel đầu vào của mô hình."""
        x = np.asarray(tile.resize((self.side, self.side), Image.BILINEAR), np.float32).transpose(2, 0, 1)[None] / 255
        views = []
        for flip_x, flip_y, m in plan:
            v = x[:, :, :: -1 if flip_y else 1, :: -1 if flip_x else 1]
            raw = self.sessions[m].run(None, {self.name: np.ascontiguousarray(v)})[0][0].copy()
            if flip_x:
                raw[0] = self.side - raw[0]
            if flip_y:
                raw[1] = self.side - raw[1]
            views.append(decode(raw, conf))
        return fuse_views(views) if len(views) > 1 else views[0]

    def __call__(
        self,
        image: Image.Image,
        conf: float | None = None,
        iou: float = 0.45,
        mode: str = "auto",
        thorough: bool = True,
    ) -> list[dict]:
        """mode: 'closeup' (ảnh cận cảnh), 'board' (cả bo mạch) hoặc 'auto'."""
        image = image.convert("RGB")
        W, H = image.size
        if mode == "auto":
            mode = "closeup" if max(W, H) <= PATCH_MAX else "board"
        if conf is None:
            conf = default_conf(mode, self.model)
        if mode == "closeup":
            tiles, work, size = [(0, 0)], image.resize((self.side, self.side), Image.BILINEAR), self.side
        else:
            work, size = image.resize((BOARD, BOARD), Image.BILINEAR), TILE
            starts = tile_starts(BOARD, TILE)
            tiles = [(x, y) for y in starts for x in starts]
        speed = "thorough" if thorough else "fast"
        plan = self.views.get(mode, VIEWS)[speed]
        # Điểm được chia đều cho các lượt nhìn nên phải lấy ứng viên ở ngưỡng thấp hơn.
        floor = conf / len(plan)
        found = [np.zeros((0, 4))], [np.zeros(0)], [np.zeros(0, int)]
        for x0, y0 in tiles:
            b, s, c = self._tile(work.crop((x0, y0, x0 + size, y0 + size)), floor, plan)
            for acc, v in zip(found, (b * size / self.side + [x0, y0, x0, y0], s, c)):
                acc.append(v)
        b, s, c = (np.concatenate(v) for v in found)
        b, s, c = b[s >= conf], s[s >= conf], c[s >= conf]
        k = nms(b, s, c, iou)
        scale = [W / work.width, H / work.height] * 2
        b = np.clip(b[k] * scale, 0, [W, H, W, H])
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
