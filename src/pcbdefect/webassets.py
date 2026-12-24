"""Tạo ảnh mẫu, ảnh minh họa từng lớp và số liệu cho web/.

    pcbdefect webassets --data data/pcb10
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from .boxes import parse_yolo, yolo_to_xyxy
from .classes import CLASSES

# Ảnh train rõ nét, mỗi ảnh chỉ có một lỗi.
EXAMPLES = {
    "short": "ds_989_data", "spur": "ds_S_10030918", "spurious_copper": "ds_S_12457740",
    "open_circuit": "ds_S_11861667", "mouse_bite": "ds_S_11858342", "hole_breakout": "ds_Y_000923",
    "conductor_scratch": "ds_S_11934593", "conductor_foreign_object": "ds_0378183",
    "base_foreign_object": "ds_0402620", "missing_hole": "hri_11_missing_hole",
}
MORE = 4  # số ví dụ thêm cho mỗi lớp
# Ảnh test, chọn trước khi có mô hình để không lựa theo kết quả.
SAMPLES = [
    ("board", "12_missing_hole_01", "Bo mạch, thiếu lỗ"),
    ("closeup", "ds_S_12074116", "Đồng dư và dị vật"),
    ("closeup", "ds_0375961", "Nhiều điểm đứt mạch"),
    ("closeup", "ds_S_12157459", "Lỗ khoan lệch"),
    ("closeup", "ds_S_11463243", "Mẻ cạnh, đứt mạch, đồng dư"),
    ("closeup", "ds_S_11833697", "Nhiều gai đồng"),
    ("closeup", "ds_S_10106797", "Lỗ khoan có dị vật"),
    ("board", "08_short_07", "Bo mạch, chập mạch"),
    ("board", "12_open_circuit_05", "Bo mạch, đứt mạch"),
]

# Ảnh test cho phần "Thử mắt": chọn theo nhãn thật (1 đến 4 lỗi, nhìn thấy được), không xem kết quả mô hình.
GAME = {
    "closeup": ["ds_0431476", "ds_S_10310548", "ds_S_12156590", "ds_0374393", "ds_E_003686", "ds_S_11463431",
                "ds_Y_004854", "ds_S_12179454", "ds_S_11833595", "ds_S_11080333", "ds_S_11342469", "ds_S_11462986"],
    "board": ["12_mouse_bite_04", "12_spurious_copper_06", "12_short_03", "08_spur_05"],
}


def truth(root: Path, stem: str) -> list:
    rows = yolo_to_xyxy(parse_yolo((root / "labels" / f"{stem}.txt").read_text()), 1, 1)
    return [[int(r[0]), *(round(float(v), 4) for v in r[1:])] for r in rows]


def crop(data: Path, stem: str, row: np.ndarray, size: int) -> Image.Image:
    """Ô vuông quanh một lỗi."""
    im = Image.open(data / "train/images" / f"{stem}.jpg").convert("RGB")
    _, x1, y1, x2, y2 = yolo_to_xyxy(row[None], *im.size)[0]
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    h = min(max(35, 0.95 * max(x2 - x1, y2 - y1)), cx, cy, im.width - cx, im.height - cy)
    return im.crop((int(cx - h), int(cy - h), int(cx + h), int(cy + h))).resize((size, size), Image.BICUBIC)


def main(data: Path, web: Path, metrics: Path) -> None:
    for folder in ("classes", "samples", "game"):
        (web / folder).mkdir(parents=True, exist_ok=True)

    # Ứng viên: ảnh chỉ có một lỗi, lỗi đủ lớn và nằm gần giữa.
    single: dict[str, list] = {c: [] for c in CLASSES}
    for f in sorted((data / "train/labels").glob("*.txt")):
        r = parse_yolo(f.read_text())
        if len(r) == 1:
            single[CLASSES[int(r[0, 0])]].append((float(np.abs(r[0, 1:3] - 0.5).sum()), f.stem, r[0]))
    rng = np.random.default_rng(12)
    for name, prefix in EXAMPLES.items():
        _, stem, row = min((s for s in single[name] if s[1].startswith(prefix)), key=lambda s: s[0])
        crop(data, stem, row, 340).save(web / "classes" / f"{name}.jpg", quality=86)
        near = [s for s in single[name] if s[0] < 0.4 and s[1] != stem and 0.07 < s[2][3:].max() < 0.4]
        for n, i in enumerate(rng.choice(len(near), MORE, replace=False), 1):
            crop(data, near[i][1], near[i][2], 180).save(web / "classes" / f"{name}-{n}.jpg", quality=86)

    items = []
    for kind, stem, title in SAMPLES:
        root = data / ("boards/test" if kind == "board" else "test")
        shutil.copyfile(root / "images" / f"{stem}.jpg", web / "samples" / f"{stem}.jpg")
        items.append({"name": title, "file": f"{stem}.jpg", "truth": truth(root, stem)})
    (web / "samples.json").write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")

    game = []
    for kind, stems in GAME.items():
        root = data / ("boards/test" if kind == "board" else "test")
        for stem in stems:
            shutil.copyfile(root / "images" / f"{stem}.jpg", web / "game" / f"{stem}.jpg")
            game.append({"kind": kind, "file": f"{stem}.jpg", "truth": truth(root, stem)})
    (web / "game.json").write_text(json.dumps(game, separators=(",", ":")))

    history = metrics.with_name("history.json")
    if history.exists():
        shutil.copyfile(history, web / "history.json")
    if metrics.exists():
        m = json.loads(metrics.read_text())
        for part in m.values():
            part.pop("pr", None)
        (web / "metrics.json").write_text(json.dumps(m, separators=(",", ":")))
