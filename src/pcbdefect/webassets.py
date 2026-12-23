"""Tạo ảnh mẫu, ảnh minh họa từng lớp và số liệu cho web/.

    python -m pcbdefect.webassets --data data/pcb10
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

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


def main(data: Path, web: Path, metrics: Path) -> None:
    (web / "classes").mkdir(parents=True, exist_ok=True)
    (web / "samples").mkdir(exist_ok=True)
    for name, prefix in EXAMPLES.items():
        # Trong các ảnh khớp tên và chỉ có một lỗi, lấy ảnh có lỗi nằm gần giữa nhất.
        found = []
        for f in sorted((data / "train/images").glob(f"{prefix}*.jpg")):
            r = parse_yolo((data / "train/labels" / f"{f.stem}.txt").read_text())
            if len(r) == 1:
                found.append((abs(r[0, 1] - 0.5) + abs(r[0, 2] - 0.5), f))
        img = min(found)[1]
        im = Image.open(img).convert("RGB")
        rows = yolo_to_xyxy(parse_yolo((data / "train/labels" / f"{img.stem}.txt").read_text()), *im.size)
        _, x1, y1, x2, y2 = next(r for r in rows if CLASSES[int(r[0])] == name)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        h = min(max(35, 0.95 * max(x2 - x1, y2 - y1)), cx, cy, im.width - cx, im.height - cy)
        im.crop((int(cx - h), int(cy - h), int(cx + h), int(cy + h))).resize((208, 208), Image.BICUBIC).save(
            web / "classes" / f"{name}.jpg", quality=88)
    items = []
    for kind, stem, title in SAMPLES:
        root = data / ("hripcb_full" if kind == "board" else "test")
        shutil.copyfile(root / "images" / f"{stem}.jpg", web / "samples" / f"{stem}.jpg")
        rows = yolo_to_xyxy(parse_yolo((root / "labels" / f"{stem}.txt").read_text()), 1, 1)
        items.append({"name": title, "file": f"{stem}.jpg", "truth": [[int(r[0]), *(round(float(v), 4) for v in r[1:])] for r in rows]})
    (web / "samples.json").write_text(json.dumps(items, ensure_ascii=False, indent=1))
    if metrics.exists():
        m = json.loads(metrics.read_text())
        for part in m.values():
            part.pop("confusion", None)
        (web / "metrics.json").write_text(json.dumps(m, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/pcb10"))
    p.add_argument("--web", type=Path, default=Path("web"))
    p.add_argument("--metrics", type=Path, default=Path("docs/metrics.json"))
    a = p.parse_args()
    main(a.data, a.web, a.metrics)
