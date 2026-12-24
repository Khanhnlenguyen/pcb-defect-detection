"""Tạo bộ dữ liệu giả rất nhỏ, cùng cấu trúc với DSPCBSD/ và HRIPCB/, để thử cả quy trình.

    python tests/tiny_raw.py thu_muc
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def board(seed: int, size: int) -> Image.Image:
    """Nền xanh với vài đường mạch, giống nhau với cùng một seed."""
    rng = np.random.default_rng(seed)
    image = Image.new("RGB", (size, size), (20, 90, 40))
    draw = ImageDraw.Draw(image)
    for x in rng.integers(10, size - 10, size // 40):
        draw.line([(int(x), 0), (int(x), size)], fill=(190, 140, 70), width=6)
    return image


def save(folder: Path, stem: str, image: Image.Image, n_classes: int, rng: np.random.Generator) -> None:
    """Vẽ ba vết lỗi ở chỗ ngẫu nhiên và ghi nhãn YOLO tương ứng."""
    draw, size, rows = ImageDraw.Draw(image), image.width, []
    for _ in range(3):
        c, side = int(rng.integers(n_classes)), 16
        x, y = (int(v) for v in rng.integers(side, size - side, 2))
        draw.rectangle([x - side // 2, y - side // 2, x + side // 2, y + side // 2], fill=(20 * c + 40, 30, 220 - 20 * c))
        rows.append(f"{c} {x / size:.5f} {y / size:.5f} {side / size:.5f} {side / size:.5f}")
    for kind in ("images", "labels"):
        (folder / kind).mkdir(parents=True, exist_ok=True)
    image.save(folder / "images" / f"{stem}.jpg", quality=95)
    (folder / "labels" / f"{stem}.txt").write_text("\n".join(rows) + "\n")


def make(raw: Path, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    for split, n in (("train", 40), ("valid", 8)):
        for i in range(n):
            save(raw / "DSPCBSD" / split, f"{split}_{i:03d}", board(int(rng.integers(1 << 30)), 226), 9, rng)
    for name in ("01", "06", "08"):  # bo dùng để học, chọn ngưỡng và kiểm tra
        for i in range(1, 4):
            save(raw / "HRIPCB" / "train", f"{name}_short_{i:02d}_jpg.rf.{i:032x}", board(int(name), 640), 6, rng)


if __name__ == "__main__":
    make(Path(sys.argv[1] if len(sys.argv) > 1 else "."))
