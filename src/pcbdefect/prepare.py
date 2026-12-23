"""Tạo bộ dữ liệu huấn luyện 10 lớp từ DSPCBSD/ và HRIPCB/.

- Bỏ PCB/: đây là bản tăng cường (phóng to, xoay) của chính ảnh trong DSPCBSD/.
- Ánh xạ hai bảng ID khác nhau về một bảng chung (xem classes.py).
- DsPCBSD+: tập valid chính thức làm test; 10% tập train làm validation.
- HRIPCB: chia theo bo mạch, để test trên bo mạch mô hình chưa từng thấy.
- HRIPCB bản Roboflow có bản sao bị xoay nhưng nhãn không xoay theo: tự phát hiện và bỏ.
- Ảnh HRIPCB (640x640, cả bo) được cắt ô 226x226 cho cùng tỉ lệ với DsPCBSD+.

    python -m pcbdefect.prepare --raw . --out data/pcb10
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from .boxes import crop_labels, format_yolo, parse_yolo, tile_starts, yolo_to_xyxy
from .classes import CLASSES, DSPCBSD_TO_UNIFIED, HRIPCB_TO_UNIFIED

TILE = 226
VAL_BOARDS = {"06"}
TEST_BOARDS = {"08", "12"}


def remap(rows: np.ndarray, table: dict[int, int]) -> np.ndarray:
    rows = rows.copy()
    rows[:, 0] = [table[int(c)] for c in rows[:, 0]]
    return rows


def source_stem(name: str) -> str:
    """Tên ảnh gốc, bỏ hậu tố mà Roboflow thêm vào mỗi bản sao."""
    return re.sub(r"_jpg\.rf\..*$", "", Path(name).name.rsplit(".", 1)[0])


def dhash(path: Path) -> bytes:
    a = np.asarray(Image.open(path).convert("L").resize((17, 16)), int)
    return np.packbits(a[:, 1:] > a[:, :-1]).tobytes()


def is_val(stem: str, fraction: float = 0.1) -> bool:
    """Chia ổn định theo tên file, không phụ thuộc thứ tự đọc."""
    return int(hashlib.md5(stem.encode()).hexdigest()[:8], 16) / 16**8 < fraction


def board_split(stem: str) -> str:
    board = stem[:2]
    return "test" if board in TEST_BOARDS else "val" if board in VAL_BOARDS else "train"


def upright_images(paths: list[Path], limit: float = 3.0) -> set[Path]:
    """Lọc ảnh HRIPCB chưa bị xoay.

    Mọi ảnh gốc của cùng một bo gần như giống hệt nhau (chỉ khác vài vết lỗi nhỏ),
    còn ảnh xoay thì lệch hẳn. Ảnh gần ảnh đại diện của bo dưới `limit` mức xám là ảnh gốc.
    """
    boards: dict[str, list[Path]] = defaultdict(list)
    for p in paths:
        boards[p.name[:2]].append(p)
    keep: set[Path] = set()
    for group in boards.values():
        s = np.stack([np.asarray(Image.open(p).convert("L").resize((80, 80), Image.BOX), np.float32) for p in group])
        s -= s.mean((1, 2), keepdims=True)
        dist = np.stack([np.abs(s - a).mean((1, 2)) for a in s])
        medoid = int(np.quantile(dist, 0.3, axis=1).argmin())
        keep |= {p for p, d in zip(group, dist[medoid]) if d <= limit}
    return keep


def rot90(image: Image.Image, rows: np.ndarray, k: int) -> tuple[Image.Image, np.ndarray]:
    """Xoay ảnh và nhãn YOLO k lần 90 độ ngược chiều kim đồng hồ."""
    rows = rows.copy()
    for _ in range(k % 4):
        image = image.transpose(Image.Transpose.ROTATE_90)
        rows[:, 1:] = np.stack([rows[:, 2], 1 - rows[:, 1], rows[:, 4], rows[:, 3]], 1)
    return image, rows


def prepare(raw: Path, out: Path, seed: int = 0, board_crops: int = 6) -> dict:
    rng = np.random.default_rng(seed)
    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            (out / split / kind).mkdir(parents=True, exist_ok=True)
    images, defects = Counter(), defaultdict(Counter)

    def add(split: str, name: str, rows: np.ndarray, image) -> None:
        dst = out / split / "images" / f"{name}.jpg"
        if isinstance(image, Path):
            shutil.copyfile(image, dst)
        else:
            image.save(dst, quality=95)
        (out / split / "labels" / f"{name}.txt").write_text(format_yolo(rows))
        images[(split, name.split("_")[0])] += 1
        defects[split].update(int(c) for c in rows[:, 0])

    ds = raw / "DSPCBSD"
    test_hashes = set()
    for img in sorted((ds / "valid/images").glob("*.jpg")):
        test_hashes.add(dhash(img))
        rows = parse_yolo((ds / "valid/labels" / f"{img.stem}.txt").read_text())
        add("test", f"ds_{img.stem}", remap(rows, DSPCBSD_TO_UNIFIED), img)
    dropped = 0
    for img in sorted((ds / "train/images").glob("*.jpg")):
        if dhash(img) in test_hashes:
            dropped += 1
            continue
        rows = parse_yolo((ds / "train/labels" / f"{img.stem}.txt").read_text())
        add("val" if is_val(img.stem) else "train", f"ds_{img.stem}", remap(rows, DSPCBSD_TO_UNIFIED), img)

    seen = set()
    full = out / "hripcb_full"
    boards = sorted((raw / "HRIPCB").glob("*/images/*.jpg"))
    upright = upright_images(boards)
    for img in (p for p in boards if p in upright):
        stem, split = source_stem(img.name), board_split(source_stem(img.name))
        if stem in seen:
            continue
        seen.add(stem)
        rows = remap(parse_yolo((img.parents[1] / "labels" / f"{img.stem}.txt").read_text()), HRIPCB_TO_UNIFIED)
        im = Image.open(img).convert("RGB")
        px = yolo_to_xyxy(rows, *im.size)
        if split == "train":
            spots = []
            for k in np.resize(rng.permutation(len(px)), board_crops):
                cx, cy = (px[k, 1] + px[k, 3]) / 2, (px[k, 2] + px[k, 4]) / 2
                jx, jy = rng.uniform(-0.35, 0.35, 2) * TILE
                spots.append((cx + jx - TILE / 2, cy + jy - TILE / 2))
            spots.append(tuple(rng.uniform(0, im.width - TILE, 2)))
            for n, (x, y) in enumerate(spots):
                x0, y0 = int(np.clip(x, 0, im.width - TILE)), int(np.clip(y, 0, im.height - TILE))
                tile, lab = rot90(im.crop((x0, y0, x0 + TILE, y0 + TILE)), crop_labels(px, x0, y0, TILE), int(rng.integers(4)))
                add(split, f"hri_{stem}_{n}", lab, tile)
        else:
            for y0 in tile_starts(im.height, TILE, 0.0):
                for x0 in tile_starts(im.width, TILE, 0.0):
                    lab = crop_labels(px, x0, y0, TILE)
                    if len(lab):
                        add(split, f"hri_{stem}_{x0}_{y0}", lab, im.crop((x0, y0, x0 + TILE, y0 + TILE)))
            if split == "test":
                for kind in ("images", "labels"):
                    (full / kind).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(img, full / "images" / f"{stem}.jpg")
                (full / "labels" / f"{stem}.txt").write_text(format_yolo(rows))

    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASSES))
    (out / "data.yaml").write_text(
        f"path: {out.resolve().as_posix()}\ntrain: train/images\nval: val/images\ntest: test/images\nnames:\n{names}\n"
    )
    stats = {
        "images": {f"{s}/{src}": n for (s, src), n in sorted(images.items())},
        "defects": {s: {CLASSES[c]: defects[s][c] for c in range(len(CLASSES))} for s in ("train", "val", "test")},
        "near_duplicates_dropped": dropped,
        "hripcb_rotated_dropped": len(boards) - len(upright),
        "hripcb_val_boards": sorted(VAL_BOARDS),
        "hripcb_test_boards": sorted(TEST_BOARDS),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", type=Path, default=Path("."), help="thư mục chứa DSPCBSD/ và HRIPCB/")
    p.add_argument("--out", type=Path, default=Path("data/pcb10"))
    p.add_argument("--board-crops", type=int, default=6, help="số ô cắt quanh lỗi trên mỗi ảnh train HRIPCB")
    a = p.parse_args()
    print(json.dumps(prepare(a.raw, a.out, board_crops=a.board_crops), indent=2, ensure_ascii=False))
