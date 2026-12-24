"""Ba sơ đồ trong README: phương pháp, dòng dữ liệu và bên trong mạng. Mọi ảnh trên sơ đồ là ảnh thật của dự án.

python -m pcbdefect.diagram --raw .
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .boxes import tile_starts
from .classes import CLASSES, CLASSES_VI
from .infer import BOARD, TILE, Detector
from .isometric import DARK, LIGHT, Font, Scene, Steps
from .prepare import TEST_BOARDS, VAL_BOARDS

ROOT = Path(__file__).parents[2]
SAMPLE = "12_open_circuit_05"  # bo thuộc tập kiểm tra, dùng cho các bước 4 đến 6
CLOSEUP = "ds_S_12074116"
SCRATCH = "S_10267829", (0.3407, 0.3009, 0.2832, 0.2655)  # ảnh mẫu trên web không có lỗi xước, lấy thêm một ảnh
THEMES = (("", LIGHT), ("-dark", DARK))


def fonts() -> tuple[Font, Font]:
    parts = ("latin", "vietnamese", "latin-ext")
    return tuple(Font(*(ROOT / "web" / "fonts" / f"be-vietnam-pro-{p}-{w}.woff2" for p in parts)) for w in (400, 600))


def square(im: Image.Image, size: int) -> Image.Image:
    s = min(im.size)
    x, y = (im.width - s) // 2, (im.height - s) // 2
    return im.convert("RGB").crop((x, y, x + s, y + s)).resize((size, size), Image.LANCZOS)


def grow(b, d: float) -> tuple[float, ...]:
    """Nới khung ra một chút để nhìn rõ ở cỡ nhỏ."""
    return max(b[0] - d, 0), max(b[1] - d, 0), min(b[2] + d, 1), min(b[3] + d, 1)


def activations(weights: Path, im: Image.Image, layers: tuple[int, ...], side: int = 416) -> list[tuple[Image.Image, tuple[int, ...]]]:
    """Độ kích hoạt trung bình theo kênh của vài tầng, kèm kích thước (kênh, cao, rộng)."""
    import torch
    from matplotlib.colors import LinearSegmentedColormap
    from ultralytics import YOLO

    net, seen = YOLO(weights).model.float().eval(), {}
    hooks = [net.model[i].register_forward_hook(lambda _m, _x, y, i=i: seen.__setitem__(i, y)) for i in layers]
    x = torch.from_numpy(np.array(im.convert("RGB").resize((side, side), Image.BILINEAR))).permute(2, 0, 1)[None].float() / 255
    with torch.no_grad():
        net(x)
    for h in hooks:
        h.remove()
    cmap = LinearSegmentedColormap.from_list("act", ["#06261a", "#12784d", "#ffd766"])
    out = []
    for i in layers:
        shape = tuple(seen[i].shape[1:])
        a = seen[i][0]
        a = (a - a.mean((1, 2), keepdim=True)).abs().mean(0).numpy()
        low, high = np.quantile(a, 0.02), np.quantile(a, 0.995)
        a = np.clip((a - low) / (high - low + 1e-9), 0, 1)
        out.append((Image.fromarray((cmap(a)[..., :3] * 255).astype(np.uint8)).resize((240, 240), Image.NEAREST), shape))
    return out


def class_crops(raw: Path, web: Path, size: int = 110) -> list[Image.Image]:
    """Mỗi lớp một ảnh cắt sát lỗi, theo thứ tự ID."""
    best: dict[int, tuple[float, Path, tuple[float, ...]]] = {}
    for s in json.loads((web / "samples.json").read_text(encoding="utf-8")):
        path = web / "samples" / s["file"]
        for c, x1, y1, x2, y2 in s["truth"]:
            score = abs((x1 + x2) / 2 - 0.5) + abs((y1 + y2) / 2 - 0.5) + (0 if path.name.startswith("ds_") else 1)
            if c not in best or score < best[c][0]:
                best[c] = (score, path, (x1, y1, x2, y2))
    stem, (x, y, w, h) = SCRATCH
    best[CLASSES.index("conductor_scratch")] = (
        0,
        raw / "DSPCBSD/valid/images" / f"{stem}.jpg",
        (x - w / 2, y - h / 2, x + w / 2, y + h / 2),
    )
    out = []
    for c in range(len(CLASSES)):
        _, path, (x1, y1, x2, y2) = best[c]
        im = Image.open(path).convert("RGB")
        half = max((x2 - x1) * im.width, (y2 - y1) * im.height) * 0.95
        cx, cy = (
            float(np.clip(v, half, n - half)) for v, n in (((x1 + x2) / 2 * im.width, im.width), ((y1 + y2) / 2 * im.height, im.height))
        )
        out.append(im.crop((round(cx - half), round(cy - half), round(cx + half), round(cy + half))).resize((size, size), Image.BICUBIC))
    return out


def method(raw: Path, web: Path, weights: Path, out: Path) -> None:
    pick = lambda n, s: square(Image.open(web / "samples" / f"{n}.jpg"), s)
    boards: dict[str, Image.Image] = {}
    for f in sorted((raw / "HRIPCB/train/images").glob("*.jpg")):
        if f.name[:2] not in boards:
            boards[f.name[:2]] = square(Image.open(f), 120)
    first, near = (
        pick("12_missing_hole_01", 260),
        [pick(n, 130) for n in ("ds_S_12157459", CLOSEUP, "ds_0375961", "ds_S_11463243", "ds_S_11833697")],
    )
    crops = class_crops(raw, web)
    big = Image.open(web / "samples" / f"{SAMPLE}.jpg").convert("RGB").resize((BOARD, BOARD))
    whole, starts = big.resize((400, 400), Image.LANCZOS), tile_starts(BOARD, TILE)
    windows = [(x / BOARD, y / BOARD, (x + TILE) / BOARD, (y + TILE) / BOARD) for y in starts for x in starts]
    win = windows[6]
    tile = big.crop(tuple(round(v * BOARD) for v in win))
    maps = [im for im, _ in activations(weights, tile, (2, 4, 6))]
    found = Detector()(big, mode="board")
    size = (web / "model/pcb10.onnx").stat().st_size / 2**20

    for suffix, theme in THEMES:
        s = Scene(
            960,
            700,
            theme,
            *fonts(),
            "Quy trình nhận dạng 10 loại lỗi PCB",
            "Hai bộ dữ liệu được đổi về chung 10 lớp, bỏ ảnh trùng và ảnh lệch nhãn, chia theo bo mạch, "
            "cắt ô 226 x 226, huấn luyện YOLOv8n bốn giai đoạn, "
            "xuất ONNX, chấm trên tập kiểm tra và đưa lên web.",
        )
        g = Steps(s)
        g.NOTE = 14
        c = g.HALF
        g.connect(6, 4)

        o = g.origin(0)
        s.plate(o, c, first, (0, 0, 0.64, 0.64), z=18, thick=8)
        for im, (x, y), z in zip(near, ((0.7, 0), (0.7, 0.35), (0, 0.7), (0.35, 0.7), (0.7, 0.7)), (10, 4, 10, 4, 0)):
            s.plate(o, c, im, (x, y, x + 0.3, y + 0.3), z=z, thick=6)
        g.label(0, "Hai bộ dữ liệu", ["HRIPCB: cả bo mạch, 6 loại lỗi", "DsPCBSD+: cận cảnh, 9 loại lỗi"])

        o = g.origin(1)
        places = [(0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (1, 1), (2, 1), (3, 1), (1, 2), (2, 2)]
        for im, (i, j) in zip(crops, places):
            x, y = i * 0.255, j * 0.255 + 0.12
            s.plate(o, c, im, (x, y, x + 0.235, y + 0.235), thick=6)
        g.label(1, "Thống nhất 10 lớp", ["Hai bộ đánh số lỗi khác nhau,", "nên phải đổi về chung một bảng"])

        o = g.origin(2)
        keep = [k for k in sorted(boards) if k not in TEST_BOARDS | VAL_BOARDS] + sorted(VAL_BOARDS)
        for i, key in enumerate(keep):
            x, y, val = i % 4 * 0.255, i // 4 * 0.255, key in VAL_BOARDS
            s.plate(o, c, boards[key], (x, y, x + 0.235, y + 0.235), thick=5, edge="good" if val else "hair", width=1.8 if val else 1)
        for i, key in enumerate(sorted(TEST_BOARDS)):
            s.plate(o, c, boards[key], (0.12 + i * 0.4, 0.66, 0.48 + i * 0.4, 1.02), thick=8, edge="ink", width=1.4)
        g.label(2, "Loại trùng, chia theo bo", ["Bảy bo để học, viền xanh để chọn,", "hai bo phía trước chỉ để kiểm tra"])

        o = g.origin(3)
        s.plate(o, c, whole)
        for x1, y1, x2, y2 in windows:
            s.poly(
                [s.at(o, c, *q) for q in ((x1, y1), (x2, y1), (x2, y2), (x1, y2))],
                fill="none",
                stroke="#fff",
                stroke_width=0.8,
                stroke_dasharray="4 3",
                opacity=0.9,
            )
        s.frame(o, c, win, color="mark", width=1.6)
        s.drop(o, c, ((win[0], win[3]), (win[2], win[3]), (win[2], win[1])), 0, 60)
        s.plate(o, c, tile, win, z=60, thick=5, edge="good", width=1.6)
        g.label(3, "Cắt ô 226×226 px", [f"Mỗi bo thành {len(windows)} ô chồng nhau, cùng", "tỉ lệ với ảnh cận cảnh"])

        o = g.origin(4)
        for k, (im, r) in enumerate(zip([tile, *maps], (0.0, 0.1, 0.2, 0.3))):
            if k:
                s.drop(o, c, ((r, 1 - r), (1 - r, 1 - r), (1 - r, r)), (k - 1) * 30, k * 30)
            s.plate(o, c, im, (r, r, 1 - r, 1 - r), z=k * 30, thick=5, edge="hair" if k else "accent", width=1 if k else 1.8)
        g.label(4, "Huấn luyện YOLOv8n", ["Bốn giai đoạn, ảnh lớn dần từ 256", "lên 416 px. Ba lớp trên là ba tầng mạng"], focal=True)

        o = g.origin(5)
        s.plate(o, c, whole)
        for d in sorted(found, key=lambda d: d["box"][0] + d["box"][1]):
            s.column(o, c, grow([v / BOARD for v in d["box"]], 0.012), 0, 16 + 44 * d["score"], "bad")
        g.label(5, "Xuất ONNX, đưa lên web", [f"Mô hình {size:.0f} MB, chấm trên bo lạ, rồi", "chạy ngay trong trình duyệt"])
        (out / f"pcb-pipeline{suffix}.svg").write_text(s.svg(), encoding="utf-8")


def network(web: Path, weights: Path, out: Path) -> None:
    """Một ảnh cận cảnh đi qua mạng: các tầng nông thấy cạnh, tầng sâu thấy vùng rộng, đầu ra là khung."""
    im = Image.open(web / "samples" / f"{CLOSEUP}.jpg").convert("RGB")
    layers = ((2, "Tầng 2"), (4, "Tầng 4"), (6, "Tầng 6"), (9, "Tầng 9"))
    maps, found = activations(weights, im, tuple(i for i, _ in layers)), Detector()(im, mode="closeup")
    half, step = 70, 159
    for suffix, theme in THEMES:
        s = Scene(
            960,
            214,
            theme,
            *fonts(),
            "Bên trong YOLOv8n",
            "Một ảnh cận cảnh đi qua bốn tầng của mạng. Ô vuông của bản đồ kích hoạt to dần, và đầu ra là khung quanh từng lỗi.",
        )
        items = [("Ảnh vào", "416×416 px", square(im, 240))]
        items += [(name, f"{shape[1]}×{shape[2]} ô, {shape[0]} kênh", m) for (_, name), (m, shape) in zip(layers, maps)]
        items += [("Kết quả", f"{len(found)} lỗi, {len({d['class'] for d in found})} loại", square(im, 240))]
        for i, (name, note, picture) in enumerate(items):
            o = (82 + i * step, 36)
            if i:
                s.line([(o[0] - step + half + 3, o[1] + half / 2), (o[0] - half - 3, o[1] + half / 2)], "soft", 1.2)
            last = i == len(items) - 1
            s.plate(o, half, picture, thick=6, edge="accent" if last else "hair", width=1.6 if last else 1)
            if last:
                for d in found:
                    s.frame(o, half, grow([v / im.width for v in d["box"]], 0.015), color="mark", width=1.7)
            s.text(name, o[0], 142, 16, "accent_ink" if last else "ink", "b", "middle")
            s.text(note, o[0], 163, 12.5, "soft", "r", "middle")
        s.text("Màu càng vàng, tầng đó phản ứng càng mạnh.", 960 / 2, 195, 13, "soft", "r", "middle")
        (out / f"network{suffix}.svg").write_text(s.svg(), encoding="utf-8")


def dataflow(raw: Path, docs: Path, out: Path) -> None:
    """Từ ba thư mục ảnh tới ba tập: bao nhiêu ảnh bị loại và vì sao."""
    stats = json.loads((docs / "dataset_stats.json").read_text(encoding="utf-8"))
    count = lambda folder: sum(1 for _ in (raw / folder).glob("*/images/*.jpg"))
    pcb, ds, hri = count("PCB"), count("DSPCBSD"), count("HRIPCB")
    split = {k: stats["images"][f"{k}/ds"] for k in ("train", "val", "test")}
    boards = {f.name[:2]: set() for f in (raw / "HRIPCB").glob("*/images/*.jpg")}
    for f in (raw / "HRIPCB").glob("*/images/*.jpg"):
        boards[f.name[:2]].add(f.name.split("_jpg.rf.")[0])
    held = {"val": stats["hripcb_val_boards"], "test": stats["hripcb_test_boards"]}
    whole = {k: sum(len(boards[b]) for b in v) for k, v in held.items()}
    rotated, twins = stats["hripcb_rotated_dropped"], stats["near_duplicates_dropped"]
    whole["train"] = stats["images"]["train/hri"] // 7  # mỗi ảnh cả bo trong tập train được cắt thành 7 ô
    repeats = hri - rotated - sum(whole.values())
    vn = lambda n: f"{n:,}".replace(",", ".")
    total, lost = pcb + ds + hri, pcb + twins + rotated + repeats

    unit, gap, x = 268 / total, 30, (196, 470, 744)
    rows = [("PCB", pcb), ("DsPCBSD+", ds), ("HRIPCB", hri)]
    out_rows = [
        ("Loại bỏ", lost, "bad"),
        ("Huấn luyện", split["train"] + whole["train"], "good"),
        ("Validation", split["val"] + whole["val"], "good"),
        ("Kiểm tra", split["test"] + whole["test"], "good"),
    ]
    tops, ends, y = [], [], 72.0
    for _, n in rows:
        tops.append(y)
        y += n * unit + gap
    y = 72.0
    for _, n, _ in out_rows:
        ends.append(y)
        y += n * unit + (gap if n * unit > 40 else 36)
    height = round(ends[-1] + out_rows[-1][1] * unit + 36)
    why = [f"{vn(pcb)} bản sao từ DsPCBSD+", f"{rotated} ảnh xoay lệch nhãn", f"{repeats + twins} ảnh lặp lại"]
    desc = (
        f"Từ {vn(total)} ảnh trong ba thư mục, {vn(lost)} ảnh trùng hoặc lệch nhãn bị loại, "
        "còn lại được chia thành tập huấn luyện, validation và kiểm tra."
    )
    for suffix, t in THEMES:
        s = Scene(960, height, t, *fonts(), "Dòng dữ liệu", desc)
        s.text("Ba thư mục tải về", x[0] + 8, 44, 13.5, "soft", "r", "end")
        s.text("Ảnh đi về đâu", x[2] - 8, 44, 13.5, "soft")
        cursor = list(ends)

        def flow(i: int, start: float, n: int, k: int, color: str, s=s, cursor=cursor) -> float:
            h = n * unit
            if h > 0.05:
                s.band((x[0] + 8, start), (x[2] - 8, cursor[k]), max(h, 0.8), color, 0.3)
            cursor[k] += h
            return start + h

        flow(0, tops[0], pcb, 0, "bad")
        a = flow(1, tops[1], twins, 0, "bad")
        for k, key in ((1, "train"), (2, "val"), (3, "test")):
            a = flow(1, a, split[key], k, "good")
        a = flow(2, tops[2], rotated + repeats, 0, "bad")
        for k, key in ((1, "train"), (2, "val"), (3, "test")):
            a = flow(2, a, whole[key], k, "good")
        for (name, n), top in zip(rows, tops):
            h = max(n * unit, 2)
            s.add("rect", x=x[0], y=f"{top:.1f}", width=8, height=f"{h:.1f}", fill=t["ink"])
            m = top + h / 2
            s.text(name, x[0] - 12, m - 3, 16, "ink", "b", "end")
            s.text(f"{vn(n)} ảnh", x[0] - 12, m + 15, 13, "soft", "r", "end")
        for (name, n, color), top in zip(out_rows, ends):
            h = max(n * unit, 2)
            s.add("rect", x=x[2] - 8, y=f"{top:.1f}", width=8, height=f"{h:.1f}", fill=t[color])
            m = top + h / 2 - (27 if color == "bad" else 0)
            w = s.text(name, x[2] + 12, m + 5, 16, "bad" if color == "bad" else "ink", "b")
            s.text(vn(n), x[2] + 20 + w, m + 5, 14, "soft")
            for i, line in enumerate(why if color == "bad" else []):
                s.text(line, x[2] + 12, m + 27 + i * 18, 12.5, "soft")
        (out / f"dataflow{suffix}.svg").write_text(s.svg(), encoding="utf-8")
    print(f"{vn(total)} ảnh, loại {vn(lost)} ({lost / total:.0%}), lặp lại {repeats}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Vẽ các sơ đồ trong README")
    ap.add_argument("--raw", type=Path, default=ROOT, help="thư mục chứa PCB/, DSPCBSD/ và HRIPCB/")
    ap.add_argument("--web", type=Path, default=ROOT / "web")
    ap.add_argument("--weights", type=Path, default=ROOT / "weights" / "pcb10.pt")
    ap.add_argument("--docs", type=Path, default=ROOT / "docs")
    a = ap.parse_args()
    method(a.raw, a.web, a.weights, a.docs)
    network(a.web, a.weights, a.docs)
    dataflow(a.raw, a.docs, a.docs)
    print("Tên lớp theo thứ tự ở bước 2:", ", ".join(CLASSES_VI))


if __name__ == "__main__":
    main()
