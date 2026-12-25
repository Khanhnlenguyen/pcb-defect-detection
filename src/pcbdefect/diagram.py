"""Các sơ đồ trong README: phương pháp, dòng dữ liệu, bên trong mạng, bốn hướng nhìn và trang web. Mọi ảnh trên sơ đồ là ảnh thật của dự án.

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
from .infer import BOARD, TILE, VIEWS, Detector
from .isometric import DARK, LIGHT, Font, Scene, Steps
from .prepare import TEST_BOARDS, VAL_BOARDS

ROOT = Path(__file__).parents[2]
SAMPLE = "12_open_circuit_05"  # bo thuộc tập kiểm tra, dùng cho các bước 4 đến 6
CLOSEUP = "ds_0375961"
IOU = "ds_S_12074116", 0  # ảnh và số thứ tự lỗi dùng để giải thích IoU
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
        [pick(n, 130) for n in ("ds_S_12157459", "ds_S_12074116", CLOSEUP, "ds_S_11463243", "ds_S_11833697")],
    )
    crops = class_crops(raw, web)
    big = Image.open(web / "samples" / f"{SAMPLE}.jpg").convert("RGB").resize((BOARD, BOARD))
    whole, starts = big.resize((400, 400), Image.LANCZOS), tile_starts(BOARD, TILE)
    windows = [(x / BOARD, y / BOARD, (x + TILE) / BOARD, (y + TILE) / BOARD) for y in starts for x in starts]
    win = windows[6]
    tile = big.crop(tuple(round(v * BOARD) for v in win))
    maps = [im for im, _ in activations(weights, tile, (2, 4, 6))]
    found = Detector()(big, mode="board")
    files = json.loads((web / "model/config.json").read_text()).get("models", ["pcb10.onnx"])
    size = sum((web / "model" / f).stat().st_size for f in files) / 1e6

    for suffix, theme in THEMES:
        s = Scene(
            960,
            700,
            theme,
            *fonts(),
            "Quy trình nhận dạng 10 loại lỗi PCB",
            "Hai bộ dữ liệu được đổi về chung 10 lớp, bỏ ảnh trùng và ảnh lệch nhãn, chia theo bo mạch, "
            "cắt ô 226 x 226, huấn luyện YOLOv8n trên CPU và GPU, "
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
        g.label(4, "Huấn luyện YOLOv8n", ["Bốn giai đoạn trên CPU, rồi 150 epoch", "trên GPU. Ba lớp trên là ba tầng mạng"], focal=True)

        o = g.origin(5)
        s.plate(o, c, whole)
        for d in sorted(found, key=lambda d: d["box"][0] + d["box"][1]):
            s.column(o, c, grow([v / BOARD for v in d["box"]], 0.012), 0, 16 + 44 * d["score"], "bad")
        many = "Hai mô hình" if len(files) > 1 else "Mô hình"
        g.label(5, "Xuất ONNX, đưa lên web", [f"{many}, {size:.0f} MB, chấm trên bo lạ,", "rồi chạy ngay trong trình duyệt"])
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


def scan(web: Path, out: Path) -> None:
    """Đường đi của hai kiểu ảnh khi quét kỹ: cắt ô, bốn hướng nhìn, mô hình, gộp khung. Khung kết quả là kết quả thật."""
    det = Detector(web / "model" / "pcb10.onnx")
    near = Image.open(web / "samples" / f"{CLOSEUP}.jpg").convert("RGB")
    big = Image.open(web / "samples" / f"{SAMPLE}.jpg").convert("RGB").resize((BOARD, BOARD), Image.LANCZOS)
    starts = tile_starts(BOARD, TILE)
    windows = [(x, y, x + TILE, y + TILE) for y in starts for x in starts]
    rows = (("closeup", "Ảnh cận cảnh", near, near), ("board", "Ảnh cả bo", big, big.crop(windows[6])))
    born = (("Học 150 epoch", "trên GPU"), ("Học bốn giai đoạn", "trên CPU"))
    x1, x2, x3, left, right, x5, half = 104, 296, 488, 604, 756, 856, 80
    data = []
    for mode, name, im, tile in rows:
        plan = det.views.get(mode, {}).get("thorough", VIEWS["thorough"])
        turned = [tile, tile.transpose(Image.Transpose.FLIP_LEFT_RIGHT), tile.transpose(Image.Transpose.FLIP_TOP_BOTTOM)]
        turned.append(turned[1].transpose(Image.Transpose.FLIP_TOP_BOTTOM))
        found = [([v / im.width for v in d["box"]], d["score"]) for d in det(im, mode=mode)]
        data.append((mode, name, square(im, 300), [square(t, 130) for t in turned], sorted({m for *_, m in plan}), found))
    for suffix, theme in THEMES:
        s = Scene(
            960,
            428,
            theme,
            *fonts(),
            "Từ ảnh vào tới danh sách lỗi",
            "Ảnh cận cảnh đi thẳng vào bốn hướng nhìn. Ảnh cả bo được cắt thành 16 ô trước. "
            "Mỗi kiểu ảnh có một mô hình riêng, sau đó các khung trùng nhau được gộp lại.",
        )
        for x, title in ((x1, "Ảnh vào"), (x2, "Cắt ô"), (x3, "Bốn hướng nhìn"), ((left + right) / 2, "Mô hình"), (x5, "Gộp khung")):
            s.text(title, x, 40, 14.5, "accent_ink" if title == "Mô hình" else "ink", "b", "middle")
        for r, (mode, name, im, turned, models, found) in enumerate(data):
            top = 76 + r * 180
            mid = top + half / 2
            edge = half + 5
            stops = [(x1 + edge, x3 - edge)] if mode == "closeup" else [(x1 + edge, x2 - edge), (x2 + edge, x3 - edge)]
            for a, b in (*stops, (x3 + edge, left - 2), (right + 2, x5 - edge)):
                s.line([(a, mid), (b, mid)], "soft", 1.3, arrow=True)
            s.plate((x1, top), half, im, thick=6)
            s.text(name, x1, top + half + 32, 14, "ink", "b", "middle")
            if mode == "board":
                s.plate((x2, top), half, im, thick=6)
                for q in windows:
                    a, b, c, d = (v / BOARD for v in q)
                    pts = [s.at((x2, top), half, *t) for t in ((a, b), (c, b), (c, d), (a, d))]
                    s.poly(pts, fill="none", stroke="#fff", stroke_width=0.7, stroke_dasharray="3 2", opacity=0.9)
                s.frame((x2, top), half, [v / BOARD for v in windows[6]], color="mark", width=1.5)
                s.text(f"{len(windows)} ô, chồng nhau 25%", x2, top + half + 32, 12.5, "soft", "r", "middle")
            else:
                s.text("ảnh đã nhỏ, không cần cắt", x2, mid - 12, 12.5, "soft", "r", "middle")
            for t, (a, b) in zip(turned, ((0, 0), (0.53, 0), (0, 0.53), (0.53, 0.53))):
                s.plate((x3, top), half, t, (a, b, a + 0.47, b + 0.47), thick=5)
            s.text("gốc, lật ngang, dọc, cả hai", x3, top + half + 32, 12.5, "soft", "r", "middle")
            s.rect(left, mid - 42, right - left, 84, "base", "accent", 1.6)
            s.text(" và ".join(f"YOLOv8n số {m + 1}" for m in models), left + 16, mid - 14, 14.5, "accent_ink", "b")
            for k, line in enumerate(born[models[0]]):
                s.text(line, left + 16, mid + 8 + k * 17, 12.5, "soft")
            s.plate((x5, top), half + 6, im, thick=6)
            for b, score in sorted(found, key=lambda f: f[0][0] + f[0][1]):
                if mode == "board":
                    s.column((x5, top), half + 6, grow(b, 0.014), 0, 10 + 26 * score, "bad")
                else:
                    s.frame((x5, top), half + 6, grow(b, 0.012), color="mark", width=1.6)
            s.text(f"{len(found)} lỗi", x5, top + half + 38, 14, "ink", "b", "middle")
        (out / f"scan{suffix}.svg").write_text(s.svg(), encoding="utf-8")


def scoring(web: Path, docs: Path, out: Path) -> None:
    """Cách chấm: khung nào được tính là đúng, precision và recall nghĩa là gì."""
    samples = {i["file"]: i for i in json.loads((web / "samples.json").read_text(encoding="utf-8"))}
    im = Image.open(web / "samples" / f"{IOU[0]}.jpg").convert("RGB")
    _, x1, y1, x2, y2 = samples[f"{IOU[0]}.jpg"]["truth"][IOU[1]]
    x1, x2, y1, y2 = x1 * im.width, x2 * im.width, y1 * im.height, y2 * im.height
    side, cx, cy = max(x2 - x1, y2 - y1) * 2.1, (x1 + x2) / 2, (y1 + y2) / 2
    left, top = np.clip([cx - side * 0.46, cy - side * 0.46], 0, [im.width - side, im.height - side])
    crop = im.crop((round(left), round(top), round(left + side), round(top + side))).resize((240, 240), Image.BICUBIC)
    mean = json.loads((docs / "metrics.json").read_text())["closeup"]["mean"]
    precision, recall = round(mean["precision"] * 100), round(mean["recall"] * 100)
    size, vn = 136, lambda x: f"{x:.2f}".replace(".", ",")
    for suffix, theme in THEMES:
        s = Scene(
            960,
            286,
            theme,
            *fonts(),
            "Cách chấm điểm",
            "Khung dự đoán được tính là đúng khi đúng tên lỗi và IoU với khung thật từ 0,5 trở lên. "
            f"Cứ 100 khung mô hình báo thì {precision} khung đúng, cứ 100 lỗi thật thì {recall} lỗi được tìm thấy.",
        )
        s.text("Khung dự đoán phải trùng khung thật bao nhiêu?", 32, 46, 16, "ink", "b")
        for i, (target, verdict, color) in enumerate(((0.3, "sai", "bad"), (0.5, "vừa đạt", "good"), (0.8, "đúng", "good"))):
            x, y = 32 + i * (size + 18), 66
            s.photo(crop, x, y, size, size)
            k = size / side
            a, b, w, h = x + (x1 - left) * k, y + (y1 - top) * k, (x2 - x1) * k, (y2 - y1) * k
            shift = 1 - (2 * target / (1 + target)) ** 0.5  # dời khung theo đường chéo để IoU đúng bằng target
            for dx, dy, ink in ((0, 0, "#5fd690"), (w * shift, h * shift, theme["mark"])):
                for stroke, width in ((theme["case"], 4.4), (ink, 2.2)):
                    look = {"fill": "none", "stroke": stroke, "stroke_width": width}
                    s.add("rect", x=f"{a + dx:.1f}", y=f"{b + dy:.1f}", width=f"{w:.1f}", height=f"{h:.1f}", **look)
            tw = s.text(f"IoU {vn(target)}: ", x, y + size + 24, 13.5, "ink", "b")
            s.text(verdict, x + tw, y + size + 24, 13.5, color, "b")
        for x, ink, name in ((32, "#5fd690", "Khung thật"), (142, theme["mark"], "Khung mô hình vẽ")):
            s.add("rect", x=x, y=248, width=14, height=14, fill="none", stroke=ink if suffix else theme["case"], stroke_width=4.4)
            s.add("rect", x=x, y=248, width=14, height=14, fill="none", stroke=ink, stroke_width=2.2)
            s.text(name, x + 24, 260, 12.5, "soft")
        s.line([(504, 30), (504, 262)], "hair", 0.8)
        for x, name, n, rest, lines in (
            (536, f"Precision {vn(precision / 100)}", precision, "bad", ["100 khung mô hình báo,", f"{precision} khung là lỗi thật"]),
            (752, f"Recall {vn(recall / 100)}", recall, "hair", ["100 lỗi thật,", f"{recall} lỗi được tìm thấy"]),
        ):
            s.text(name, x, 46, 16, "ink", "b")
            for i in range(100):
                fill = theme["good"] if i < n else theme[rest]
                s.add("rect", x=f"{x + i % 10 * 13.8:.1f}", y=f"{66 + i // 10 * 13.8:.1f}", width=11.8, height=11.8, rx=1.5, fill=fill)
            for i, row in enumerate(lines):
                s.text(row, x, 226 + i * 18, 13, "soft")
        (out / f"scoring{suffix}.svg").write_text(s.svg(), encoding="utf-8")


def webapp(web: Path, out: Path) -> None:
    """Đường đi của một ảnh trong trang web. Phần nào nằm trong khung lớn thì chạy trên máy người dùng."""
    im = Image.open(web / "samples" / f"{SAMPLE}.jpg").convert("RGB")
    config = json.loads((web / "model/config.json").read_text())
    files = [web / "model" / f for f in config.get("models", ["pcb10.onnx"])]
    size = f"{sum(f.stat().st_size for f in files) / 1e6:.1f}".replace(".", ",").replace(",0", "")
    what = f"{len(files)} mô hình ONNX, {size} MB" if len(files) > 1 else f"Mô hình ONNX, {size} MB"
    for suffix, theme in THEMES:
        s = Scene(
            960,
            498,
            theme,
            *fonts(),
            "Kiến trúc trang web",
            "Ảnh đi từ giao diện sang luồng tính toán riêng, qua mô hình rồi về phán định. "
            "Mọi bước chạy trên máy người dùng, máy chủ chỉ gửi tệp tĩnh.",
        )
        s.rect(24, 28, 912, 328, "none", "good", 1.4)
        s.text("Trên máy người dùng", 44, 56, 14.5, "good", "b")
        s.text("Ảnh không rời khỏi khung này", 916, 56, 13, "good", "r", "end")
        s.rect(268, 78, 436, 164, "none", "hair", 1, "5 4")
        s.text("Web Worker, chạy riêng để trang không bị đứng", 284, 101, 12.5, "soft")

        flow, y = "ink", 176
        s.line([(228, y), (284, y)], flow, 1.5, arrow=True)
        s.line([(400, y), (420, y)], flow, 1.5, arrow=True)
        s.line([(544, y), (564, y)], "accent_ink", 1.5, arrow=True)
        s.line([(688, y), (736, y)], flow, 1.5, arrow=True)
        s.box(44, 78, 184, 164, "Ảnh bo mạch", [], "Tải lên, kéo thả, camera")
        s.plate((136, 144), 70, square(im, 200), thick=5)
        s.box(284, 118, 116, 108, "Cắt ô", ["16 ô 226×226", "cho ảnh cả bo"], "detector.js")
        s.box(420, 118, 124, 108, "Nhận dạng", ["ONNX Runtime", "WebAssembly"], "runtime.js", focal=True)
        s.box(564, 118, 124, 108, "Gộp khung", ["WBF bốn hướng", "NMS giữa các ô"], "detector.js")
        s.box(736, 78, 180, 164, "Phán định", ["Theo tiêu chí người", "dùng tự đặt"], "inspect.js")
        for i, (name, color) in enumerate((("Đạt", "good"), ("Xem lại", "warn"), ("Loại", "bad"))):
            s.add("circle", cx=755, cy=f"{182 + i * 20}", r=4.5, fill=theme[color])
            s.text(name, 768, 186.5 + i * 20, 13, "ink")

        s.line([(826, 242), (826, 270)], flow, 1.5, arrow=True)
        s.box(576, 270, 340, 66, "Kết quả", ["Xem 3D, bản đồ nhiệt, CSV, JSON, phiếu in"])
        s.box(44, 270, 508, 66, "Service Worker", ["Giữ một bản của trang và mô hình, mở lại được khi mất mạng"])
        s.line([(482, 270), (482, 226)], "soft", 1.2, "4 4", True)

        s.line([(298, 408), (298, 336)], "soft", 1.2, "4 4", True)
        s.box(44, 408, 508, 66, "Máy chủ tĩnh", [f"GitHub Pages, chỉ gửi trang web, ONNX Runtime và {what[0].lower() + what[1:]}"])
        s.line([(592, 426), (636, 426)], flow, 1.5, arrow=True)
        s.text("Đường đi của ảnh", 648, 430.5, 12.5, "soft")
        s.line([(592, 456), (636, 456)], "soft", 1.2, "4 4", True)
        s.text("Tải khi mở trang", 648, 460.5, 12.5, "soft")
        (out / f"webapp{suffix}.svg").write_text(s.svg(), encoding="utf-8")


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
    scan(a.web, a.docs)
    scoring(a.web, a.docs, a.docs)
    webapp(a.web, a.docs)
    dataflow(a.raw, a.docs, a.docs)
    print("Tên lớp theo thứ tự ở bước 2:", ", ".join(CLASSES_VI))


if __name__ == "__main__":
    main()
