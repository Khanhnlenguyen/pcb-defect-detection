"""Vẽ toàn bộ hình trong docs/images từ dữ liệu, mô hình và số liệu thật.

    pcbdefect figures --data data/pcb10 --raw . --runs runs/a runs/b
"""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from PIL import Image

from .boxes import iou_matrix, parse_yolo, tile_starts, yolo_to_xyxy
from .classes import CLASSES, CLASSES_VI, HRIPCB_TO_UNIFIED
from .infer import BOARD, TILE, Detector
from .prepare import remap, source_stem, upright_images

# Cùng bảng màu và phông chữ với trang web và các sơ đồ SVG: xanh lớp phủ, cam đồng.
MAIN, PALE, SECOND, INK, MUTED, GRID, YELLOW = "#14784c", "#b7d6c5", "#cf7a45", "#10211a", "#4d5f56", "#e3e9e4", "#ffe100"
NAMES = [f"{v}\n{e}" for v, e in zip(CLASSES_VI, CLASSES)]
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#a5cdb7", MAIN, "#07301f"])
JPG = {"quality": 88}



def fonts(folder: Path = Path(__file__).parents[2] / "web" / "fonts") -> list[str]:
    """Nạp Be Vietnam Pro của trang web cho matplotlib. Mỗi bộ ký tự là một họ phông riêng, chữ thiếu ở họ này sẽ lấy ở họ sau."""
    try:
        from fontTools.ttLib import TTFont
    except ImportError:
        return []
    families, temp = [], Path(tempfile.mkdtemp(prefix="pcb-font-"))
    for part in ("latin", "vietnamese", "latin-ext"):
        family = f"Be Vietnam Pro {part}"
        for weight in (400, 600):
            source = folder / f"be-vietnam-pro-{part}-{weight}.woff2"
            if not source.exists():
                return []
            font = TTFont(source)
            font.flavor = None
            for name in font["name"].names:
                if name.nameID in (1, 16):
                    name.string = family
                elif name.nameID in (2, 17):
                    name.string = "SemiBold" if weight == 600 else "Regular"
            font["OS/2"].usWeightClass = weight
            font.save(temp / f"{part}-{weight}.ttf")
            font_manager.fontManager.addfont(temp / f"{part}-{weight}.ttf")
        families.append(family)
    return families


plt.rcParams.update({
    "font.family": [*fonts(), "DejaVu Sans"], "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white", "axes.titleweight": "semibold",
    "axes.titlelocation": "left", "axes.titlesize": 14,
})


# ---------- Tiện ích ----------
def vn(n: float) -> str:
    return f"{n:,.0f}".replace(",", ".")


def dec(x: float, k: int = 2) -> str:
    return f"{x:.{k}f}".replace(".", ",")


def bare(ax) -> None:
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines[:].set_visible(False)


def finish(fig, path: Path) -> None:
    fig.savefig(path, **({"pil_kwargs": JPG} if path.suffix == ".jpg" else {}))
    plt.close(fig)


def show(ax, image, items, color=YELLOW, size=8.5, pad=2.0) -> None:
    """items: danh sách (chữ hoặc None, (x1, y1, x2, y2))."""
    ax.imshow(image)
    for text, (x1, y1, x2, y2) in items:
        for ec, lw in (("black", 3.6), (color, 1.8)):
            ax.add_patch(Rectangle((x1 - pad, y1 - pad), x2 - x1 + 2 * pad, y2 - y1 + 2 * pad, fill=False, ec=ec, lw=lw))
        if text:
            ax.text(x1 - pad, max(y1 - pad - 2, 0), text, fontsize=size, color=INK, va="bottom", clip_on=True,
                    bbox=dict(fc=color, ec="none", pad=1.2))
    ax.set_xlim(0, image.width)
    ax.set_ylim(image.height, 0)
    bare(ax)


def load(data: Path, split: str, pattern: str = "*"):
    for f in sorted((data / split / "labels").glob(f"{pattern}.txt")):
        yield f.stem, parse_yolo(f.read_text())


def sample(folder: Path, stem: str):
    im = Image.open(folder / "images" / f"{stem}.jpg").convert("RGB")
    return im, yolo_to_xyxy(parse_yolo((folder / "labels" / f"{stem}.txt").read_text()), *im.size)


# ---------- Dữ liệu ----------
def composition(data: Path, out: Path) -> None:
    n = {s: np.zeros(len(CLASSES)) for s in ("ds", "hri")}
    for split in ("train", "val", "test"):
        for stem, rows in load(data, split):
            np.add.at(n[stem.split("_")[0]], rows[:, 0].astype(int), 1)
    order = np.argsort(n["ds"] + n["hri"])
    fig, ax = plt.subplots(figsize=(9, 5.6))
    y = np.arange(len(CLASSES))
    ax.barh(y, n["ds"][order], color=MAIN, height=0.62, label="DsPCBSD+", edgecolor="white", linewidth=1.5)
    ax.barh(y, n["hri"][order], left=n["ds"][order], color=SECOND, height=0.62, label="HRIPCB (đã cắt ô)", edgecolor="white", linewidth=1.5)
    for i, k in enumerate(order):
        ax.text(n["ds"][k] + n["hri"][k] + 50, i, vn(n["ds"][k] + n["hri"][k]), va="center")
    ax.set_yticks(y, [NAMES[k] for k in order], fontsize=9.5)
    ax.set_xticks([])
    ax.spines[["bottom", "left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Số lỗi theo lớp trong bộ dữ liệu 10 lớp", pad=14)
    ax.legend(frameon=False, loc="lower right")
    finish(fig, out / "class_distribution.png")


def gallery(data: Path, out: Path, per_class: int = 4) -> None:
    rng = np.random.default_rng(3)
    pool: dict[int, list] = {c: [] for c in range(len(CLASSES))}
    for stem, rows in load(data, "train"):
        if len(set(rows[:, 0])) == 1 and (rows[:, 3:].max(1) > 0.03).any() and rows[:, 3:].max() < 0.6:
            pool[int(rows[0, 0])].append(stem)
    fig, axes = plt.subplots(per_class, len(CLASSES), figsize=(17, 7.6))
    for c in range(len(CLASSES)):
        for r, stem in enumerate(rng.choice(pool[c], per_class, replace=False)):
            im, rows = sample(data / "train", stem)
            show(axes[r, c], im, [(None, b[1:]) for b in rows], pad=3)
            if r == 0:
                axes[r, c].set_title(NAMES[c].replace("_foreign", "\nforeign"), fontsize=9.5, loc="center", va="bottom")
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    finish(fig, out / "class_gallery.jpg")


def sizes(data: Path, out: Path) -> None:
    px: list[list[float]] = [[] for _ in CLASSES]
    for split in ("train", "val", "test"):
        for _, rows in load(data, split):
            for r in rows:
                px[int(r[0])].append(float(np.sqrt(r[3] * r[4]) * TILE))
    order = np.argsort([np.median(p) for p in px])
    fig, ax = plt.subplots(figsize=(9, 5.6))
    for i, k in enumerate(order):
        lo, q1, md, q3, hi = np.percentile(px[k], [5, 25, 50, 75, 95])
        ax.plot([lo, hi], [i, i], color=PALE, lw=3, solid_capstyle="round")
        ax.plot([q1, q3], [i, i], color=MAIN, lw=9, solid_capstyle="round")
        ax.plot(md, i, "o", color="white", ms=6, mec=INK, mew=1.4, zorder=3)
        ax.text(hi + 3, i, f"{md:.0f} px", va="center")
    ax.set_yticks(range(len(order)), [NAMES[k] for k in order], fontsize=9.5)
    ax.set_xlim(0, None)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("Cạnh trung bình của khung (pixel, trên ô 226×226). Thanh đậm: 50% giữa. Thanh nhạt: 90% giữa. Số ghi: trung vị.")
    ax.set_title("Kích thước lỗi theo lớp", pad=14)
    finish(fig, out / "defect_sizes.png")


def rotated_labels(raw: Path, out: Path, stem: str = "12_open_circuit_05") -> None:
    paths = sorted((raw / "HRIPCB").glob("*/images/*.jpg"))
    group = [p for p in paths if p.name[:2] == stem[:2]]
    good = upright_images(group)
    pair = [p for p in group if source_stem(p.name) == stem]
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.4))
    titles = "Ảnh gốc: khung nằm đúng vết đứt", "Bản xoay: nhãn không xoay theo, khung lệch"
    for ax, want, title, color in zip(axes, (True, False), titles, (YELLOW, "#ff5a47")):
        p = next(q for q in pair if (q in good) == want)
        im = Image.open(p).convert("RGB")
        rows = yolo_to_xyxy(remap(parse_yolo((p.parents[1] / "labels" / f"{p.stem}.txt").read_text()), HRIPCB_TO_UNIFIED), *im.size)
        show(ax, im, [(CLASSES_VI[int(r[0])], r[1:]) for r in rows], color=color, size=9.5, pad=4)
        ax.set_title(title, fontsize=15)
    fig.tight_layout()
    finish(fig, out / "rotated_labels.jpg")


CLEAR = {1: "ds_S_10030918"}  # ví dụ dễ nhìn hơn ảnh lấy ngẫu nhiên
OLD_NAMES = ["missing_hole", "mouse_bite", "open_circuit", "short_circuit", "spur", "spurious_copper"]


def wrong_names(data: Path, out: Path) -> None:
    """Sáu ID đầu của DsPCBSD+: tên cũ trong báo cáo lần 1 và lỗi thật trên ảnh."""
    rng = np.random.default_rng(8)
    pool: dict[int, list] = {c: [] for c in range(6)}
    for stem, rows in load(data, "train", "ds_*"):
        if len(rows) == 1 and rows[0, 0] < 6 and 0.06 < rows[0, 3:].max() < 0.3 and abs(rows[0, 1:3] - 0.5).max() < 0.28:
            pool[int(rows[0, 0])].append(stem)
    fig, axes = plt.subplots(1, 6, figsize=(17, 3.7))
    for c, ax in enumerate(axes):
        im, rows = sample(data / "train", CLEAR.get(c) or rng.choice(pool[c]))
        show(ax, im, [(None, rows[0, 1:])], pad=4)
        ax.set_title(f"ID {c}\nTên cũ: {OLD_NAMES[c]}", fontsize=11, loc="center", color="#b92615", fontweight="normal")
        ax.set_xlabel(f"Thật ra là: {CLASSES_VI[c].lower()}", fontsize=12, color=INK, fontweight="semibold", labelpad=7)
    fig.subplots_adjust(wspace=0.06)
    finish(fig, out / "wrong_names.jpg")


def duplicates(folder: Path, out: Path) -> None:
    """folder: vài ảnh DSPCBSD (<tên>.jpg) cùng các bản sao trong PCB (<tên>_jpg.rf.*.jpg)."""
    stems = sorted({source_stem(p.name) for p in folder.glob("*.jpg")})[:3]
    fig, axes = plt.subplots(len(stems), 4, figsize=(11, 2.75 * len(stems)), squeeze=False)
    for r, stem in enumerate(stems):
        files = [folder / f"{stem}.jpg", *sorted(folder.glob(f"{stem}_jpg*.jpg"))[:3]]
        for c, f in enumerate(files):
            axes[r, c].imshow(Image.open(f).convert("RGB").resize((320, 320)))
            bare(axes[r, c])
            if r == 0:
                axes[r, c].set_title("DSPCBSD, ảnh gốc" if c == 0 else f"PCB, bản sao {c}", fontsize=12, loc="center")
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    finish(fig, out / "duplicate_images.jpg")


# ---------- Phương pháp ----------
def sliding_window(data: Path, out: Path, det: Detector, stem: str = "08_short_07") -> None:
    im, truth = sample(data / "boards/test", stem)
    work, starts = im.resize((BOARD, BOARD)), tile_starts(BOARD, TILE)
    dets = det(work, mode="board")
    best = max((d for d in dets), key=lambda d: d["score"])
    cx, cy = (best["box"][0] + best["box"][2]) / 2, (best["box"][1] + best["box"][3]) / 2
    x0 = min(starts, key=lambda s: abs(s + TILE / 2 - cx))
    y0 = min(starts, key=lambda s: abs(s + TILE / 2 - cy))
    fig, axes = plt.subplots(1, 3, figsize=(17, 6))
    axes[0].imshow(work)
    for y in starts:
        for x in starts:
            axes[0].add_patch(Rectangle((x + 1, y + 1), TILE - 2, TILE - 2, fill=False, ec="white", lw=1.3, alpha=0.85))
    axes[0].add_patch(Rectangle((x0, y0), TILE, TILE, fc=YELLOW, ec=YELLOW, alpha=0.3, lw=3))
    bare(axes[0])
    tile = work.crop((x0, y0, x0 + TILE, y0 + TILE))
    inside = [(CLASSES_VI[d["class_id"]], np.array(d["box"]) - [x0, y0, x0, y0]) for d in dets
              if d["box"][0] > x0 and d["box"][1] > y0 and d["box"][2] < x0 + TILE and d["box"][3] < y0 + TILE]
    show(axes[1], tile, inside, size=11)
    show(axes[2], work, [(CLASSES_VI[d["class_id"]], d["box"]) for d in dets], size=9, pad=3)
    for ax, t in zip(axes, ("1. Chia 16 ô chồng nhau 25%", "2. Nhận dạng từng ô, phóng to", "3. Gộp lại, bỏ kết quả trùng")):
        ax.set_title(t, fontsize=14)
    fig.tight_layout()
    finish(fig, out / "sliding_window.jpg")


def four_views(data: Path, out: Path, det: Detector) -> None:
    """Ví dụ ảnh mà quét một lần bỏ sót còn quét kỹ thì tìm được."""
    folder, pick, best = data / "val", None, 0
    for f in sorted((folder / "images").glob("ds_*.jpg")):
        im, truth = sample(folder, f.stem)
        if not 2 <= len(truth) <= 6:
            continue
        def hits(dets):
            if not dets:
                return 0
            iou = iou_matrix(truth[:, 1:], np.array([d["box"] for d in dets]))
            return int(((iou > 0.5) & (truth[:, :1] == [[d["class_id"] for d in dets]])).any(1).sum())
        fast, full = det(im, mode="closeup", thorough=False), det(im, mode="closeup")
        gain = hits(full) - hits(fast)
        if hits(full) == len(truth) == len(full) and hits(fast) == len(fast) and gain > best:
            pick, best = (im, truth, fast, full), gain
            if gain >= 2:
                break
    if pick is None:
        raise SystemExit("Không có ảnh nào mà quét kỹ tìm được nhiều hơn quét nhanh.")
    im, truth, fast, full = pick
    turn = Image.Transpose
    flips = [im, *(im.transpose(t) for t in (turn.FLIP_LEFT_RIGHT, turn.FLIP_TOP_BOTTOM, turn.ROTATE_180))]
    fig, axes = plt.subplots(1, 7, figsize=(19, 3.3), gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.12, 1, 1]})
    for ax, v, t in zip(axes[:4], flips, ("Gốc", "Lật ngang", "Lật dọc", "Lật cả hai")):
        ax.imshow(v)
        bare(ax)
        ax.set_title(t, fontsize=12, loc="center")
    axes[4].axis("off")
    label = lambda ds: [(f"{CLASSES_VI[d['class_id']]} {dec(d['score'])}", d["box"]) for d in ds]
    show(axes[5], im, label(fast), size=7.5)
    show(axes[6], im, label(full), size=7.5)
    axes[5].set_title(f"Quét 1 lần: {len(fast)}/{len(truth)} lỗi", fontsize=12, loc="center")
    axes[6].set_title(f"Hợp nhất 4 lần: {len(full)}/{len(truth)} lỗi", fontsize=12, loc="center")
    fig.subplots_adjust(wspace=0.05)
    finish(fig, out / "four_views.jpg")


# ---------- Kết quả ----------
def curves(runs: list[Path], out: Path) -> None:
    rows, cuts = [], []
    for run in runs:
        part = [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(open(run / "results.csv"))]
        for r in part:
            r["epoch"] += cuts[-1] if cuts else 0
        rows += part
        cuts.append(len(rows))
    ep = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, key, title in zip(axes, ("box_loss", "cls_loss", "dfl_loss"), ("Box loss", "Class loss", "DFL loss")):
        for part, color in (("train", MAIN), ("val", SECOND)):
            ax.plot(ep, [r[f"{part}/{key}"] for r in rows], color=color, lw=2, label=part)
        ax.set_title(title, fontsize=12)
    axes[0].legend(frameon=False)
    for key, color, lab in (("metrics/mAP50(B)", MAIN, "mAP@0.5"), ("metrics/mAP50-95(B)", SECOND, "mAP@0.5:0.95")):
        v = [r[key] for r in rows]
        axes[3].plot(ep, v, color=color, lw=2)
        axes[3].annotate(f"{lab}\n{dec(v[-1])}", (ep[-1], v[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=10)
    axes[3].set_ylim(0, 1)
    axes[3].set_title("mAP trên tập validation", fontsize=12)
    for ax in axes:
        for c in cuts[:-1]:
            ax.axvline(c + 0.5, color=MUTED, lw=1, ls=(0, (4, 3)))
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        ax.set_xlabel("Epoch")
        ax.tick_params(length=0)
    fig.tight_layout()
    finish(fig, out / "training_curves.png")


def gpu_curves(folder: Path, out: Path) -> None:
    """Hai lần huấn luyện trên GPU: mAP trên validation theo epoch và theo số giờ."""
    runs = [(f, [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(open(f))]) for f in sorted(folder.glob("*.csv"))]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for (f, rows), color in zip(runs, (MAIN, SECOND)):
        arch, side = f.stem.split("_")
        name = f"{arch.replace('yolo', 'YOLO')}, {side} px"
        ep, hours = [r["epoch"] for r in rows], [r["time"] / 3600 for r in rows]
        ap = [r["metrics/mAP50(B)"] for r in rows]
        axes[0].plot(ep, ap, color=color, lw=2.2, label=name)
        axes[1].plot(hours, ap, color=color, lw=2.2)
        best = int(np.argmax(ap))
        for ax, x in ((axes[0], ep[best]), (axes[1], hours[best])):
            ax.plot(x, ap[best], "o", ms=8, color=color, mec="white", mew=1.5, zorder=4)
            ax.annotate(dec(ap[best], 3), (x, ap[best]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=10)
        axes[2].plot(ep, [r["val/box_loss"] for r in rows], color=color, lw=2.2)
        axes[2].plot(ep, [r["train/box_loss"] for r in rows], color=color, lw=1.6, ls=(0, (4, 3)))
    titles = "mAP@0.5 theo epoch", "mAP@0.5 theo thời gian", "Box loss (nét đứt: huấn luyện)"
    for ax, title, label in zip(axes, titles, ("Epoch", "Giờ, mỗi mô hình một GPU T4", "Epoch")):
        ax.set_title(title, fontsize=12.5)
        ax.set_xlabel(label)
        ax.grid(axis="y", color=GRID)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.yaxis.set_major_formatter(lambda x, _: dec(x, 1))
    for ax in axes[:2]:
        ax.set_ylim(None, 0.88)
    axes[1].xaxis.set_major_formatter(lambda x, _: dec(x, 1).replace(",0", ""))
    axes[0].legend(frameon=False, loc="lower right")
    fig.tight_layout()
    finish(fig, out / "gpu_curves.png")


def candidates(rows: list[dict], out: Path) -> None:
    """rows: [{name, note, closeup, board, chosen}], mAP@0.5 của các phương án trên cùng tập kiểm tra."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 0.72 * len(rows) + 1.3), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, key, title in zip(axes, ("closeup", "board"), ("Ảnh cận cảnh", "Ảnh cả bo mạch")):
        v = [r[key] for r in rows]
        low = min(v) - 0.03
        ax.hlines(y, low, v, color=GRID, lw=3)
        for yy, x, r in zip(y, v, rows):
            ax.plot(x, yy, "o", ms=12, color=MAIN if r.get("chosen") else PALE, mec=MAIN, mew=1.4)
            ax.text(x + 0.0035, yy, dec(x, 3), va="center", fontweight="semibold" if r.get("chosen") else "normal")
        ax.set_yticks(y, [f"{r['name']}\n{r['note']}" for r in rows], fontsize=10)
        ax.set_xlim(low, max(v) + 0.02)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(f"mAP@0.5, {title.lower()}", fontsize=13)
    fig.tight_layout()
    finish(fig, out / "candidates.png")


def per_class(metrics: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.4), gridspec_kw={"width_ratios": [1, 1], "wspace": 0.38})
    for ax, key, title in zip(axes, ("closeup", "board"), ("Ảnh cận cảnh", "Ảnh cả bo mạch")):
        m = metrics[key]
        names = sorted(m["classes"], key=lambda k: m["classes"][k]["ap50"])
        y = np.arange(len(names))
        lo, hi = ([m["classes"][k][a] for k in names] for a in ("ap50_95", "ap50"))
        ax.hlines(y, lo, hi, color="#d0d0d0", lw=3)
        ax.plot(hi, y, "o", color=MAIN, ms=10, label="AP@0.5")
        ax.plot(lo, y, "o", color=SECOND, ms=10, label="AP@0.5:0.95")
        for i in y:
            ax.text(hi[i] + 0.025, i, dec(hi[i]), va="center")
            ax.text(lo[i] - 0.025, i, dec(lo[i]), va="center", ha="right")
        ax.set_yticks(y, [NAMES[CLASSES.index(k)] for k in names], fontsize=9.5)
        ax.set_xlim(0, 1.1)
        ax.set_ylim(-0.6, len(names) - 0.4)
        ax.grid(axis="x", color=GRID)
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(f"{title}: {vn(m['images'])} ảnh, {vn(m['defects'])} lỗi", pad=12)
    axes[0].legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    finish(fig, out / "ap_per_class.png")


def pr_curves(metrics: dict, out: Path) -> None:
    m = metrics["closeup"]
    names = sorted(m["pr"], key=lambda k: -m["classes"][k]["ap50"])
    fig, axes = plt.subplots(2, 5, figsize=(16, 6.2), sharex=True, sharey=True)
    x = np.linspace(0, 1, len(next(iter(m["pr"].values()))))
    for ax, name in zip(axes.flat, names):
        for other in names:
            ax.plot(x, m["pr"][other], color="#dcdcdc", lw=1)
        ax.fill_between(x, m["pr"][name], color=MAIN, alpha=0.14, lw=0)
        ax.plot(x, m["pr"][name], color=MAIN, lw=2.4)
        ax.set_title(CLASSES_VI[CLASSES.index(name)], fontsize=12)
        ax.text(0.05, 0.07, f"AP {dec(m['classes'][name]['ap50'])}", fontsize=13, fontweight="semibold")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.tick_params(length=0)
        ax.grid(color=GRID)
    for ax in axes.flat[len(names):]:
        ax.axis("off")
    fig.supxlabel("Recall (tỉ lệ lỗi tìm được)", fontsize=11, color=MUTED)
    fig.supylabel("Precision (tỉ lệ cảnh báo đúng)", fontsize=11, color=MUTED, x=0.005)
    fig.tight_layout(rect=(0.018, 0, 1, 1))
    finish(fig, out / "pr_curves.png")


def threshold(metrics: dict, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4), sharey=True)
    for ax, key, title in zip(axes, ("closeup", "board"), ("Ảnh cận cảnh", "Ảnh cả bo mạch")):
        m = metrics[key]
        c = {k: np.array([np.nan if v is None else v for v in vs], float) for k, vs in m["curve"].items()}
        at = int(np.abs(c["conf"] - m["conf"]).argmin())
        lines = ("precision", "Precision", SECOND, "-"), ("recall", "Recall", MAIN, "-"), ("f1", "F1", MUTED, (0, (4, 3)))
        for k, name, color, ls in lines:
            ax.plot(c["conf"], c[k], color=color, lw=2.4, ls=ls, label=name)
            ax.plot(c["conf"][at], c[k][at], "o", color=color, ms=8, mec="white", mew=1.5)
        ax.axvline(m["conf"], color=INK, lw=1)
        ax.text(m["conf"] + 0.012, 0.03, f"Ngưỡng chọn {dec(m['conf'], 3).rstrip('0')}", fontsize=10.5)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel("Ngưỡng tin cậy")
        ax.set_ylim(0, 1.02)
        ax.grid(axis="y", color=GRID)
        ax.tick_params(length=0)
    axes[0].legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 0.1))
    fig.tight_layout()
    finish(fig, out / "threshold_curves.png")


def confusion_figure(metrics: dict, out: Path) -> None:
    m = metrics["closeup"]
    used = [i for i, c in enumerate(CLASSES) if c in m["classes"]]
    rows = np.array(m["confusion"], float)[used][:, used + [len(CLASSES)]]
    share = rows / rows.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(share, cmap=SEQ, vmin=0, vmax=1)
    for (i, j), v in np.ndenumerate(share):
        if v >= 0.005:
            ax.text(j, i, f"{v * 100:.0f}%", ha="center", va="center", fontsize=9.5, color="white" if v > 0.45 else INK)
    ax.set_xticks(range(len(used) + 1), [CLASSES_VI[i] for i in used] + ["Bỏ sót"], rotation=40, ha="right")
    ax.set_yticks(range(len(used)), [CLASSES_VI[i] for i in used])
    ax.set_xlabel("Mô hình dự đoán")
    ax.set_ylabel("Nhãn thật")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(f"Ma trận nhầm lẫn, ngưỡng tin cậy {dec(m['conf'], 3).rstrip('0')}", pad=14)
    finish(fig, out / "confusion_matrix.png")


def predictions(data: Path, out: Path, det: Detector, n: int = 6) -> None:
    rng = np.random.default_rng(11)
    files = sorted((data / "test/images").glob("ds_*.jpg"))
    fig, axes = plt.subplots(2, n, figsize=(3 * n, 6.4))
    for c, i in enumerate(rng.choice(len(files), n, replace=False)):
        im, truth = sample(data / "test", files[i].stem)
        show(axes[0, c], im, [(CLASSES_VI[int(t[0])], t[1:]) for t in truth])
        show(axes[1, c], im, [(f"{CLASSES_VI[d['class_id']]} {dec(d['score'])}", d["box"]) for d in det(im)])
    axes[0, 0].set_ylabel("Nhãn thật", fontsize=14)
    axes[1, 0].set_ylabel("Mô hình", fontsize=14)
    fig.tight_layout()
    finish(fig, out / "predictions_closeup.jpg")


def boards(data: Path, out: Path, det: Detector, stems=("12_open_circuit_05", "08_mouse_bite_03")) -> None:
    fig, axes = plt.subplots(len(stems), 2, figsize=(14, 7.3 * len(stems)), squeeze=False)
    for r, stem in enumerate(stems):
        im, truth = sample(data / "boards/test", stem)
        dets = det(im, mode="board")
        for ax, title, items in zip(axes[r], ("Nhãn thật", "Mô hình"), (
            [(CLASSES_VI[int(t[0])], t[1:]) for t in truth],
            [(f"{CLASSES_VI[d['class_id']]} {dec(d['score'])}", d["box"]) for d in dets],
        )):
            show(ax, im, items, size=9.5, pad=3)
            ax.set_title(f"{title}: {len(items)} lỗi", fontsize=14)
    fig.tight_layout()
    finish(fig, out / "predictions_board.jpg")


def failures(data: Path, out: Path, det: Detector, n: int = 6, scan: int = 420) -> None:
    """Các ca sai điển hình trên ảnh test: hàng trên bỏ sót, hàng dưới báo nhầm."""
    rng = np.random.default_rng(4)
    files = sorted((data / "test/images").glob("ds_*.jpg"))
    missed, false = [], []
    for i in rng.choice(len(files), min(scan, len(files)), replace=False):
        im, truth = sample(data / "test", files[i].stem)
        dets = det(im)
        boxes = np.array([d["box"] for d in dets]).reshape(-1, 4)
        iou = iou_matrix(truth[:, 1:], boxes) if len(dets) else np.zeros((len(truth), 0))
        lost = [t for t, row in zip(truth, iou) if not len(row) or row.max() < 0.3]
        wrong = [d for k, d in enumerate(dets) if not len(truth) or iou[:, k].max() < 0.1]
        if lost and len(truth) <= 3 and len(missed) < n:
            missed.append((im, [(CLASSES_VI[int(t[0])], t[1:]) for t in lost]))
        elif wrong and len(false) < n:
            false.append((im, [(f"{CLASSES_VI[d['class_id']]} {dec(d['score'])}", d["box"]) for d in wrong]))
        if len(missed) >= n and len(false) >= n:
            break
    fig, axes = plt.subplots(2, n, figsize=(3 * n, 6.4))
    for row, items, color in ((axes[0], missed, "#ffffff"), (axes[1], false, "#ff7a68")):
        for ax in row:
            bare(ax)
        for ax, (im, marks) in zip(row, items):
            show(ax, im, marks, color=color)
    axes[0, 0].set_ylabel("Bỏ sót", fontsize=14)
    axes[1, 0].set_ylabel("Báo nhầm", fontsize=14)
    fig.tight_layout()
    finish(fig, out / "failures.jpg")


def recall_sizes(metrics: dict, out: Path) -> None:
    """Lỗi càng nhỏ càng dễ bị bỏ sót."""
    rows = metrics["closeup"]["sizes"]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    y = np.arange(len(rows))[::-1]
    share = [r["found"] / max(r["n"], 1) for r in rows]
    label = lambda a, b: f"Dưới {b} px" if not a else f"{a} đến {b} px" if b else f"Trên {a} px"
    names = [label(r["from"], r["to"]) for r in rows]
    ax.barh(y, 1, color="#eef2ee", height=0.6)
    ax.barh(y, share, color=MAIN, height=0.6)
    for yy, s, r in zip(y, share, rows):
        ax.text(s - 0.012, yy, f"{s:.0%}", va="center", ha="right", color="white", fontweight="semibold")
        ax.text(1.012, yy, f"{vn(r['found'])} trên {vn(r['n'])} lỗi", va="center", color=MUTED, fontsize=10)
    ax.set_yticks(y, names)
    ax.set_xlim(0, 1.2)
    ax.set_xticks([])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Tỉ lệ lỗi tìm được theo kích thước lỗi, ảnh cận cảnh 226×226", pad=10, fontsize=13)
    finish(fig, out / "recall_by_size.png")


def board_map(raw: Path, out: Path) -> None:
    """Mười mẫu bo của HRIPCB và chỗ có lỗi trên từng mẫu, màu viền cho biết bo dùng để làm gì."""
    from .prepare import TEST_BOARDS, VAL_BOARDS

    files = {source_stem(f.name): f for f in sorted(upright_images(sorted((raw / "HRIPCB").glob("*/images/*.jpg"))))}  # mỗi ảnh gốc một lần
    boards: dict[str, list] = {}
    for path in files.values():
        boards.setdefault(path.name[:2], []).append(path)
    role = lambda k: ("Kiểm tra", SECOND) if k in TEST_BOARDS else ("Validation", "#2f6db5") if k in VAL_BOARDS else ("Huấn luyện", MAIN)
    order = sorted(boards, key=lambda k: (["Huấn luyện", "Validation", "Kiểm tra"].index(role(k)[0]), k))
    fig, axes = plt.subplots(2, 5, figsize=(16, 7))
    for ax, key in zip(axes.flat, order):
        im = Image.open(boards[key][0]).convert("RGB")
        spots = [
            parse_yolo((p.parents[1] / "labels" / f"{p.stem}.txt").read_text(encoding="utf-8")) for p in boards[key]
        ]
        pts = np.concatenate([s[:, 1:3] for s in spots if len(s)])
        ax.imshow(np.asarray(im) * 0.55 / 255)
        ax.plot(pts[:, 0] * im.width, pts[:, 1] * im.height, "o", ms=3.4, color=YELLOW, mec="#07301f", mew=0.4, alpha=0.95)
        name, color = role(key)
        bare(ax)
        ax.set_aspect("auto")
        ax.spines[:].set(visible=True, color=color, linewidth=3)
        ax.set_title(f"Bo {key}: {name}", fontsize=12, color=color)
        ax.set_xlabel(f"{len(boards[key])} ảnh, {vn(len(pts))} lỗi", fontsize=10)
    fig.tight_layout(h_pad=1.6)
    finish(fig, out / "board_map.jpg")


def progress(history: list[dict], out: Path) -> None:
    """history: [{name, closeup, board}], mAP@0.5 trên cùng một tập test."""
    fig, axes = plt.subplots(1, 2, figsize=(15, 0.62 * len(history) + 1.3), sharey=True)
    y = np.arange(len(history))[::-1]
    for ax, key, title in zip(axes, ("closeup", "board"), ("Ảnh cận cảnh", "Ảnh cả bo mạch")):
        v = [h[key] for h in history]
        ax.barh(y, v, color=[MAIN if i == len(v) - 1 else PALE for i in range(len(v))], height=0.62)
        for yy, x in zip(y, v):
            ax.text(x + 0.012, yy, dec(x, 3), va="center", fontweight="semibold" if yy == 0 else "normal")
        ax.set_yticks(y, [h["name"] for h in history])
        ax.set_xlim(0, 1.08)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_title(f"mAP@0.5, {title.lower()}", fontsize=13)
    fig.tight_layout()
    finish(fig, out / "progress.png")


def run(data: Path, raw: Path, docs: Path, runs: list[Path], only: str | None = None) -> None:
    out = docs / "images"
    out.mkdir(parents=True, exist_ok=True)
    composition(data, out), gallery(data, out), sizes(data, out), wrong_names(data, out)
    if (raw / "HRIPCB").exists():
        rotated_labels(raw, out)
        board_map(raw, out)
    if only == "data":
        return
    det, metrics = Detector(), json.loads((docs / "metrics.json").read_text())
    sliding_window(data, out, det), four_views(data, out, det)
    per_class(metrics, out), recall_sizes(metrics, out), pr_curves(metrics, out), threshold(metrics, out), confusion_figure(metrics, out)
    predictions(data, out, det), boards(data, out, det), failures(data, out, det)
    if runs:
        curves(runs, out)
    if (docs / "gpu").exists():
        gpu_curves(docs / "gpu", out)
    if (docs / "candidates.json").exists():
        candidates(json.loads((docs / "candidates.json").read_text(encoding="utf-8")), out)
    if (docs / "history.json").exists():
        progress(json.loads((docs / "history.json").read_text(encoding="utf-8")), out)
