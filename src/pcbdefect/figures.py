"""Vẽ các hình phân tích dữ liệu và kết quả dùng trong README.

    python -m pcbdefect.figures --data data/pcb10 --docs docs
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from PIL import Image

from .boxes import parse_yolo, yolo_to_xyxy
from .classes import CLASSES, CLASSES_VI

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
NAMES = [f"{v}\n{e}" for v, e in zip(CLASSES_VI, CLASSES)]
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#9cc6f5", BLUE, "#0b3a75"])

plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": MUTED,
    "text.color": INK, "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white", "axes.titleweight": "semibold",
    "axes.titlelocation": "left", "axes.titlesize": 14,
})


def vn(n: float) -> str:
    return f"{n:,.0f}".replace(",", ".")


def dec(x: float, k: int = 2) -> str:
    return f"{x:.{k}f}".replace(".", ",")


def load(data: Path, split: str, pattern: str = "*"):
    for f in sorted((data / split / "labels").glob(f"{pattern}.txt")):
        yield f.stem, parse_yolo(f.read_text())


def composition(data: Path, out: Path) -> None:
    n = {s: np.zeros(len(CLASSES)) for s in ("ds", "hri")}
    for split in ("train", "val", "test"):
        for stem, rows in load(data, split):
            np.add.at(n[stem.split("_")[0]], rows[:, 0].astype(int), 1)
    order = np.argsort(n["ds"] + n["hri"])
    fig, ax = plt.subplots(figsize=(9, 5.6))
    y = np.arange(len(CLASSES))
    ax.barh(y, n["ds"][order], color=BLUE, height=0.62, label="DsPCBSD+", edgecolor="white", linewidth=1.5)
    ax.barh(y, n["hri"][order], left=n["ds"][order], color=ORANGE, height=0.62, label="HRIPCB (đã cắt ô)", edgecolor="white", linewidth=1.5)
    for i, k in enumerate(order):
        ax.text(n["ds"][k] + n["hri"][k] + 50, i, vn(n["ds"][k] + n["hri"][k]), va="center", color=INK)
    ax.set_yticks(y, [NAMES[k] for k in order], fontsize=9.5)
    ax.set_xticks([])
    ax.spines[["bottom", "left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title("Số lỗi theo lớp trong bộ dữ liệu 10 lớp", pad=14)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(out / "class_distribution.png")
    plt.close(fig)


def gallery(data: Path, out: Path, per_class: int = 4) -> None:
    rng = np.random.default_rng(3)
    pool: dict[int, list] = {c: [] for c in range(len(CLASSES))}
    for stem, rows in load(data, "train"):
        cls = set(rows[:, 0].astype(int))
        for c in cls:
            r = rows[rows[:, 0] == c]
            if len(cls) == 1 and (0.03 < r[:, 3:].max(1)).any() and r[:, 3:].max() < 0.6:
                pool[c].append(stem)
    fig, axes = plt.subplots(per_class, len(CLASSES), figsize=(17, 7.6))
    for c in range(len(CLASSES)):
        for r, stem in enumerate(rng.choice(pool[c], per_class, replace=False)):
            ax = axes[r, c]
            im = Image.open(data / "train/images" / f"{stem}.jpg").convert("RGB")
            ax.imshow(im)
            for _, x1, y1, x2, y2 in yolo_to_xyxy(parse_yolo((data / "train/labels" / f"{stem}.txt").read_text()), *im.size):
                ax.add_patch(Rectangle((x1 - 3, y1 - 3), x2 - x1 + 6, y2 - y1 + 6, fill=False, ec="black", lw=3.2))
                ax.add_patch(Rectangle((x1 - 3, y1 - 3), x2 - x1 + 6, y2 - y1 + 6, fill=False, ec="#ffe100", lw=1.6))
            ax.set_xticks([]), ax.set_yticks([])
            ax.spines[:].set_visible(False)
            if r == 0:
                ax.set_title(NAMES[c].replace("_foreign", "\nforeign"), fontsize=9.5, loc="center", va="bottom")
    fig.subplots_adjust(wspace=0.04, hspace=0.04)
    fig.savefig(out / "class_gallery.jpg", pil_kwargs={"quality": 88})
    plt.close(fig)


def sizes(data: Path, out: Path) -> None:
    px: list[list[float]] = [[] for _ in CLASSES]
    for split in ("train", "val", "test"):
        for stem, rows in load(data, split):
            for r in rows:
                px[int(r[0])].append(float(np.sqrt(r[3] * r[4]) * 226))
    order = np.argsort([np.median(p) for p in px])
    fig, ax = plt.subplots(figsize=(9, 5.6))
    for i, k in enumerate(order):
        lo, q1, md, q3, hi = np.percentile(px[k], [5, 25, 50, 75, 95])
        ax.plot([lo, hi], [i, i], color="#b9d5f6", lw=3, solid_capstyle="round")
        ax.plot([q1, q3], [i, i], color=BLUE, lw=9, solid_capstyle="round")
        ax.plot(md, i, "o", color="white", ms=6, mec=INK, mew=1.4, zorder=3)
        ax.text(hi + 3, i, f"{md:.0f} px", va="center", color=INK)
    ax.set_yticks(range(len(order)), [NAMES[k] for k in order], fontsize=9.5)
    ax.set_xlim(0, None)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("Cạnh trung bình của box (pixel, trên ô 226×226). Thanh đậm: 50% giữa. Thanh nhạt: 90% giữa. Số ghi: trung vị.")
    ax.set_title("Kích thước lỗi theo lớp", pad=14)
    fig.savefig(out / "defect_sizes.png")
    plt.close(fig)


def curves(runs: list[Path], out: Path) -> None:
    rows, cuts = [], []
    for run in runs:
        part = [{k.strip(): float(v) for k, v in r.items()} for r in csv.DictReader(open(run / "results.csv"))]
        for r in part:
            r["epoch"] += len(rows) and cuts[-1]
        rows += part
        cuts.append(len(rows))
    ep = [r["epoch"] for r in rows]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    for ax, key, title in zip(axes, ("box_loss", "cls_loss", "dfl_loss"), ("Box loss", "Class loss", "DFL loss")):
        for part, color in (("train", BLUE), ("val", ORANGE)):
            ax.plot(ep, [r[f"{part}/{key}"] for r in rows], color=color, lw=2, label=part)
        ax.set_title(title, fontsize=12)
    axes[0].legend(frameon=False)
    for key, color, lab in (("metrics/mAP50(B)", BLUE, "mAP@0.5"), ("metrics/mAP50-95(B)", ORANGE, "mAP@0.5:0.95")):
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
    fig.savefig(out / "training_curves.png")
    plt.close(fig)


def per_class(metrics: dict, out: Path) -> None:
    m = metrics["closeup"]
    names = sorted(m["classes"], key=lambda k: m["classes"][k]["ap50"])
    fig, ax = plt.subplots(figsize=(9, 5.2))
    y = np.arange(len(names))
    lo = [m["classes"][k]["ap50_95"] for k in names]
    hi = [m["classes"][k]["ap50"] for k in names]
    ax.hlines(y, lo, hi, color="#d0d0d0", lw=3)
    ax.plot(hi, y, "o", color=BLUE, ms=10, label="AP@0.5")
    ax.plot(lo, y, "o", color=ORANGE, ms=10, label="AP@0.5:0.95")
    for i in range(len(names)):
        ax.text(hi[i] + 0.02, i, dec(hi[i]), va="center")
        ax.text(lo[i] - 0.02, i, dec(lo[i]), va="center", ha="right")
    ax.set_yticks(y, [NAMES[CLASSES.index(k)] for k in names], fontsize=9.5)
    ax.set_xlim(0, 1.08)
    ax.grid(axis="x", color=GRID)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    ax.set_title(f"AP từng lớp trên {vn(m['images'])} ảnh test DsPCBSD+", pad=14)
    fig.savefig(out / "ap_per_class.png")
    plt.close(fig)


def confusion_figure(metrics: dict, out: Path) -> None:
    m = metrics["closeup"]
    used = [i for i, c in enumerate(CLASSES) if c in m["classes"]]
    a = np.array(m["confusion"], float)
    rows = a[used][:, used + [len(CLASSES)]]
    share = rows / rows.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.imshow(share, cmap=SEQ, vmin=0, vmax=1)
    for i in range(share.shape[0]):
        for j in range(share.shape[1]):
            if share[i, j] >= 0.005:
                ax.text(j, i, f"{share[i, j] * 100:.0f}%", ha="center", va="center", fontsize=9.5, color="white" if share[i, j] > 0.45 else INK)
    ax.set_xticks(range(len(used) + 1), [CLASSES_VI[i] for i in used] + ["Bỏ sót"], rotation=40, ha="right")
    ax.set_yticks(range(len(used)), [CLASSES_VI[i] for i in used])
    ax.set_xlabel("Mô hình dự đoán")
    ax.set_ylabel("Nhãn thật")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    ax.set_title(f"Ma trận nhầm lẫn, ngưỡng tin cậy {dec(m['conf'])}", pad=14)
    fig.savefig(out / "confusion_matrix.png")
    plt.close(fig)


def predictions(data: Path, out: Path, n: int = 5) -> None:
    from .infer import Detector

    det, rng = Detector(), np.random.default_rng(11)
    files = sorted((data / "test/images").glob("ds_*.jpg"))
    picks = [files[i] for i in rng.choice(len(files), n, replace=False)]
    fig, axes = plt.subplots(2, n, figsize=(3.1 * n, 6.5))
    for c, f in enumerate(picks):
        im = Image.open(f).convert("RGB")
        truth = yolo_to_xyxy(parse_yolo((data / "test/labels" / f"{f.stem}.txt").read_text()), *im.size)
        sets = [[(CLASSES_VI[int(t[0])], t[1:]) for t in truth],
                [(f"{CLASSES_VI[d['class_id']]} {dec(d['score'])}", d["box"]) for d in det(im)]]
        for r, items in enumerate(sets):
            ax = axes[r, c]
            ax.imshow(im)
            for text, (x1, y1, x2, y2) in items:
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#ffe100", lw=1.8))
                ax.text(x1, max(y1 - 3, 10), text, fontsize=8, color=INK, va="bottom", bbox=dict(fc="#ffe100", ec="none", pad=1.2))
            ax.set_xticks([]), ax.set_yticks([])
            ax.spines[:].set_visible(False)
    axes[0, 0].set_ylabel("Nhãn thật", fontsize=13)
    axes[1, 0].set_ylabel("Mô hình", fontsize=13)
    fig.tight_layout()
    fig.savefig(out / "predictions_closeup.jpg", pil_kwargs={"quality": 88})
    plt.close(fig)


def board_example(data: Path, out: Path, stem: str = "12_open_circuit_05") -> None:
    from .infer import Detector

    im = Image.open(data / "hripcb_full/images" / f"{stem}.jpg").convert("RGB")
    truth = yolo_to_xyxy(parse_yolo((data / "hripcb_full/labels" / f"{stem}.txt").read_text()), *im.size)
    fig, axes = plt.subplots(1, 2, figsize=(14, 7.2))
    sets = ([(CLASSES_VI[int(t[0])], t[1:]) for t in truth],
            [(f"{CLASSES_VI[d['class_id']]} {dec(d['score'])}", d["box"]) for d in Detector()(im)])
    for ax, title, items in zip(axes, ("Nhãn thật", "Mô hình"), sets):
        ax.imshow(im)
        for text, (x1, y1, x2, y2) in items:
            ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="#ffe100", lw=2))
            ax.text(x1, y1 - 4, text, fontsize=9, color=INK, va="bottom", bbox=dict(fc="#ffe100", ec="none", pad=1.2))
        ax.set_title(f"{title}: {len(items)} lỗi", fontsize=13)
        ax.set_xticks([]), ax.set_yticks([])
        ax.spines[:].set_visible(False)
    fig.tight_layout()
    fig.savefig(out / "predictions_board.jpg", pil_kwargs={"quality": 88})
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=Path("data/pcb10"))
    p.add_argument("--docs", type=Path, default=Path("docs"))
    p.add_argument("--run", type=Path, nargs="+", help="các thư mục kết quả huấn luyện, theo thứ tự",
                   default=[Path("runs/detect/runs/pcb10_yolov8n")])
    p.add_argument("--only-data", action="store_true", help="chỉ vẽ hình phân tích dữ liệu")
    a = p.parse_args()
    a.docs.mkdir(exist_ok=True)
    composition(a.data, a.docs), gallery(a.data, a.docs), sizes(a.data, a.docs)
    if not a.only_data:
        metrics = json.loads((a.docs / "metrics.json").read_text())
        curves(a.run, a.docs), per_class(metrics, a.docs), confusion_figure(metrics, a.docs), predictions(a.data, a.docs)
        board_example(a.data, a.docs)
