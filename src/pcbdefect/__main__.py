"""Dòng lệnh: pcbdefect <lệnh> ...  hoặc  python -m pcbdefect <lệnh> ..."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    for stream in (sys.stdout, sys.stderr):  # Windows ghi ra file bằng bảng mã không có tiếng Việt
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="pcbdefect", description="Nhận dạng lỗi trên ảnh bo mạch in")
    sub = p.add_subparsers(dest="command", required=True, metavar="lệnh")

    d = sub.add_parser("detect", help="tìm lỗi trong một hoặc nhiều ảnh")
    d.add_argument("images", type=Path, nargs="+")
    d.add_argument("--model", type=Path)
    d.add_argument("--conf", type=float, help="ngưỡng tin cậy; mặc định lấy ngưỡng chọn trên validation")
    d.add_argument("--mode", choices=["auto", "closeup", "board"], default="auto")
    d.add_argument("--fast", action="store_true", help="quét một lần thay vì 4 lần")
    d.add_argument("--out", type=Path, help="file ảnh kết quả, hoặc thư mục nếu có nhiều ảnh")

    s = sub.add_parser("prepare", help="tạo bộ dữ liệu 10 lớp từ DSPCBSD/ và HRIPCB/")
    s.add_argument("--raw", type=Path, default=Path("."))
    s.add_argument("--out", type=Path, default=Path("data/pcb10"))
    s.add_argument("--board-crops", type=int, default=6, help="số ô cắt quanh lỗi trên mỗi ảnh train HRIPCB")

    sub.add_parser("train", help="huấn luyện YOLOv8 (xem pcbdefect train --help)", add_help=False)

    x = sub.add_parser("export", help="xuất trọng số .pt sang ONNX và đưa vào web/")
    x.add_argument("weights", type=Path)
    x.add_argument("--imgsz", type=int, default=416)

    e = sub.add_parser("evaluate", help="chọn ngưỡng trên validation và đo trên test")
    e.add_argument("--data", type=Path, default=Path("data/pcb10"))
    e.add_argument("--model", type=Path)
    e.add_argument("--out", type=Path, default=Path("docs/metrics.json"))

    f = sub.add_parser("figures", help="vẽ các hình trong docs/images")
    f.add_argument("--data", type=Path, default=Path("data/pcb10"))
    f.add_argument("--raw", type=Path, default=Path("."))
    f.add_argument("--docs", type=Path, default=Path("docs"))
    f.add_argument("--runs", type=Path, nargs="*", default=[], help="các thư mục kết quả huấn luyện, theo thứ tự")

    w = sub.add_parser("webassets", help="tạo ảnh mẫu và số liệu cho web/")
    w.add_argument("--data", type=Path, default=Path("data/pcb10"))
    w.add_argument("--web", type=Path, default=Path("web"))
    w.add_argument("--metrics", type=Path, default=Path("docs/metrics.json"))

    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["train"]:
        from .train import main as train

        return train(argv[1:])
    a = p.parse_args(argv)
    if a.command == "detect":
        from PIL import Image

        from .infer import DEFAULT_MODEL, Detector, draw

        detector, report = Detector(a.model or DEFAULT_MODEL), []
        for path in a.images:
            im = Image.open(path)
            dets = detector(im, conf=a.conf, mode=a.mode, thorough=not a.fast)
            report.append({"image": str(path), "defects": dets})
            if a.out:
                many = len(a.images) > 1 or not a.out.suffix  # không có đuôi file thì là thư mục
                target = a.out / f"{path.stem}_ket_qua.jpg" if many else a.out
                target.parent.mkdir(parents=True, exist_ok=True)
                draw(im, dets).save(target)
        print(json.dumps(report if len(report) > 1 else report[0], indent=2, ensure_ascii=False))
    elif a.command == "prepare":
        from .prepare import prepare

        print(json.dumps(prepare(a.raw, a.out, board_crops=a.board_crops), indent=2, ensure_ascii=False))
    elif a.command == "export":
        from ultralytics import YOLO

        from .infer import DEFAULT_MODEL

        model = YOLO(a.weights)
        size = {16: "n", 32: "s", 48: "m", 64: "l", 80: "x"}.get(model.model.model[0].conv.out_channels, "")
        shutil.copyfile(model.export(format="onnx", imgsz=a.imgsz, opset=17, simplify=True), DEFAULT_MODEL)
        config = DEFAULT_MODEL.with_name("config.json")
        old = json.loads(config.read_text()) if config.exists() else {}
        config.write_text(json.dumps({**old, "name": f"YOLOv8{size}", "input": a.imgsz}, indent=1))
        print(f"Đã ghi {DEFAULT_MODEL}. Chạy tiếp: pcbdefect evaluate")
    elif a.command == "evaluate":
        from .evaluate import run
        from .infer import DEFAULT_MODEL

        run(a.data, a.model or DEFAULT_MODEL, a.out)
    elif a.command == "figures":
        from .figures import run as run_figures

        run_figures(a.data, a.raw, a.docs, a.runs)
    elif a.command == "webassets":
        from .webassets import main as build

        build(a.data, a.web, a.metrics)


if __name__ == "__main__":
    main()
