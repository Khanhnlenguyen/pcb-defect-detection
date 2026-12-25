"""Xuất trọng số .pt sang ONNX và ghi config.json cho web.

    pcbdefect export a.pt b.pt --imgsz 416

Mô hình đầu tiên thành pcb10.onnx, các mô hình sau thành pcb10_2.onnx, pcb10_3.onnx...
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .infer import DEFAULT_MODEL

SIZES = {16: "n", 32: "s", 48: "m", 64: "l", 80: "x"}


def halve(source: Path, target: Path) -> None:
    """Lưu trọng số bằng số thực 16 bit: file nhẹ đi một nửa.

    Khi nạp, ONNX Runtime đổi lại thành 32 bit nên tốc độ không đổi.
    """
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    model = onnx.load(str(source))
    graph, casts = model.graph, []
    for t in list(graph.initializer):
        if t.data_type != TensorProto.FLOAT or np.prod(t.dims) < 256:
            continue
        small = numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float16), f"{t.name}_f16")
        casts.append(helper.make_node("Cast", [small.name], [t.name], to=TensorProto.FLOAT, name=f"{t.name}_cast"))
        graph.initializer.remove(t)
        graph.initializer.append(small)
    for node in reversed(casts):
        graph.node.insert(0, node)
    onnx.checker.check_model(model)
    onnx.save(model, str(target))


def main(weights: list[Path], imgsz: int, folder: Path = DEFAULT_MODEL.parent) -> None:
    from ultralytics import YOLO

    folder.mkdir(parents=True, exist_ok=True)
    names, files = [], []
    for i, w in enumerate(weights, 1):
        model = YOLO(w)
        names.append("YOLOv8" + SIZES.get(model.model.model[0].conv.out_channels, ""))
        files.append("pcb10.onnx" if i == 1 else f"pcb10_{i}.onnx")
        halve(Path(model.export(format="onnx", imgsz=imgsz, opset=17, simplify=True)), folder / files[-1])
    config = {"name": " + ".join(dict.fromkeys(names)), "input": imgsz}
    if len(files) > 1:
        config["models"] = files
    config |= {k: {"closeup": 0.25, "board": 0.25} for k in ("conf", "conf_fast")}
    (folder / "config.json").write_text(json.dumps(config, indent=1))
    print(f"Đã ghi {', '.join(files)} vào {folder}. Chạy tiếp: pcbdefect evaluate")
