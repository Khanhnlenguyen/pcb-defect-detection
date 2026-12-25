"""Kiểm tra mô hình đi kèm chạy được và tìm đúng lỗi trên ảnh mẫu của web."""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pcbdefect.boxes import iou_matrix
from pcbdefect.evaluate import plans
from pcbdefect.export import halve
from pcbdefect.infer import DEFAULT_MODEL, Detector

WEB = Path(__file__).parents[1] / "web"


@pytest.fixture(scope="module")
def detector():
    pytest.importorskip("onnxruntime")
    return Detector(DEFAULT_MODEL)


def test_model_finds_most_sample_defects(detector):
    found = total = 0
    for s in json.loads((WEB / "samples.json").read_text()):
        im = Image.open(WEB / "samples" / s["file"])
        truth = np.array(s["truth"])
        boxes = truth[:, 1:] * [im.width, im.height, im.width, im.height]
        dets = detector(im)
        total += len(truth)
        if dets:
            iou = iou_matrix(boxes, np.array([d["box"] for d in dets]))
            same = truth[:, :1] == np.array([[d["class_id"] for d in dets]])
            found += int(((iou > 0.4) & same).any(1).sum())
    assert found / total > 0.5


def test_config_matches_model(detector):
    config = json.loads(DEFAULT_MODEL.with_name("config.json").read_text())
    assert config["input"] == detector.side
    assert all(0.05 <= v <= 0.95 for part in ("conf", "conf_fast") for v in config[part].values())


def test_blank_image_has_no_defects(detector):
    assert detector(Image.new("RGB", (226, 226), "white")) == []


def test_large_image_is_tiled_and_boxes_stay_inside(detector):
    im = Image.open(next((WEB / "samples").glob("08_*.jpg"))).resize((1500, 1200))
    for d in detector(im, conf=0.1):
        x1, y1, x2, y2 = d["box"]
        assert 0 <= x1 < x2 <= 1500 and 0 <= y1 < y2 <= 1200


def test_cli_creates_output_folder(tmp_path, capsys):
    from pcbdefect.__main__ import main

    sample = DEFAULT_MODEL.parents[1] / "samples/ds_0375961.jpg"
    main(["detect", str(sample), "--out", str(tmp_path / "ket_qua")])
    assert (tmp_path / "ket_qua" / "ds_0375961_ket_qua.jpg").exists()
    assert json.loads(capsys.readouterr().out)["defects"]


def test_two_models_share_the_views(tmp_path):
    """Hai bản giống hệt nhau, mỗi bản nhìn hai lần, phải cho đúng kết quả của một mô hình nhìn bốn lần."""
    pytest.importorskip("onnxruntime")
    for name in ("pcb10.onnx", "pcb10_2.onnx"):
        shutil.copyfile(DEFAULT_MODEL, tmp_path / name)
    config = {"models": ["pcb10.onnx", "pcb10_2.onnx"], "conf": {"closeup": 0.25, "board": 0.25}}
    one = {"thorough": plans(1, True)["mô hình 1"]}
    for views, name in ((one, "a"), ({"thorough": plans(2, True)["phối hợp"]}, "b")):
        (tmp_path / "config.json").write_text(json.dumps({**config, "views": {"closeup": views}}))
        det = Detector(tmp_path / "pcb10.onnx")
        assert len(det.sessions) == 2
        one[name] = det(Image.open(WEB / "samples/ds_0375961.jpg"), mode="closeup")
    assert one["a"] and one["a"] == one["b"]


def test_half_precision_weights_keep_the_output(tmp_path):
    """Lưu trọng số 16 bit không được làm đổi kết quả."""
    pytest.importorskip("onnx")
    halve(DEFAULT_MODEL, tmp_path / "half.onnx")
    im = Image.open(WEB / "samples/ds_0375961.jpg")
    a, b = (Detector(p)(im, conf=0.25, mode="closeup") for p in (DEFAULT_MODEL, tmp_path / "half.onnx"))
    assert [d["class_id"] for d in a] == [d["class_id"] for d in b]
    assert np.allclose([d["box"] for d in a], [d["box"] for d in b], atol=1)


def test_current_model_is_replaced_only_with_evidence():
    from pcbdefect.evaluate import choose

    truth = np.array([[0, 0, 10, 10, 0]], float)
    right, wrong = np.array([[0, 0, 10, 10, 0.9, 0]], float), np.array([[50, 50, 60, 60, 0.9, 0]], float)
    old = [(right if i % 2 else wrong, truth) for i in range(40)]
    lucky = [(right, truth) if i == 0 else s for i, s in enumerate(old)]  # chỉ hơn ở đúng một ảnh
    assert choose({"mô hình 1": (0.51, lucky), "mô hình 2": (0.5, old)})[0] == "mô hình 2"
    assert choose({"mô hình 1": (1.0, [(right, truth)] * 40), "mô hình 2": (0.5, old)})[0] == "mô hình 1"
