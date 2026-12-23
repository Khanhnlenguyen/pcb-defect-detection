"""Kiểm tra mô hình đi kèm chạy được và tìm đúng lỗi trên ảnh mẫu của web."""

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from pcbdefect.boxes import iou_matrix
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
