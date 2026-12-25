import json

import numpy as np
import pytest
from PIL import Image
from tiny_raw import make

from pcbdefect.boxes import crop_labels, fuse_views, nms, parse_yolo, tile_starts, yolo_to_xyxy
from pcbdefect.classes import CLASSES, CLASSES_VI, DSPCBSD_TO_UNIFIED, HRIPCB_TO_UNIFIED
from pcbdefect.metrics import average_precision, confusion, evaluate
from pcbdefect.prepare import board_split, is_val, prepare, rot90, source_stem, upright_images


def test_class_tables_agree_by_name():
    hripcb = ["missing_hole", "mouse_bite", "open_circuit", "short", "spur", "spurious_copper"]
    assert [CLASSES[HRIPCB_TO_UNIFIED[i]] for i in range(6)] == hripcb
    assert sorted(DSPCBSD_TO_UNIFIED) == list(range(9))
    assert len(CLASSES) == len(CLASSES_VI) == 10


def test_source_stem_groups_roboflow_copies():
    a = source_stem("04_short_09_jpg.rf.08e8e6.jpg")
    assert a == source_stem("04_short_09_jpg.rf.8891b9.jpg") == "04_short_09"


def test_copies_of_one_board_stay_in_one_split():
    assert {board_split(f"08_spur_{i:02d}") for i in range(20)} == {"test"}
    assert board_split("06_short_01") == "val"
    assert board_split("01_short_01") == "train"


def test_val_split_is_stable_and_near_ten_percent():
    picks = [is_val(f"img_{i}") for i in range(5000)]
    assert picks == [is_val(f"img_{i}") for i in range(5000)]
    assert 0.08 < np.mean(picks) < 0.12


@pytest.mark.parametrize("length,tile", [(640, 226), (226, 226), (100, 226), (500, 226)])
def test_tiles_cover_everything(length, tile):
    seen = np.zeros(length, bool)
    for s in tile_starts(length, tile):
        assert s >= 0
        seen[s : s + tile] = True
    assert seen.all()


def test_crop_labels_drops_hidden_boxes_and_rescales():
    px = np.array([[3, 10, 10, 30, 30], [4, 95, 95, 195, 195]], float)
    out = crop_labels(px, 0, 0, 100)
    assert out.shape == (1, 5)
    assert out[0] == pytest.approx([3, 0.2, 0.2, 0.2, 0.2])


def test_yolo_round_trip():
    r = yolo_to_xyxy(parse_yolo("8 0.5 0.5 1.0 0.1\n"), 200, 100)
    assert r[0] == pytest.approx([8, 0, 45, 200, 55])


def test_nms_is_per_class():
    b = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [0, 0, 10, 10]], float)
    keep = nms(b, np.array([0.9, 0.8, 0.7]), np.array([0, 0, 1]), 0.5)
    assert list(keep) == [0, 2]


def test_perfect_and_empty_predictions():
    truth = np.array([[0, 0, 10, 10, 1]], float)
    good = np.array([[0, 0, 10, 10, 0.9, 1]], float)
    r = evaluate([(good, truth)], 2)["classes"][1]
    assert (r["ap50"], r["ap50_95"], r["precision"], r["recall"]) == (1, 1, 1, 1)
    r = evaluate([(np.zeros((0, 6)), truth)], 2)["classes"][1]
    assert r["ap50"] == 0 and r["recall"] == 0


def test_duplicate_detection_counts_as_false_positive():
    truth = np.array([[0, 0, 10, 10, 0]], float)
    pred = np.array([[0, 0, 10, 10, 0.9, 0], [0, 0, 10, 10, 0.8, 0]], float)
    assert evaluate([(pred, truth)], 1)["classes"][0]["precision"] == 0.5
    m = confusion([(pred, truth)], 1)
    assert m.tolist() == [[1, 0], [1, 0]]


def test_average_precision_matches_hand_value():
    ap = average_precision(np.array([True, False, True]), np.array([0.9, 0.8, 0.7]), 2)
    assert ap == pytest.approx((51 * 1 + 50 * 2 / 3) / 101)


def test_rot90_moves_label_with_pixels():
    a = np.zeros((100, 100, 3), np.uint8)
    a[10:20, 60:90] = 255
    for k in range(4):
        im, rows = rot90(Image.fromarray(a), np.array([[2, 0.75, 0.15, 0.3, 0.1]]), k)
        _, x1, y1, x2, y2 = yolo_to_xyxy(rows, 100, 100)[0].round().astype(int)
        b = np.asarray(im)
        assert b[y1:y2, x1:x2].min() == 255 and b.sum() == a.sum()


def test_rotated_board_copies_are_dropped(tmp_path):
    rng = np.random.default_rng(0)
    board = Image.fromarray((rng.random((20, 20)) * 255).astype(np.uint8)).resize((320, 320), Image.NEAREST)
    paths = []
    for i in range(6):
        a = np.asarray(board).copy()
        a[40 * i : 40 * i + 6, 50:56] = 0
        for angle in (0, 5 + i):
            p = tmp_path / f"01_short_{i}_{angle}.png"
            Image.fromarray(a).rotate(angle, fillcolor=128).save(p)
            paths.append(p)
    assert upright_images(paths) == {p for p in paths if p.stem.endswith("_0")}


def test_fuse_views_averages_boxes_and_lowers_lonely_scores():
    box = lambda x: np.array([[x, 0, x + 10, 10]], float)
    one, none = np.array([0.8]), (np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))
    _, s, _ = fuse_views([(box(0), one, np.array([2]))] * 4)
    assert s == pytest.approx([0.8])
    _, s, _ = fuse_views([(box(0), one, np.array([2])), none, none, none])
    assert s == pytest.approx([0.2])
    b, s, _ = fuse_views([(box(0), np.array([0.6]), np.array([2])), (box(2), np.array([0.2]), np.array([2]))])
    assert b[0, 0] == pytest.approx(0.5) and s == pytest.approx([0.4])


def test_threshold_curve_trades_precision_for_recall():
    truth = np.array([[0, 0, 10, 10, 0], [50, 50, 60, 60, 0]], float)
    pred = np.array([[0, 0, 10, 10, 0.9, 0], [50, 50, 60, 60, 0.4, 0], [80, 80, 90, 90, 0.3, 0]], float)
    c = evaluate([(pred, truth)], 1)["curve"]
    low, high = np.abs(c["conf"] - 0.2).argmin(), np.abs(c["conf"] - 0.6).argmin()
    assert (c["precision"][low], c["recall"][low]) == pytest.approx((2 / 3, 1))
    assert (c["precision"][high], c["recall"][high]) == pytest.approx((1, 0.5))


def test_prepare_builds_all_splits(tmp_path):
    make(tmp_path)
    stats = prepare(tmp_path, tmp_path / "out")
    assert {"train/ds", "train/hri", "val/ds", "val/hri", "test/ds", "test/hri"} == set(stats["images"])
    assert json.loads((tmp_path / "out/stats.json").read_text(encoding="utf-8")) == stats
    for split in ("train", "val", "test"):
        images = {p.stem for p in (tmp_path / "out" / split / "images").iterdir()}
        labels = {p.stem for p in (tmp_path / "out" / split / "labels").iterdir()}
        assert images and images == labels
    assert {p.stem[:2] for p in (tmp_path / "out/boards/test/images").iterdir()} == {"08"}


def test_recall_by_size_counts_only_correct_class():
    from pcbdefect.metrics import recall_by_size

    truth = np.array([[0, 0, 10, 10, 1], [50, 50, 80, 80, 2]], float)
    pred = np.array([[0, 0, 10, 10, 0.9, 1], [50, 50, 80, 80, 0.9, 3], [51, 50, 80, 80, 0.2, 2]], float)
    small, *_, big, _ = recall_by_size([(pred, truth)], conf=0.25)
    assert (small["n"], small["found"]) == (1, 1)
    assert (big["n"], big["found"]) == (1, 0)


def test_bootstrap_gain_needs_a_real_difference():
    from pcbdefect.metrics import bootstrap_gain

    truth = np.array([[0, 0, 10, 10, 0]], float)
    right, wrong = np.array([[0, 0, 10, 10, 0.9, 0]], float), np.array([[50, 50, 60, 60, 0.9, 0]], float)
    good = [(right, truth)] * 30
    bad = [(right if i % 2 else wrong, truth) for i in range(30)]
    low, high = bootstrap_gain(good, bad, 1, rounds=200)
    assert low > 0.1 and high < 0.9
    low, high = bootstrap_gain(bad, bad, 1, rounds=200)
    assert low == high == 0
