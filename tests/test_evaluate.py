"""Tests for the C8 evaluation runner, on a tiny dataset whose scores are worked out by hand."""
import csv
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.evaluate import COLUMNS, evaluate, summarise, write_csv
from src.mock import MockPredictor

REPO = Path(__file__).resolve().parents[1]
SAMPLES = REPO / "samples"
FIELDS = ["image_id", "split", "source", "time", "weather", "has_lanes"]


class FirstRow:
    """Predicts lane on the whole first row and counts its calls."""

    calls = 0

    def predict(self, img_bgr):
        self.calls += 1
        mask = np.zeros(img_bgr.shape[:2], np.uint8)
        mask[0] = 1
        return mask


@pytest.fixture
def dataset(tmp_path):
    """Three 4x10 val images (a: day+rain, b: night+rain, c: night+clear without lanes) and one excluded row."""
    masks = {name: np.zeros((4, 10), np.uint8) for name in "abc"}
    masks["a"][0] = 1        # FirstRow scores tp 10, fp 0, fn 0
    masks["b"][0, :5] = 1    # tp 5
    masks["b"][1, :5] = 1    # fn 5
    masks["b"][0, 5:] = 255  # these five predictions are ignored, so fp 0
    #                          c has no lane: fp 10
    for name, mask in masks.items():
        for folder in ("images", "masks"):
            (tmp_path / folder / "val").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(tmp_path / "images" / "val" / f"{name}.jpg"), np.zeros((4, 10, 3), np.uint8))
        cv2.imwrite(str(tmp_path / "masks" / "val" / f"{name}.png"), mask)
    with open(tmp_path / "manifest.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(FIELDS)
        writer.writerows([
            ["a", "val", "bdd100k", "day", "rain", 1],
            ["b", "val", "culane", "night", "rain", 1],
            ["c", "val", "culane", "night", "clear", 0],
            ["missing_label", "excluded", "culane", "day", "clear", 0],
        ])
    return tmp_path


def by_group(rows):
    return {(row["group_type"], row["group"]): row for row in rows}


def test_groups_overlap_and_use_summed_counts(dataset):
    rows = by_group(evaluate(dataset, "val", FirstRow()))
    assert {key: row["n_images"] for key, row in rows.items()} == {
        ("all", "all"): 3, ("source", "bdd100k"): 1, ("source", "culane"): 2, ("time", "day"): 1,
        ("time", "night"): 2, ("weather", "clear"): 1, ("weather", "rain"): 2,
        ("has_lanes", "0"): 1, ("has_lanes", "1"): 2,
    }
    everything = rows["all", "all"]  # tp 15, fp 10, fn 5
    assert everything["lane_iou"] == pytest.approx(15 / 30)
    assert everything["dice"] == pytest.approx(30 / 45)
    assert everything["precision"] == pytest.approx(15 / 25)
    assert everything["recall"] == pytest.approx(15 / 20)
    # Image b is both rain and night, so it counts in both groups.
    assert rows["weather", "rain"]["lane_iou"] == pytest.approx(15 / 20)
    assert rows["time", "night"]["lane_iou"] == pytest.approx(5 / 20)
    assert rows["has_lanes", "0"]["lane_iou"] == 0
    assert math.isnan(rows["has_lanes", "0"]["recall"])


def test_first_prediction_is_an_untimed_warm_up(dataset):
    predictor = FirstRow()
    evaluate(dataset, "val", predictor)
    assert predictor.calls == 3 + 1


def test_low_n_flag_and_latency_statistics():
    results = [(1, 0, 0, float(ms)) for ms in range(1, 50)]  # 49 images
    row = summarise("all", "all", results)
    assert row["low_n"] == 1
    assert row["latency_ms_mean"] == pytest.approx(25)
    assert row["latency_ms_p95"] == pytest.approx(46.6)
    assert summarise("all", "all", [*results, (1, 0, 0, 50.0)])["low_n"] == 0


def test_csv_has_c8_columns_and_empty_cells_for_nan(dataset, tmp_path):
    output = tmp_path / "out" / "run_val.csv"
    write_csv(evaluate(dataset, "val", FirstRow()), output)
    with open(output, newline="") as file:
        rows = list(csv.DictReader(file))
    assert list(rows[0]) == COLUMNS == (
        "group_type,group,n_images,low_n,lane_iou,dice,precision,recall,latency_ms_mean,latency_ms_p95".split(","))
    assert [row["group_type"] for row in rows] == ["all"] + ["source"] * 2 + ["time"] * 2 + ["weather"] * 2 + ["has_lanes"] * 2
    assert rows[0]["lane_iou"] == "0.5000"
    assert by_group(rows)["has_lanes", "0"]["recall"] == ""


def test_saved_predictions_match(dataset, tmp_path):
    evaluate(dataset, "val", FirstRow(), tmp_path / "preds")
    saved = cv2.imread(str(tmp_path / "preds" / "b.png"), cv2.IMREAD_UNCHANGED)
    assert np.array_equal(saved, FirstRow().predict(np.zeros((4, 10, 3), np.uint8)))


def test_problems_name_the_image(dataset):
    (dataset / "masks" / "val" / "b.png").unlink()
    with pytest.raises(FileNotFoundError, match="b.png"):
        evaluate(dataset, "val", FirstRow())
    cv2.imwrite(str(dataset / "masks" / "val" / "b.png"), np.zeros((9, 9), np.uint8))
    with pytest.raises(ValueError, match="^b: "):
        evaluate(dataset, "val", FirstRow())


def test_empty_split_is_an_error(dataset):
    with pytest.raises(ValueError, match="train"):
        evaluate(dataset, "train", FirstRow())


def test_mock_on_samples():
    rows = by_group(evaluate(SAMPLES, "train", MockPredictor()))
    assert rows["all", "all"]["n_images"] == 4
    assert rows["has_lanes", "0"]["lane_iou"] == 0
    assert all(row["low_n"] == 1 for row in rows.values())


def run_cli(*options):
    return subprocess.run([sys.executable, "-m", "src.evaluate", "--run-id", "mock", "--mock",
                           "--data", str(SAMPLES), *options], cwd=REPO, capture_output=True, text=True)


def test_cli_writes_the_c8_file_name(tmp_path):
    result = run_cli("--split", "val", "--save-preds", "--output-root", str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "results" / "eval" / "mock_val.csv").is_file()
    assert (tmp_path / "results" / "preds" / "mock" / "val" / "syn_0005.png").is_file()


def test_cli_protects_the_test_split(tmp_path):
    result = run_cli("--split", "test", "--output-root", str(tmp_path))
    assert result.returncode != 0 and "--final-test" in result.stderr
    assert not (tmp_path / "results").exists()
