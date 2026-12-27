"""Contract check on the synthetic samples (docs/INTERFACES.md C1-C3, C5)."""
import csv, json, pathlib

import cv2
import numpy as np
import yaml

from src.mock import MockPredictor

S = pathlib.Path(__file__).resolve().parents[1] / "samples"
TIME = {"day", "night", "dawn_dusk", "unknown"}
WEATHER = {"clear", "rain", "snow", "fog", "overcast", "unknown"}
C1_KEYS = {"image_id", "source", "orig_path", "sequence_id", "width", "height", "lanes", "label_status", "time", "weather", "raw_category"}


def rows():
    with open(S / "manifest.csv") as f:
        return list(csv.DictReader(f))


def test_manifest_files_and_masks():
    seq_split = {}
    for r in rows():
        assert r["split"] in {"train", "val", "test", "excluded"}
        assert r["time"] in TIME and r["weather"] in WEATHER
        assert seq_split.setdefault(r["sequence_id"], r["split"]) == r["split"], "sequence in two splits"
        img = cv2.imread(str(S / "images" / r["split"] / f"{r['image_id']}.jpg"))
        mask = cv2.imread(str(S / "masks" / r["split"] / f"{r['image_id']}.png"), cv2.IMREAD_UNCHANGED)
        assert img is not None and mask is not None, r["image_id"]
        assert img.shape[:2] == (360, 640) and mask.shape == (360, 640) and mask.dtype == np.uint8
        assert set(np.unique(mask)) <= {0, 1, 255}
        assert int(r["has_lanes"]) == int((mask == 1).any())


def test_data_yaml():
    d = yaml.safe_load(open(S / "data.yaml"))
    assert d["names"] == {0: "background", 1: "lane"} and d["masks_dir"] == "masks"
    assert "path" not in d, "omit path: so Ultralytics resolves splits next to data.yaml (D13)"


def test_data_yaml_resolves_from_any_cwd(tmp_path, monkeypatch):
    utils = __import__("pytest").importorskip("ultralytics.data.utils")
    monkeypatch.chdir(tmp_path)  # anywhere but the repo root
    d = utils.check_det_dataset(str(S / "data.yaml"))
    assert pathlib.Path(d["path"]) == S
    for split in ("train", "val", "test"):
        assert pathlib.Path(d[split]) == S / "images" / split


def test_annotations_jsonl():
    lines = (S / "annotations.jsonl").read_text().splitlines()
    assert len(lines) == len(rows())
    for line in lines:
        a = json.loads(line)
        assert C1_KEYS <= a.keys() and a["time"] in TIME and a["weather"] in WEATHER


def test_mock_predictor_shape():
    img = np.zeros((360, 640, 3), np.uint8)
    m = MockPredictor().predict(img)
    assert m.shape == (360, 640) and m.dtype == np.uint8 and set(np.unique(m)) <= {0, 1}
