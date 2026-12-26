import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]


def make_image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    _, jpg = cv2.imencode(".jpg", np.zeros((20, 32, 3), dtype=np.uint8))
    path.write_bytes(jpg.tobytes())


def run_converter(module, root, output, *options, check=True):
    return subprocess.run(
        [sys.executable, "-m", f"src.{module}", "--raw-root", str(root),
         "--output", str(output), *options],
        cwd=REPO, capture_output=True, text=True, check=check,
    )


@pytest.mark.parametrize("wrapped", [False, True])
def test_convert_bdd(tmp_path, wrapped):
    root = tmp_path / "raw"
    images = root / "bdd" / "训练"
    for filename in ("a.jpg", "b.jpg", "c.jpg"):
        make_image(images / filename)

    straight = {"vertices": [[2, 18], [8, 11]], "types": "LL", "closed": False}
    curve = {"vertices": [[4, 4], [4, 12], [12, 12], [12, 4]],
             "types": "LCCC" if wrapped else "CCCL"}
    lane = {"category": "single white", "attributes": {"laneDirection": "parallel"},
            "poly2d": [straight, curve]}
    legacy = {"category": "lane/double yellow", "attributes": {"direction": "parallel"},
              "poly2d": [[16, 16, "L"], [17, 12, "L"]]}
    across = {**lane, "attributes": {"laneDirection": "vertical"}}
    crosswalk = {**lane, "category": "crosswalk"}
    curb = {**lane, "category": "lane", "attributes": {"laneTypes": "road curb"}}
    frames = [
        {"name": "a.jpg", "videoName": "clip", "labels": [lane, legacy, across, crosswalk, curb]},
        {"name": "b.jpg", "labels": []},
    ]
    (root / "lane.json").write_text(json.dumps({"frames": frames} if wrapped else frames))
    (root / "meta.json").write_text(json.dumps([
        {"name": "a.jpg", "attributes": {"timeofday": "dawn/dusk", "weather": "partly cloudy"}},
        {"name": "c.jpg", "attributes": {"weather": "rainy"}},
    ]))
    output = tmp_path / "bdd.jsonl"
    result = run_converter(
        "convert_bdd", root, output, "--images", str(images.relative_to(root)),
        "--labels", "lane.json", "--metadata", "meta.json", "--longitudinal-direction", "parallel",
    )

    a, b, c = map(json.loads, output.read_text(encoding="utf-8").splitlines())
    assert a == {
        "image_id": "bdd_a", "source": "bdd100k", "orig_path": "bdd/训练/a.jpg",
        "sequence_id": "bdd_clip", "width": 32, "height": 20,
        "lanes": a["lanes"], "label_status": "labeled", "time": "dawn_dusk",
        "weather": "clear", "raw_category": "timeofday=dawn/dusk, weather=partly cloudy",
    }
    assert len(a["lanes"]) == 3
    assert a["lanes"][0] == [[2, 18], [8, 11]]
    assert a["lanes"][1][8] == [8, 10]
    assert a["lanes"][2] == [[16, 16], [17, 12]]
    assert b["lanes"] == [] and b["label_status"] == "labeled"
    assert c["lanes"] == [] and c["label_status"] == "missing" and c["weather"] == "rain"
    assert "2 labeled (1 empty), 1 missing" in result.stdout


def test_convert_culane(tmp_path):
    root = tmp_path / "raw"
    dataset = root / "CULane"
    driver = "driver_37_30frame"
    clip = dataset / driver / "clip.MP4"
    for filename in ("00000.jpg", "00001.jpg", "00002.jpg"):
        make_image(clip / filename)
    make_image(dataset / "driver_23_30frame" / "different.MP4" / "00000.jpg")
    (clip / "00000.lines.txt").write_text("1.5 19 3 12\n\n29 19 20 12\n")
    (clip / "00001.lines.txt").write_text("\n")
    lists = dataset / "list" / "test_split"
    lists.mkdir(parents=True)
    (lists / "test3_night.txt").write_text(f"/{driver}/clip.MP4/00000.jpg\n")
    (lists / "test6_curve.txt").write_text(f"/{driver}/clip.MP4/00000.jpg\n")
    output = tmp_path / "culane.jsonl"
    args = ("--dataset", "CULane", "--driver", driver)
    run_converter("convert_culane", root, output, *args)

    first, empty, missing = map(json.loads, output.read_text().splitlines())
    assert first == {
        "image_id": f"culane_{driver}_clip.MP4_00000", "source": "culane",
        "orig_path": f"CULane/{driver}/clip.MP4/00000.jpg",
        "sequence_id": f"culane_{driver}/clip.MP4", "width": 32, "height": 20,
        "lanes": [[[1.5, 19], [3, 12]], [[29, 19], [20, 12]]],
        "label_status": "labeled", "time": "night", "weather": "unknown",
        "raw_category": "curve, night",
    }
    assert first["sequence_id"] == empty["sequence_id"] == missing["sequence_id"]
    assert empty["lanes"] == [] and empty["label_status"] == "labeled"
    assert missing["lanes"] == [] and missing["label_status"] == "missing"

    previous = output.read_bytes()
    (clip / "00001.lines.txt").write_text("1 2 3\n")
    result = run_converter("convert_culane", root, output, *args, check=False)
    assert result.returncode != 0
    assert "00001.lines.txt:1" in result.stderr
    assert output.read_bytes() == previous


def test_convert_bdd_rejects_detection_labels(tmp_path):
    make_image(tmp_path / "images" / "a.jpg")
    (tmp_path / "detection.json").write_text(json.dumps([
        {"name": "a.jpg", "labels": [{"category": "car"}]},
    ]))
    output = tmp_path / "bdd.jsonl"
    result = run_converter(
        "convert_bdd", tmp_path, output, "--images", "images", "--labels", "detection.json",
        "--longitudinal-direction", "parallel", check=False,
    )
    assert result.returncode != 0
    assert "Supply the Lane Marking JSON" in result.stderr
    assert not output.exists()


def test_convert_culane_shared_archive_layout(tmp_path):
    root = tmp_path / "raw"
    dataset = root / "CULane"
    driver = "driver_161_90frame"
    relative = Path(driver) / "clip.MP4" / "00000.jpg"
    image = dataset / driver / relative
    make_image(image)
    image.with_suffix(".lines.txt").write_text("1 2 3 4\n")
    corrected = (dataset / "annotations_new" / relative).with_suffix(".lines.txt")
    corrected.parent.mkdir(parents=True)
    corrected.write_text("5 6 7 8\n")
    lists = dataset / "list" / "list" / "test_split"
    lists.mkdir(parents=True)
    (lists / "test8_night.txt").write_text(f"/{relative.as_posix()}\n")
    output = tmp_path / "culane.jsonl"

    run_converter("convert_culane", root, output, "--dataset", "CULane", "--driver", driver)

    record = json.loads(output.read_text())
    assert record["orig_path"] == image.relative_to(root).as_posix()
    assert record["image_id"] == f"culane_{driver}_clip.MP4_00000"
    assert record["sequence_id"] == f"culane_{driver}/clip.MP4"
    assert record["lanes"] == [[[5, 6], [7, 8]]]
    assert record["time"] == "night"
