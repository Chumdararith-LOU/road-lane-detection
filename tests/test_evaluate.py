import csv
import json

import cv2
import numpy as np

from src import build_dataset, evaluate


def test_build_then_evaluate(tmp_path):
    (tmp_path / "raw").mkdir()
    (tmp_path / "ann").mkdir()
    records, splits = [], ["image_id,upstream_split"]
    for i, split in enumerate(("train", "val")):
        cv2.imwrite(str(tmp_path / "raw" / f"{i}.jpg"), np.zeros((590, 1640, 3), np.uint8))
        records.append({"image_id": f"p{i}", "source": "culane", "orig_path": f"{i}.jpg", "sequence_id": f"s{i}",
                        "width": 1640, "height": 590, "lanes": [[[200, 589], [800, 300]]],
                        "label_status": "labeled", "time": "unknown", "weather": "unknown"})
        splits.append(f"p{i},{split}")
    (tmp_path / "ann" / "a.jsonl").write_text("\n".join(map(json.dumps, records)))
    (tmp_path / "splits.csv").write_text("\n".join(splits))
    out = tmp_path / "out"
    build_dataset.main(["--annotations", str(tmp_path / "ann"), "--raw-root", str(tmp_path / "raw"),
                        "--splits", str(tmp_path / "splits.csv"), "--output", str(out)])
    evaluate.main(["--weights", "classical", "--data", str(out), "--output", str(tmp_path / "eval")])
    with (tmp_path / "eval" / "classical_val.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert rows[0]["group_type"] == "all" and rows[0]["n_images"] == "1" and rows[0]["low_n"] == "1"
