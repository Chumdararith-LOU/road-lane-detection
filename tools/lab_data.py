"""Find images and lane labels for the visual lab (tools/lab.py).

These are small readers for LOOKING at data. The real converters are src/convert_*.py (Seyla).
"""
import csv
import json
import pathlib
from dataclasses import dataclass

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
BDD_TIME = {"daytime": "day", "night": "night", "dawn/dusk": "dawn_dusk"}
BDD_WEATHER = {"clear": "clear", "partly cloudy": "partly cloudy", "overcast": "overcast",
               "rainy": "rain", "snowy": "snow", "foggy": "fog"}
BDD_SKIP = {"crosswalk", "road curb"}  # not lane markings (docs/DATA_POLICY.md)


@dataclass
class Item:
    image_id: str
    path: pathlib.Path
    lanes: list  # polylines in original image pixels
    time: str = "unknown"
    weather: str = "unknown"


def raw_root() -> pathlib.Path:
    """raw_data_root from configs/local.yaml if it exists, otherwise data/raw."""
    config = ROOT / "configs" / "local.yaml"
    settings = (yaml.safe_load(config.read_text()) or {}) if config.exists() else {}
    return ROOT / settings.get("raw_data_root", "data/raw")


def bdd_polyline(vertices: list, types: str) -> list:
    """BDD marks each point L (line) or C (curve control point). Turn curves into short straight steps."""
    v = np.asarray(vertices, float)
    points, i = [v[0]], 1
    while i < len(v):
        if types[i] == "C" and i + 2 < len(v):
            a, b, c, d = v[i - 1:i + 3]
            for t in np.linspace(0, 1, 13)[1:]:
                points.append((1 - t)**3 * a + 3 * (1 - t)**2 * t * b + 3 * (1 - t) * t**2 * c + t**3 * d)
            i += 3
        else:
            points.append(v[i])
            i += 1
    return [p.tolist() for p in points]


def load_samples() -> list[Item]:
    """Synthetic samples. Their images are already letterboxed, so the lanes are moved to match."""
    folder = ROOT / "samples"
    lanes = {a["image_id"]: a["lanes"] for a in map(json.loads, (folder / "annotations.jsonl").read_text().splitlines())}
    items = []
    with open(folder / "manifest.csv") as f:
        for r in csv.DictReader(f):
            scale, px, py = float(r["scale"]), int(r["pad_x"]), int(r["pad_y"])
            moved = [[[x * scale + px, y * scale + py] for x, y in lane] for lane in lanes[r["image_id"]]]
            items.append(Item(r["image_id"], folder / "images" / r["split"] / f"{r['image_id']}.jpg", moved, r["time"], r["weather"]))
    return items


def load_bdd() -> list[Item]:
    folder = raw_root() / "bdd100k"
    items = []
    for label_file in sorted(folder.glob("labels/*_subset.json")):  # never the 1.4 GB full file
        for r in json.loads(label_file.read_text()):
            lanes = [bdd_polyline(p["vertices"], p["types"])
                     for label in r["labels"] if label["category"] == "lane" and label["attributes"].get("laneType") not in BDD_SKIP
                     for p in label["poly2d"]]
            a = r["attributes"]
            items.append(Item(pathlib.Path(r["name"]).stem, folder / "images/100k/val" / r["name"], lanes,
                              BDD_TIME.get(a["timeofday"], "unknown"), BDD_WEATHER.get(a["weather"], "unknown")))
    return items


def load_culane() -> list[Item]:
    items = []
    for path in sorted((raw_root() / "culane").rglob("*.jpg")):
        label_file = path.with_suffix(".lines.txt")
        if label_file.exists():  # each line: x1 y1 x2 y2 ...
            lanes = [np.array(line.split(), float).reshape(-1, 2).tolist()
                     for line in label_file.read_text().splitlines() if line.strip()]
            items.append(Item(f"{path.parent.name.removesuffix('.MP4')}_{path.stem}", path, lanes))
    return items


DATASETS = {"BDD100K": load_bdd, "CULane": load_culane, "Synthetic samples": load_samples}
