"""Build the C2 image/mask dataset and C3 manifest from a staged C1 selection."""

import argparse
import csv
import json
import re
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import yaml

from src.extract_selected import image_destination
from src.masks import LANE, letterbox, render_mask

SPLITS = ("train", "val", "test")
MANIFEST_FIELDS = (
    "image_id", "split", "source", "sequence_id", "time", "weather", "has_lanes",
    "label_status", "raw_category", "orig_w", "orig_h", "scale", "pad_x", "pad_y",
)


def load_selection(dataset: Path, selection: Path) -> list[tuple[str, dict]]:
    """Join the selected images to their C1 records and check sequence assignments."""
    selected = {}
    sequences = {}
    image_paths = set()
    with selection.open(newline="", encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            image_id = row["image_id"]
            split = row.get("split") or row["upstream_split"]
            if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", image_id) or split not in SPLITS:
                raise ValueError(f"Invalid image ID or split in the selection: {image_id!r}, {split!r}")
            key = image_id.casefold()
            path_key = row["orig_path"].replace("\\", "/").casefold()
            if key in selected or path_key in image_paths:
                raise ValueError(f"Duplicate image in the selection: {image_id}")
            sequence = row["sequence_id"]
            if sequences.setdefault(sequence, split) != split:
                raise ValueError(f"Sequence crosses splits: {sequence}")
            selected[key] = split, row
            image_paths.add(path_key)

    records = {}
    for path in sorted((dataset / "annotations").glob("*.jsonl")):
        with path.open(encoding="utf-8-sig") as file:
            for line in file:
                record = json.loads(line)
                key = record["image_id"].casefold()
                if key not in selected:
                    continue
                _, row = selected[key]
                fields = ("image_id", "source", "orig_path", "sequence_id")
                if key in records or any(record[field] != row[field] for field in fields):
                    raise ValueError(f"Selection and C1 annotation disagree for {row['image_id']}")
                if record["label_status"] not in {"labeled", "missing"}:
                    raise ValueError(f"Unknown label status for {row['image_id']}")
                records[key] = record
    missing = selected.keys() - records.keys()
    if missing:
        raise ValueError(f"{len(missing):,} selected images have no C1 record, including {min(missing)}")
    if not selected:
        raise ValueError("The selection contains no images")
    return [(split, records[key]) for key, (split, _) in selected.items()]


def exclude(row: dict, reason: str) -> dict:
    row["split"] = "excluded"
    row["raw_category"] = ", ".join(filter(None, (row["raw_category"], reason)))
    return row


def render_pair(raw: Path, output: Path, quality: int, item: tuple[str, dict]) -> dict:
    split, record = item
    image_id = record["image_id"]
    size = record["width"], record["height"]
    row = {field: record[field] for field in ("image_id", "source", "sequence_id", "time", "weather", "label_status", "raw_category")}
    row.update(split=split, has_lanes=0, orig_w=size[0], orig_h=size[1], scale="", pad_x="", pad_y="")
    if record["label_status"] == "missing":
        return exclude(row, "missing annotation")

    path = image_destination(raw, record["orig_path"])
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except FileNotFoundError:
        return exclude(row, "missing JPEG")
    image = cv2.imdecode(data, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION) if data.size else None
    if image is None:
        return exclude(row, "unreadable JPEG")
    height, width = image.shape[:2]
    if (width, height) != size:
        return exclude(row, "JPEG dimensions differ from C1")

    image, scale, pad_x, pad_y = letterbox(image)
    mask = render_mask(record["lanes"], size)
    has_lanes = bool(np.any(mask == LANE))
    if record["lanes"] and not has_lanes:
        return exclude(row, "lane geometry produces no foreground pixels")

    jpg_ok, jpg = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality, cv2.IMWRITE_JPEG_OPTIMIZE, 1])
    png_ok, png = cv2.imencode(".png", mask, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    if not (jpg_ok and png_ok):
        raise OSError(f"Could not encode the image and mask for {image_id}")
    (output / "images" / split / f"{image_id}.jpg").write_bytes(jpg.tobytes())
    (output / "masks" / split / f"{image_id}.png").write_bytes(png.tobytes())
    row.update(has_lanes=int(has_lanes), scale=scale, pad_x=pad_x, pad_y=pad_y)
    return row


def write_metadata(output: Path, rows: list[dict], quality: int) -> None:
    counts = Counter(row["split"] for row in rows)
    if not counts["train"] or not counts["val"]:
        raise ValueError("The processed dataset needs usable training and validation images")
    layout = {split: f"images/{split}" for split in SPLITS if counts[split]}
    layout.update(masks_dir="masks", names={0: "background", 1: "lane"})
    (output / "data.yaml").write_text(yaml.safe_dump(layout, sort_keys=False), encoding="utf-8")
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        manifest = csv.DictWriter(file, fieldnames=MANIFEST_FIELDS)
        manifest.writeheader()
        manifest.writerows(rows)

    groups = defaultdict(list)
    for row in rows:
        groups[row["source"], row["split"]].append(row)
    sources = defaultdict(dict)
    for (source, split), group in sorted(groups.items()):
        source_counts = {
            "images": len(group),
            "sequences": len({row["sequence_id"] for row in group}),
            "with_lanes": sum(row["has_lanes"] for row in group),
            "labeled_empty": sum(row["split"] != "excluded" and not row["has_lanes"] for row in group),
            **{field: dict(sorted(Counter(row[field] for row in group).items()))
               for field in ("time", "weather", "label_status")},
        }
        if split == "excluded":
            source_counts["reasons"] = dict(sorted(Counter(row["raw_category"].rsplit(", ", 1)[-1] for row in group).items()))
        sources[source][split] = source_counts
    summary = {"selected": len(rows), "splits": dict(counts), "jpeg_quality": quality, "sources": sources}
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


def build(dataset: Path, selection: Path, output: Path, jpeg_quality: int) -> None:
    if output.exists():
        raise FileExistsError(f"Choose an unused output folder: {output}")
    items = load_selection(dataset, selection)
    raw = (dataset / "raw").resolve()
    if not raw.is_dir():
        raise FileNotFoundError(f"The staged raw image folder does not exist: {raw}")
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"Building {len(items):,} selected images and masks", flush=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as directory:
        staging = Path(directory)
        for split in SPLITS:
            (staging / "images" / split).mkdir(parents=True)
            (staging / "masks" / split).mkdir(parents=True)
        rows = []
        render = partial(render_pair, raw, staging, jpeg_quality)
        with ThreadPoolExecutor(max_workers=8) as workers:
            for index, row in enumerate(workers.map(render, items), start=1):
                rows.append(row)
                if index % 2500 == 0 or index == len(items):
                    print(f"Processed {index:,}/{len(items):,} rows", flush=True)
        write_metadata(staging, rows, jpeg_quality)
        shutil.copyfile(selection, staging / "selection.csv")
        staging.rename(output)
    print(f"Dataset ready at {output.resolve()}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/s2-02-15000"), help="Staged folder with raw images and C1 records")
    parser.add_argument("--selection", type=Path, help="Override the input folder's selection.csv")
    parser.add_argument("--output", type=Path, help="Override processed_root in configs/local.yaml")
    parser.add_argument("--jpeg-quality", type=int, default=85, help="JPEG quality from 1 to 100 (default 85)")
    args = parser.parse_args()
    if not 1 <= args.jpeg_quality <= 100:
        parser.error("--jpeg-quality must be between 1 and 100")
    config = Path("configs/local.yaml")
    local = {}
    if config.is_file():
        local = yaml.safe_load(config.read_text(encoding="utf-8-sig")) or {}
    output = args.output or Path(local.get("processed_root", "data/processed"))
    build(args.input, args.selection or args.input / "selection.csv", output.resolve(), args.jpeg_quality)


if __name__ == "__main__":
    main()
