"""Turn C1 annotations plus a split list into the C2 layout and the C3 manifest.

The split list is a CSV with image_id and upstream_split (train, val or test).
"""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2

from src.masks import letterbox, render_mask

FIELDS = ("image_id", "split", "source", "sequence_id", "time", "weather", "has_lanes",
          "label_status", "raw_category", "orig_w", "orig_h", "scale", "pad_x", "pad_y")


def build(record: dict, split: str, raw_root: Path, out: Path) -> dict:
    """Write one image and its mask; return its manifest row."""
    row = {key: record.get(key, "") for key in FIELDS}
    row.update(split=split, has_lanes=int(bool(record["lanes"])))
    if record["label_status"] == "missing":
        row["split"] = "excluded"
        return row
    image = cv2.imread(str(raw_root / record["orig_path"]), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    if image is None:
        raise ValueError(f"Cannot read {record['orig_path']}")
    size = (image.shape[1], image.shape[0])
    if size != (record["width"], record["height"]):
        raise ValueError(f"{record['image_id']}: photo is {size}, label says {(record['width'], record['height'])}")
    boxed, scale, pad_x, pad_y = letterbox(image)
    name = record["image_id"]
    for path, data in ((out / "images" / split / f"{name}.jpg", boxed),
                       (out / "masks" / split / f"{name}.png", render_mask(record["lanes"], size))):
        if not cv2.imwrite(str(path), data):
            raise OSError(f"Could not write {path}")
    row.update(orig_w=size[0], orig_h=size[1], scale=scale, pad_x=pad_x, pad_y=pad_y)
    return row


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True, help="folder of C1 .jsonl files")
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    args = parser.parse_args(argv)
    with args.splits.open(newline="", encoding="utf-8-sig") as file:
        splits = {row["image_id"]: row["upstream_split"] for row in csv.DictReader(file)}
    wanted = set(splits)
    records = {}
    for path in sorted(args.annotations.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            if record["image_id"] in wanted:
                records[record["image_id"]] = record
    if wanted - set(records):
        raise ValueError(f"{len(wanted - set(records))} listed photos have no annotation")
    sequences = {}
    for name, record in records.items():
        if sequences.setdefault(record["sequence_id"], splits[name]) != splits[name]:
            raise ValueError(f"Clip {record['sequence_id']} is in two splits")
    used = sorted(set(splits.values()))
    for split in used:
        for kind in ("images", "masks"):
            (args.output / kind / split).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(lambda n: build(records[n], splits[n], args.raw_root, args.output), sorted(records)))
    with (args.output / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (args.output / "data.yaml").write_text(
        "".join(f"{s}: images/{s}\n" for s in used) + "masks_dir: masks\nnames:\n  0: background\n  1: lane\n"
    )
    for split in [*used, "excluded"]:
        print(f"{split}: {sum(r['split'] == split for r in rows):,} photos")


if __name__ == "__main__":
    main()
