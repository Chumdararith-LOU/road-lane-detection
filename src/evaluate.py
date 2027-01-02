"""Evaluate predictions against masks and write the C8 CSV (overlapping groups, sample counts, low_n flag).

Owner: Phak — card S1-09. Contracts: docs/INTERFACES.md.

    python -m src.evaluate --run-id mock --mock --data samples --split val
    python -m src.evaluate --run-id baseline --weights models/baseline.pt --split val

Every image counts once in "all" and once in each of source, time, weather and has_lanes,
so the groups overlap. Scores come from tp/fp/fn summed over a group, never from averaged
per-image scores. An empty score cell means the group had nothing to measure (NaN, see
src/metrics.py), which is not the same as 0.
"""
import argparse
import csv
import math
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from src.metrics import confusion, dice, lane_iou, precision, recall

COLUMNS = ["group_type", "group", "n_images", "low_n", "lane_iou", "dice", "precision", "recall",
           "latency_ms_mean", "latency_ms_p95"]
GROUP_TYPES = ("source", "time", "weather", "has_lanes")
LOW_N = 50


def read_manifest(data_root: Path, split: str) -> list[dict]:
    """Return the C3 manifest rows of one split."""
    with open(data_root / "manifest.csv", newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["split"] == split]
    if not rows:
        raise ValueError(f"No images for split {split!r} in {data_root / 'manifest.csv'}")
    if len({row["image_id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate image_id in split {split!r}")
    return rows


def read_image(path: Path, flags: int) -> np.ndarray:
    """cv2.imread that raises instead of returning None."""
    image = cv2.imread(str(path), flags)
    if image is None:
        raise FileNotFoundError(f"Missing or unreadable image: {path}")
    return image


def evaluate(data_root: Path, split: str, predictor, preds_dir: Path | None = None) -> list[dict]:
    """Run predictor on every image of a split and return the C8 rows.

    Latency is the time of one predictor.predict call, without reading files. If preds_dir
    is given, each predicted mask is also saved there as <image_id>.png (C11).
    """
    if preds_dir:
        preds_dir.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)  # (group_type, group) -> [(tp, fp, fn, latency_ms), ...]
    for index, row in enumerate(read_manifest(data_root, split)):
        image_id = row["image_id"]
        image = read_image(data_root / "images" / split / f"{image_id}.jpg", cv2.IMREAD_COLOR)
        gt = read_image(data_root / "masks" / split / f"{image_id}.png", cv2.IMREAD_UNCHANGED)
        if index == 0:
            predictor.predict(image)  # untimed warm-up: the first call also pays for one-off setup
        start = time.perf_counter()
        pred = predictor.predict(image)
        latency_ms = (time.perf_counter() - start) * 1000
        try:
            result = (*confusion(pred, gt), latency_ms)
        except ValueError as error:
            raise ValueError(f"{image_id}: {error}") from error
        groups["all", "all"].append(result)
        for group_type in GROUP_TYPES:
            groups[group_type, row[group_type]].append(result)
        if preds_dir and not cv2.imwrite(str(preds_dir / f"{image_id}.png"), pred):
            raise OSError(f"Could not save the prediction for {image_id} in {preds_dir}")

    order = ("all", *GROUP_TYPES)
    return [summarise(*key, groups[key]) for key in sorted(groups, key=lambda k: (order.index(k[0]), k[1]))]


def summarise(group_type: str, group: str, results: list[tuple]) -> dict:
    """Turn one group's per-image counts and latencies into a C8 row."""
    tp, fp, fn = (sum(result[i] for result in results) for i in range(3))
    latencies = [result[3] for result in results]
    return {
        "group_type": group_type, "group": group, "n_images": len(results), "low_n": int(len(results) < LOW_N),
        "lane_iou": lane_iou(tp, fp, fn), "dice": dice(tp, fp, fn),
        "precision": precision(tp, fp), "recall": recall(tp, fn),
        "latency_ms_mean": float(np.mean(latencies)), "latency_ms_p95": float(np.percentile(latencies, 95)),
    }


def write_csv(rows: list[dict], output: Path) -> None:
    """Write C8 rows with 4 decimals; NaN becomes an empty cell."""
    def cell(value):
        if isinstance(value, float):
            return "" if math.isnan(value) else f"{value:.4f}"
        return value

    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, COLUMNS)
        writer.writeheader()
        writer.writerows({key: cell(value) for key, value in row.items()} for row in rows)


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run-id", required=True, help="Names the output: results/eval/<run_id>_<split>.csv")
    model = parser.add_mutually_exclusive_group(required=True)
    model.add_argument("--weights", help="Trained weights for src.infer.Predictor")
    model.add_argument("--mock", action="store_true", help="Use MockPredictor (not a model)")
    parser.add_argument("--data", type=Path, default=Path("data/processed"), help="C2 dataset folder with manifest.csv")
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--final-test", action="store_true", help="Required with --split test (C12: used once, in S4-05)")
    parser.add_argument("--device", default="cpu", help="cpu | mps | 0")
    parser.add_argument("--save-preds", action="store_true", help="Save masks to results/preds/<run_id>/<split>/ (C11)")
    parser.add_argument("--output-root", type=Path, default=Path("."), help="Where results/ goes")
    args = parser.parse_args()
    if args.split == "test" and not args.final_test:
        parser.error("the test split is used once, in S4-05 (C12); add --final-test if this is that run")

    if args.mock:
        from src.mock import MockPredictor
        predictor = MockPredictor()
    else:
        from src.infer import Predictor
        predictor = Predictor(args.weights, device=args.device)
    results = args.output_root / "results"
    preds_dir = results / "preds" / args.run_id / args.split if args.save_preds else None
    rows = evaluate(args.data, args.split, predictor, preds_dir)
    output = results / "eval" / f"{args.run_id}_{args.split}.csv"
    write_csv(rows, output)
    print(f"{output}: {rows[0]['n_images']} images, lane IoU {rows[0]['lane_iou']:.4f}")


if __name__ == "__main__":
    main()
