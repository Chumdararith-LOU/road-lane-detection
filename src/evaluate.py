"""Score a model on a processed split and write the C8 CSV.

--weights is a .pt file, or "classical" (Canny + Hough).
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from src import metrics, pipeline
from src.classical import predict_classical
from src.enhance import METHODS
from src.infer import Predictor

FIELDS = ("group_type", "group", "n_images", "low_n", "lane_iou", "dice", "precision", "recall",
          "latency_ms_mean", "latency_ms_p95")


class Classical:
    predict = staticmethod(predict_classical)

    def predict_proba(self, img_bgr):
        return None


def summarise(group_type: str, group: str, items: list) -> dict:
    """Micro average: sum the counts first, then take the ratios (C7)."""
    tp, fp, fn = (sum(counts[i] for counts, _ in items) for i in range(3))
    latency = [ms for _, ms in items]
    return dict(zip(FIELDS, (
        group_type, group, len(items), int(len(items) < 50),
        metrics.lane_iou(tp, fp, fn), metrics.dice(tp, fp, fn), metrics.precision(tp, fp), metrics.recall(tp, fn),
        float(np.mean(latency)), float(np.percentile(latency, 95)),
    )))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--split", default="val")
    parser.add_argument("--method", choices=METHODS, default="none")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, default=Path("results/eval"))
    args = parser.parse_args(argv)
    predictor = Classical() if args.weights == "classical" else Predictor(args.weights, device=args.device)
    with (args.data / "manifest.csv").open(newline="", encoding="utf-8") as file:
        rows = [row for row in csv.DictReader(file) if row["split"] == args.split]
    if not rows:
        parser.error(f"no {args.split!r} photos in the manifest")
    groups = defaultdict(list)
    for row in rows:
        image = cv2.imread(str(args.data / "images" / args.split / f"{row['image_id']}.jpg"))
        truth = cv2.imread(str(args.data / "masks" / args.split / f"{row['image_id']}.png"), cv2.IMREAD_GRAYSCALE)
        if image is None or truth is None:
            raise ValueError(f"Missing image or mask for {row['image_id']}")
        result = pipeline.run(image, args.method, {}, predictor, args.threshold)
        item = (metrics.confusion(result["mask"], truth), result["timings_ms"]["total"])
        for key in (("all", "all"), *((k, row[k]) for k in ("source", "time", "weather", "has_lanes"))):
            groups[key].append(item)
    table = [summarise(*key, items) for key, items in sorted(groups.items())]
    suffix = "" if args.method == "none" else f"_{args.method}"
    path = args.output / f"{Path(args.weights).stem}_{args.split}{suffix}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        writer.writerows(table)
    for row in table:
        print(f"{row['group_type']:>9} {row['group']:<10} n={row['n_images']:<5} IoU {row['lane_iou']:.3f}"
              f"{'  (few photos)' if row['low_n'] else ''}")
    print(f"-> {path}")


if __name__ == "__main__":
    main()
