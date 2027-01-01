"""Lab test: does training on some driver_23 footage help on other driver_23 footage?

Moves one CULane check clip into training and writes a new split list for build_dataset.
The other CULane check clip and all BDD100K check photos stay in val.
"""
import csv
from collections import Counter
from pathlib import Path

SOURCE = Path("data/final-clean/selection.csv")
OUTPUT = Path("data/driver-test-splits.csv")
MOVED_CLIP = "culane_driver_23_30frame/05170838_0718.MP4"


def main() -> None:
    with SOURCE.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    moved = [r for r in rows if r["sequence_id"] == MOVED_CLIP]
    if not moved or any(r["upstream_split"] != "val" for r in moved):
        raise SystemExit(f"{MOVED_CLIP} is not a val clip in {SOURCE}")
    for row in moved:
        row["upstream_split"] = "train"
    with OUTPUT.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, ("image_id", "upstream_split"), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    counts = Counter((r["upstream_split"], r["source"]) for r in rows)
    print(f"moved {len(moved)} photos to train")
    for (split, source), n in sorted(counts.items()):
        print(f"{split:>5} {source}: {n:,}")


if __name__ == "__main__":
    main()
