"""Convert CULane .lines.txt labels to annotations.jsonl (C1)."""

import argparse
import math
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path

from src.annotations import add_raw_root_argument, image_size, raw_data_root, write_annotations


def read_lanes(path: Path) -> list[list[list[float]]]:
    """Read one lane per nonblank line, preserving original image coordinates."""
    lanes = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            values = [float(value) for value in line.split()]
            if len(values) < 4 or len(values) % 2 or not all(map(math.isfinite, values)):
                raise ValueError("expected at least two finite x y pairs")
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: {error}") from error
        lanes.append([values[index:index + 2] for index in range(0, len(values), 2)])
    return lanes


def read_scenarios(dataset: Path) -> dict[str, set[str]]:
    """Index the available official CULane test scenario lists by image path."""
    scenarios = defaultdict(set)
    for lists in (dataset / "list", dataset / "list" / "list"):
        for path in sorted((lists / "test_split").glob("test*_*.txt")):
            _, category = path.stem.split("_", 1)
            for line in path.read_text(encoding="utf-8-sig").splitlines():
                if line.strip():
                    image = line.split()[0].replace("\\", "/").lstrip("/")
                    scenarios[image].add(category)
    return scenarios


def clip_image(relative: Path) -> Path:
    """Normalize the dataset-relative path while keeping the driver and clip IDs."""
    if len(relative.parts) >= 2 and relative.parts[0] == relative.parts[1]:
        relative = Path(*relative.parts[1:])
    if len(relative.parts) < 3:
        raise ValueError(f"Expected a driver and clip folder for {relative}")
    return relative


def annotation_record(
    image: Path,
    relative: Path,
    lanes: list[list[list[float]]],
    labeled: bool,
    categories: set[str],
    dimensions: tuple[int, int],
) -> dict:
    """Build a C1 record using the original archive path and normalized clip path."""
    width, height = dimensions
    return {
        "image_id": "culane_" + "_".join(relative.with_suffix("").parts),
        "source": "culane",
        "orig_path": image.as_posix(),
        "sequence_id": "culane_" + relative.parent.as_posix(),
        "width": width,
        "height": height,
        "lanes": lanes,
        "label_status": "labeled" if labeled else "missing",
        "time": "night" if "night" in categories else "unknown",
        "weather": "unknown",
        "raw_category": ", ".join(sorted(categories)),
    }


def convert(raw_root: Path, dataset: Path, drivers: list[str]) -> Iterator[dict]:
    """Yield C1 records for the selected, extracted CULane driver folders."""
    driver_roots = (
        [dataset / driver for driver in drivers]
        if drivers else sorted(path for path in dataset.glob("driver_*") if path.is_dir())
    )
    scenarios = read_scenarios(dataset)
    for driver in driver_roots:
        if driver.parent != dataset or not driver.is_dir():
            raise ValueError(f"Expected an extracted driver folder in {dataset}: {driver}")
        for image in sorted(driver.rglob("*.jpg")):
            relative = clip_image(image.relative_to(dataset))
            corrected = (dataset / "annotations_new" / relative).with_suffix(".lines.txt")
            annotation = corrected if corrected.is_file() else image.with_suffix(".lines.txt")
            labeled = annotation.is_file()
            lanes = read_lanes(annotation) if labeled else []
            categories = scenarios.get(relative.as_posix(), set())
            yield annotation_record(image.relative_to(raw_root), relative, lanes, labeled, categories, image_size(image))


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_raw_root_argument(parser)
    parser.add_argument("--dataset", type=Path, required=True, help="CULane folder relative to the raw root")
    parser.add_argument("--driver", action="append", default=[], help="Driver folder to include; repeat for multiple drivers")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = raw_data_root(parser, args.raw_root)
    write_annotations(args.output, convert(root, (root / args.dataset).resolve(), args.driver))


if __name__ == "__main__":
    main()
