"""Convert BDD100K Lane Marking JSON to annotations.jsonl (C1)."""

import argparse
import json
import math
from collections.abc import Iterator
from pathlib import Path, PurePosixPath

from src.annotations import add_raw_root_argument, image_size, raw_data_root, write_annotations

PAINTED_CATEGORIES = {
    "single white", "single yellow", "single other",
    "double white", "double yellow", "double other",
}
LANE_CATEGORIES = PAINTED_CATEGORIES | {"crosswalk", "road curb"}
TIME = {"daytime": "day", "night": "night", "dawn/dusk": "dawn_dusk"}
WEATHER = {
    "clear": "clear", "partly cloudy": "clear", "overcast": "overcast",
    "rainy": "rain", "snowy": "snow", "foggy": "fog",
}


def read_frames(paths: list[Path]) -> dict[str, dict]:
    """Index Scalabel frames by the same filename used by the image archive."""
    frames = {}
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        for frame in data["frames"] if isinstance(data, dict) else data:
            name = PurePosixPath(frame["name"]).name
            if name in frames:
                raise ValueError(f"Duplicate frame name {name} in {path}")
            frames[name] = frame
    return frames


def polyline(vertices: list[list[float]], types: str) -> list[list[float]]:
    """Turn straight vertices and cubic Bézier controls into original-pixel points."""
    # The Scalabel renderer treats the first vertex as a move, including paths starting with C.
    if len(vertices) < 2 or len(types) != len(vertices) or types[0] not in {"L", "C"}:
        raise ValueError("Invalid BDD100K path vertices or types")
    if not all(len(point) == 2 and all(map(math.isfinite, point)) for point in vertices):
        raise ValueError("Invalid BDD100K path coordinates")

    points = [vertices[0]]
    index = 1
    while index < len(vertices):
        if types[index] == "L":
            points.append(vertices[index])
            index += 1
        elif types[index:index + 3] in {"CCC", "CCL"}:
            start = points[-1]
            control_a, control_b, end = vertices[index:index + 3]
            for step in range(1, 16):
                t = step / 16
                u = 1 - t
                points.append([
                    u**3 * a + 3 * u**2 * t * b + 3 * u * t**2 * c + t**3 * d
                    for a, b, c, d in zip(start, control_a, control_b, end)
                ])
            points.append(end)
            index += 3
        else:
            raise ValueError(f"Invalid BDD100K path segment at vertex {index}")
    return points


def lane_category(label: dict) -> str | None:
    category = label["category"].removeprefix("lane/")
    if category in {"lane", "lane_marking"}:
        attributes = label.get("attributes") or {}
        return attributes.get("laneTypes") or attributes.get("laneType")
    return category


def lane_paths(labels: list[dict], longitudinal_direction: str) -> Iterator[list[list[float]]]:
    for label in labels:
        category = lane_category(label)
        if category not in PAINTED_CATEGORIES:
            continue
        attributes = label.get("attributes") or {}
        direction = attributes.get("laneDirection") or attributes.get("direction")
        if direction not in {"parallel", "vertical"}:
            raise ValueError(f"Missing or invalid direction for BDD100K {category!r} marking")
        if direction != longitudinal_direction:
            continue
        paths = label["poly2d"]
        if not paths:
            raise ValueError(f"Missing geometry for BDD100K {category!r} marking")
        if isinstance(paths[0], dict):
            for path in paths:
                if path.get("closed"):
                    raise ValueError("Expected an open path for a painted lane marking")
                yield polyline(path["vertices"], path["types"])
        else:
            yield polyline([point[:2] for point in paths], "".join(point[2] for point in paths))


def annotation_record(
    image: Path,
    frame: dict,
    metadata: dict,
    dimensions: tuple[int, int],
    longitudinal_direction: str,
) -> dict:
    """Build one C1 record from a raw-root-relative image path and frame labels."""
    attributes = {**(metadata.get("attributes") or {}), **(frame.get("attributes") or {})}
    frame_labels = frame.get("labels")
    try:
        lanes = list(lane_paths(frame_labels or [], longitudinal_direction))
    except (KeyError, ValueError) as error:
        raise ValueError(f"{image.name}: {error}") from error
    width, height = dimensions
    return {
        "image_id": f"bdd_{image.stem}",
        "source": "bdd100k",
        "orig_path": image.as_posix(),
        "sequence_id": f"bdd_{frame.get('videoName') or metadata.get('videoName') or image.stem}",
        "width": width,
        "height": height,
        "lanes": lanes,
        "label_status": "labeled" if frame_labels is not None else "missing",
        "time": TIME.get(attributes.get("timeofday"), "unknown"),
        "weather": WEATHER.get(attributes.get("weather"), "unknown"),
        "raw_category": ", ".join(
            f"{key}={attributes[key]}" for key in ("timeofday", "weather", "scene")
            if attributes.get(key)
        ),
    }


def convert(
    raw_root: Path,
    images: Path,
    label_files: list[Path],
    longitudinal_direction: str,
    metadata_files: list[Path],
) -> Iterator[dict]:
    """Join BDD100K images, lane labels and optional frame metadata into C1 records."""
    labels = read_frames(label_files)
    metadata = read_frames(metadata_files)
    annotated_frames = [frame["labels"] for frame in labels.values() if frame.get("labels")]
    if annotated_frames and not any(
        lane_category(label) in LANE_CATEGORIES for labels_in_frame in annotated_frames for label in labels_in_frame
    ):
        raise ValueError("No BDD100K lane categories found. Supply the Lane Marking JSON via --labels.")
    image_paths = sorted(
        path for path in images.rglob("*") if path.suffix.lower() in {".jpg", ".jpeg"} and path.is_file()
    )
    if not any(path.name in labels for path in image_paths):
        raise ValueError(f"No BDD100K images in {images} match the supplied lane label files")
    for image in image_paths:
        yield annotation_record(
            image.relative_to(raw_root), labels.get(image.name, {}), metadata.get(image.name, {}),
            image_size(image), longitudinal_direction,
        )


def main() -> None:
    """Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_raw_root_argument(parser)
    parser.add_argument("--images", type=Path, required=True, help="Image folder relative to the raw root")
    parser.add_argument(
        "--labels", type=Path, action="append", required=True,
        help="Lane JSON relative to the raw root; repeat for multiple splits",
    )
    parser.add_argument(
        "--metadata", type=Path, action="append", default=[],
        help="Optional frame metadata JSON relative to the raw root",
    )
    parser.add_argument("--longitudinal-direction", choices=("parallel", "vertical"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = raw_data_root(parser, args.raw_root)
    write_annotations(args.output, convert(
        root,
        (root / args.images).resolve(),
        [root / path for path in args.labels],
        args.longitudinal_direction,
        [root / path for path in args.metadata],
    ))


if __name__ == "__main__":
    main()
