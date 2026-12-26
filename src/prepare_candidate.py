"""Generate the S1-05 candidate JSONL and selection CSV from local team ZIPs."""

import argparse
import csv
import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from src import convert_bdd, convert_culane
from src.annotations import image_size, write_annotations
from src.candidate_selection import (
    BDD_TARGETS, Selection, bdd_label_path, culane_clip_image, select_bdd, select_culane,
)

IMAGE_SIZES = {"bdd100k": (1280, 720), "culane": (1640, 590)}


def raw_path(raw: Path, name: str) -> Path:
    """Resolve an archive member inside the raw data directory."""
    path = (raw / name).resolve()
    if not path.is_relative_to(raw.resolve()) or Path(name).is_absolute():
        raise ValueError(f"Unsafe archive path: {name}")
    return path


def write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(dir=path.parent, delete=False)
    temporary = Path(file.name)
    try:
        with file:
            file.write(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path: Path, value: object) -> None:
    write_bytes(path, (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def selection_path(root: Path, source: str) -> Path:
    return root / "selection" / f"{source}.json"


def extract_labels(root: Path, bdd_zip: Path, culane_zip: Path) -> dict[str, Selection]:
    """Select archive paths and extract only the metadata needed for conversion."""
    raw = root / "raw"
    with ZipFile(bdd_zip) as archive:
        bdd, frames = select_bdd(archive)
    for split, records in frames.items():
        write_bytes(
            raw_path(raw, bdd_label_path(split)),
            json.dumps(records, separators=(",", ":"), allow_nan=False).encode("utf-8"),
        )
    write_json(selection_path(root, "bdd100k"), bdd)
    print(f"BDD100K selected {len(bdd['images']):,} archive images", flush=True)

    with ZipFile(culane_zip) as archive:
        culane = select_culane(archive)
        for name in culane["members"]:
            if name.endswith(".txt"):
                write_bytes(raw_path(raw, name), archive.read(name))
    write_json(selection_path(root, "culane"), culane)
    print(f"CULane selected {len(culane['images']):,} archive images", flush=True)
    return {"bdd100k": bdd, "culane": culane}


def verify_sample_dimensions(raw: Path, source: str, available: list[str]) -> None:
    expected = IMAGE_SIZES[source]
    sample = available[::max(1, len(available) // 100)][:110]
    for name in sample:
        if image_size(raw_path(raw, name)) != expected:
            raise ValueError(f"Staged {source} image does not match expected dimensions {expected}: {name}")
    print(f"{source}: checked dimensions on {len(sample)} staged images", flush=True)


def bdd_records(raw: Path, selection: Selection) -> Iterator[dict]:
    labels = convert_bdd.read_frames([raw_path(raw, bdd_label_path(split)) for split in BDD_TARGETS])
    for name, _ in sorted(selection["images"]):
        image = Path(name)
        yield convert_bdd.annotation_record(image, labels[image.name], {}, IMAGE_SIZES["bdd100k"], "parallel")


def culane_records(raw: Path, selection: Selection, rejected: list[dict]) -> Iterator[dict]:
    label_names = {name for name in selection["members"] if name.endswith(".txt")}
    # Read the same official lists when replaying a saved selection.
    for name in label_names:
        if name.startswith("CULane/list/") and not raw_path(raw, name).is_file():
            raise FileNotFoundError(f"Expected CULane list: {name}")
    scenarios = convert_culane.read_scenarios(raw / "CULane")
    for name, _ in sorted(selection["images"]):
        relative = culane_clip_image(name)
        corrected = f"CULane/annotations_new/{relative.with_suffix('.lines.txt').as_posix()}"
        annotation = corrected if corrected in label_names else name.removesuffix(".jpg") + ".lines.txt"
        if annotation not in label_names:
            raise ValueError(f"No CULane annotation in selection for {name}")
        categories = scenarios.get(relative.as_posix(), set())
        try:
            lanes = convert_culane.read_lanes(raw_path(raw, annotation))
        except ValueError as error:
            rejected.append({"orig_path": name, "annotation": annotation, "error": str(error)})
            record = convert_culane.annotation_record(Path(name), relative, [], False, categories, IMAGE_SIZES["culane"])
            record["raw_category"] = f"invalid annotation: {annotation}"
        else:
            record = convert_culane.annotation_record(Path(name), relative, lanes, True, categories, IMAGE_SIZES["culane"])
        yield record


def write_report(root: Path, selections: dict[str, Selection], staged: set[str]) -> None:
    counts = {}
    seen = set()
    csv_rows = []
    for source, selection in selections.items():
        upstream = dict(selection["images"])
        source_images = set()
        labels = defaultdict(Counter)
        times = defaultdict(Counter)
        weather = defaultdict(Counter)
        sequences = defaultdict(set)
        with (root / "annotations" / f"{source}.jsonl").open(encoding="utf-8") as file:
            for line in file:
                record = json.loads(line)
                image_id = record["image_id"]
                name = record["orig_path"]
                if record["source"] != source or image_id in seen or name in source_images or name not in upstream:
                    raise ValueError(f"Unexpected candidate record: {image_id}")
                seen.add(image_id)
                source_images.add(name)
                split = upstream[name]
                sequence = record["sequence_id"]
                has_image = int(name in staged)
                label = "with_lanes" if record["lanes"] else "labeled_empty"
                if record["label_status"] == "missing":
                    label = "missing"
                labels[split][label] += 1
                labels[split]["images_staged"] += has_image
                times[split][record["time"]] += 1
                weather[split][record["weather"]] += 1
                sequences[split].add(sequence)
                csv_rows.append((image_id, source, name, sequence, split, has_image))
        if source_images != set(upstream) or len(upstream) != len(selection["images"]):
            raise ValueError(f"{source} candidate paths differ from the selection")
        if source == "culane" and sum(map(len, sequences.values())) != len(set().union(*sequences.values())):
            raise ValueError("A CULane clip occurs in more than one upstream split")

        counts[source] = {
            "frames": len(source_images),
            "by_upstream_split": {
                split: {
                    "frames": sum(times[split].values()),
                    "sequence_count": len(sequences[split]),
                    **{name: labels[split][name] for name in ("images_staged", "with_lanes", "labeled_empty", "missing")},
                    "time": dict(sorted(times[split].items())),
                    "weather": dict(sorted(weather[split].items())),
                }
                for split in sorted(labels)
            },
            "label_screening_exclusions": selection["label_screening_exclusions"],
        }

    buffer = StringIO(newline="")
    writer = csv.writer(buffer)
    writer.writerow(("image_id", "source", "orig_path", "sequence_id", "upstream_split", "image_staged"))
    writer.writerows(csv_rows)
    write_bytes(root / "selection.csv", buffer.getvalue().encode("utf-8"))
    write_json(root / "summary.json", {
        "total_frames": len(seen),
        "all_images_staged": all(row[-1] for row in csv_rows),
        "sources": counts,
    })
    print(f"Wrote {len(seen):,} candidate records and their split and image inventory", flush=True)


def convert_selection(root: Path, selections: dict[str, Selection]) -> None:
    """Write both C1 files and the selection report alongside the cached inputs."""
    raw = root / "raw"
    staged = {path.relative_to(raw).as_posix() for path in raw.rglob("*.jpg") if path.is_file()}
    for source, selection in selections.items():
        available = sorted(name for name, _ in selection["images"] if name in staged)
        verify_sample_dimensions(raw, source, available)
    annotations = root / "annotations"
    rejected = []
    write_annotations(annotations / "bdd100k.jsonl", bdd_records(raw, selections["bdd100k"]))
    write_annotations(annotations / "culane.jsonl", culane_records(raw, selections["culane"], rejected))
    report_path = root / "rejected_annotations.json"
    if rejected:
        write_json(report_path, rejected)
    else:
        report_path.unlink(missing_ok=True)
    write_report(root, selections, staged)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bdd-zip", type=Path, help="Path to the team's original BDD100K.zip")
    parser.add_argument("--culane-zip", type=Path, help="Path to the team's original CULane.zip")
    parser.add_argument("--output", type=Path, default=Path("data/s1-05"), help="Candidate output directory")
    parser.add_argument("--from-selection", action="store_true", help="Reuse saved selections and raw annotation files")
    args = parser.parse_args()
    if args.from_selection:
        if args.bdd_zip or args.culane_zip:
            parser.error("Supply archive paths or --from-selection, one mode per run")
        selections = {
            source: json.loads(selection_path(args.output, source).read_text(encoding="utf-8"))
            for source in IMAGE_SIZES
        }
    else:
        if not (args.bdd_zip and args.culane_zip):
            parser.error("Supply both --bdd-zip and --culane-zip or use --from-selection")
        selections = extract_labels(args.output, args.bdd_zip, args.culane_zip)
    convert_selection(args.output, selections)


if __name__ == "__main__":
    main()
