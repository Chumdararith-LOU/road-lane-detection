"""Extract selected images and their C1 annotations from local project data."""

import argparse
import binascii
import csv
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

from src.prepare_candidate import write_bytes


def image_destination(root: Path, name: str) -> Path:
    """Resolve a selected JPEG path inside the raw image folder."""
    relative = Path(name)
    target = (root / relative).resolve()
    if relative.drive or relative.root or relative.suffix.lower() != ".jpg" or not target.is_relative_to(root):
        raise ValueError(f"Unexpected image path in the selection: {name}")
    return target


def select_annotations(selection: list[dict], candidate_dir: Path) -> bytes:
    """Read the selected rows from the locally converted candidate labels."""
    wanted = {row["image_id"]: row["orig_path"] for row in selection}
    records = {}
    source = selection[0]["source"]
    with (candidate_dir / f"{source}.jsonl").open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            image_id = row["image_id"]
            if image_id not in wanted:
                continue
            if row["orig_path"] != wanted[image_id] or row["label_status"] != "labeled" or row["source"] != source:
                raise ValueError(f"Unexpected annotation for {image_id}")
            records[image_id] = line.rstrip("\r\n")
    if set(records) != set(wanted):
        raise ValueError(f"Missing {source} records. Generate the S1-05 annotations from the original archives first.")
    return "".join(records[row["image_id"]] + "\n" for row in selection).encode("utf-8")


def extract_images(archive: ZipFile, selection: list[dict], raw_root: Path) -> int:
    """Extract selected JPEGs, reusing files that match the archive checksums."""
    members = [(archive.getinfo(row["orig_path"]), image_destination(raw_root, row["orig_path"])) for row in selection]
    extracted = 0
    for member, target in sorted(members, key=lambda item: item[0].header_offset):
        if target.is_file() and target.stat().st_size == member.file_size:
            if binascii.crc32(target.read_bytes()) == member.CRC:
                continue
        write_bytes(target, archive.read(member))
        extracted += 1
    return extracted


def main() -> None:
    """Materialize the cleaning selection as individual image and JSONL files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bdd-zip", type=Path, required=True)
    parser.add_argument("--culane-zip", type=Path, required=True)
    parser.add_argument("--selection", type=Path, default=Path("data/final-clean/selection.csv"))
    parser.add_argument("--raw-root", type=Path, default=Path("data/final-clean/raw"))
    parser.add_argument("--candidate-annotations", type=Path, default=Path("data/s1-05/annotations"))
    parser.add_argument("--output", type=Path, default=Path("data/final-clean/annotations"))
    args = parser.parse_args()
    archives = {"bdd100k": args.bdd_zip, "culane": args.culane_zip}
    selection = defaultdict(list)
    seen = set()
    with args.selection.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            source, split, image_id = row["source"], row["upstream_split"], row["image_id"]
            if source not in archives or split not in {"train", "val"} or image_id in seen:
                raise ValueError("Unexpected source, split, or duplicate image in the cleaning selection")
            seen.add(image_id)
            selection[source].append(row)
    if selection.keys() != archives.keys():
        raise ValueError("Provide selections for both BDD100K and CULane")
    if args.output.resolve() == args.candidate_annotations.resolve():
        raise ValueError("Use a separate output folder for the filtered annotations")

    labels = {source: select_annotations(rows, args.candidate_annotations) for source, rows in selection.items()}
    raw_root = args.raw_root.resolve()
    for source, rows in selection.items():
        with ZipFile(archives[source]) as archive:
            added = extract_images(archive, rows, raw_root)
        write_bytes(args.output / f"{source}.jsonl", labels[source])
        print(f"{source}: {len(rows):,} verified images ({added:,} newly extracted)")


if __name__ == "__main__":
    main()
