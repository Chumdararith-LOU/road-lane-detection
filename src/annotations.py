"""Shared image and JSONL handling for the C1 dataset converters."""

import json
from argparse import ArgumentParser
from collections.abc import Iterable
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import yaml


def add_raw_root_argument(parser: ArgumentParser) -> None:
    parser.add_argument("--raw-root", type=Path, help="Override raw_data_root in configs/local.yaml")


def raw_data_root(parser: ArgumentParser, override: Path | None) -> Path:
    """Resolve the raw data root using the converter flag or the local config."""
    if override is not None:
        return override.resolve()
    config_path = Path("configs/local.yaml")
    if not config_path.is_file():
        parser.error("provide --raw-root or set raw_data_root in configs/local.yaml")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8-sig")) or {}
    if not config.get("raw_data_root"):
        parser.error("set raw_data_root in configs/local.yaml or provide --raw-root")
    return Path(config["raw_data_root"]).resolve()


def image_size(path: Path) -> tuple[int, int]:
    """Read width and height in stored pixel orientation, including on Windows."""
    data = np.fromfile(path, dtype=np.uint8)
    if data.size:
        image = cv2.imdecode(data, cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if image is not None:
            return image.shape[1], image.shape[0]
    raise ValueError(f"Cannot decode image: {path}")


def write_annotations(output: Path, records: Iterable[dict]) -> None:
    """Publish a complete C1 file and report label coverage."""
    output.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    labeled = empty = missing = 0
    file = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=output.parent, delete=False
    )
    temporary_path = Path(file.name)
    try:
        with file:
            for record in records:
                image_id = record["image_id"]
                if image_id in seen:
                    raise ValueError(f"Duplicate image ID: {image_id}")
                seen.add(image_id)
                if record["label_status"] == "missing":
                    missing += 1
                else:
                    labeled += 1
                    empty += not record["lanes"]
                file.write(json.dumps(record, allow_nan=False) + "\n")
            if not seen:
                raise ValueError("No input images matched the selection")
        temporary_path.replace(output)
    finally:
        temporary_path.unlink(missing_ok=True)

    print(f"{output}: {labeled} labeled ({empty} empty), {missing} missing")
