"""Reproduce the S1-05 candidate selection from the original team ZIPs."""

import codecs
import json
import random
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path, PurePosixPath
from typing import BinaryIO, TypedDict
from zipfile import ZipFile, ZipInfo

from src.convert_bdd import TIME, WEATHER, lane_paths
from src.convert_culane import clip_image

BDD_IMAGES = "bdd100k/bdd100k/images/100k"
BDD_LABELS = "bdd100k_labels_release/bdd100k/labels"
CULANE_LISTS = "CULane/list/list"
SEED = 20261226
BDD_TARGETS = {"train": 7400, "val": 1600}
CULANE_TARGETS = {
    "train": ("driver_161_90frame", 4600),
    "val": ("driver_23_30frame", 600),
    "test": ("driver_37_30frame", 800),
}


class Selection(TypedDict):
    images: list[tuple[str, str]]
    members: list[str]
    label_screening_exclusions: dict[str, dict[str, int]]


def bdd_label_path(split: str) -> str:
    return f"{BDD_LABELS}/bdd100k_labels_images_{split}.json"


def iter_frames(stream: BinaryIO) -> Iterator[dict]:
    """Read the BDD JSON array incrementally."""
    decoder = json.JSONDecoder()
    reader = codecs.getreader("utf-8-sig")(stream)
    chunk_size = 512 * 1024
    buffer = reader.read(chunk_size).lstrip()
    if not buffer.startswith("["):
        raise ValueError("Expected an array of BDD100K frames")
    position = 1
    while True:
        while position < len(buffer) and buffer[position] in " \t\r\n,":
            position += 1
        if position < len(buffer) and buffer[position] == "]":
            return
        try:
            frame, position = decoder.raw_decode(buffer, position)
        except ValueError:
            more = reader.read(chunk_size)
            if not more:
                raise ValueError("Truncated BDD100K JSON") from None
            buffer = buffer[position:] + more
            position = 0
            continue
        yield frame


def bdd_image_pool(archive: ZipFile, split: str) -> dict[str, ZipInfo]:
    images = sorted(
        (info for info in archive.infolist()
         if info.filename.startswith(f"{BDD_IMAGES}/{split}/") and info.filename.endswith(".jpg")),
        key=lambda info: info.header_offset,
    )
    block_size, fraction = (500, 0.27) if split == "train" else (300, 0.40)
    # The recorded selection sampled spaced blocks in physical ZIP order.
    return {
        PurePosixPath(info.filename).name: info
        for index, start in enumerate(range(0, len(images), block_size))
        if int((index + 1) * fraction) > int(index * fraction)
        for info in images[start:start + block_size]
    }


def select_bdd_frames(archive: ZipFile, split: str) -> tuple[list[tuple[str, str]], list[dict], dict[str, int]]:
    pool = bdd_image_pool(archive, split)
    buckets = defaultdict(list)
    seen = set()
    excluded = Counter()
    with archive.open(bdd_label_path(split)) as labels:
        for frame in iter_frames(labels):
            name = frame["name"]
            if name not in pool or name in seen:
                continue
            seen.add(name)
            if frame.get("labels") is None:
                excluded["missing labels"] += 1
                continue
            markings = [
                label for label in frame["labels"]
                if label["category"].startswith("lane") or label["category"] in ("crosswalk", "road curb")
            ]
            try:
                has_lanes = bool(list(lane_paths(markings, "parallel")))
            except (KeyError, ValueError) as error:
                excluded[str(error)] += 1
                continue
            attributes = frame.get("attributes") or {}
            condition = (
                TIME.get(attributes.get("timeofday"), "unknown"),
                WEATHER.get(attributes.get("weather"), "unknown"),
                has_lanes,
            )
            selected_frame = {"name": name, "attributes": attributes, "labels": markings}
            if frame.get("videoName"):
                selected_frame["videoName"] = frame["videoName"]
            buckets[condition].append(selected_frame)

    rng = random.Random(SEED if split == "train" else SEED + 1)
    selected = []
    if split == "train":
        for (time, weather, has_lanes), bucket in sorted(buckets.items()):
            rng.shuffle(bucket)
            if time == "night" or weather in {"rain", "fog", "snow"}:
                retain = min(len(bucket), 80 if has_lanes else 20)
                selected.extend(bucket[:retain])
                del bucket[:retain]
    remaining = [frame for bucket in buckets.values() for frame in bucket]
    rng.shuffle(remaining)
    goal = BDD_TARGETS[split]
    selected += remaining[:max(0, goal - len(selected))]
    if len(selected) != goal:
        raise ValueError(f"BDD100K {split} selection yielded {len(selected)} frames for a target of {goal}")
    images = [(pool[frame["name"]].filename, split) for frame in selected]
    return images, selected, dict(excluded)


def select_bdd(archive: ZipFile) -> tuple[Selection, dict[str, list[dict]]]:
    images = []
    frames = {}
    exclusions = {}
    for split in BDD_TARGETS:
        selected, frames[split], exclusions[split] = select_bdd_frames(archive, split)
        images.extend(selected)
    return {"images": images, "members": [name for name, _ in images], "label_screening_exclusions": exclusions}, frames


def culane_clip_image(name: str) -> Path:
    return clip_image(Path(name).relative_to("CULane"))


def closest_whole_clips(groups: list[list[tuple[str, str]]], target: int) -> list[tuple[str, str]]:
    """Choose whole clips at the closest attainable frame count."""
    if not groups:
        raise ValueError("No eligible CULane clips for selection")
    choices = {0: ()}
    limit = target + max(map(len, groups))
    for index, group in enumerate(groups):
        for subtotal, indices in tuple(choices.items()):
            total = subtotal + len(group)
            if total <= limit and total not in choices:
                choices[total] = (*indices, index)
    count = min((count for count in choices if count), key=lambda count: (abs(count - target), count < target, count))
    return [row for index in choices[count] for row in groups[index]]


def select_culane(archive: ZipFile) -> Selection:
    members = {info.filename: info for info in archive.infolist() if not info.is_dir()}
    memberships = {}
    clip_memberships = defaultdict(set)
    for split in CULANE_TARGETS:
        lines = archive.read(f"{CULANE_LISTS}/{split}.txt").decode("utf-8-sig").splitlines()
        memberships[split] = {line.split()[0].lstrip("/") for line in lines if line.strip()}
        for image in memberships[split]:
            clip_memberships[image.rpartition("/")[0]].add(split)

    images = []
    annotations = []
    for split, (driver, target) in CULANE_TARGETS.items():
        groups = defaultdict(list)
        for name in members:
            if not name.startswith(f"CULane/{driver}/") or not name.endswith(".jpg"):
                continue
            relative = culane_clip_image(name)
            if relative.as_posix() not in memberships[split] or clip_memberships[relative.parent.as_posix()] != {split}:
                continue
            corrected = f"CULane/annotations_new/{relative.with_suffix('.lines.txt').as_posix()}"
            sibling = name.removesuffix(".jpg") + ".lines.txt"
            annotation = corrected if corrected in members else sibling
            if annotation in members:
                groups[relative.parent.as_posix()].append((name, annotation))
        candidates = list(groups.values())
        random.Random(SEED + len(split)).shuffle(candidates)
        for image, annotation in closest_whole_clips(candidates, target):
            images.append((image, split))
            annotations.append(annotation)

    scenarios = sorted(name for name in members if name.startswith(f"{CULANE_LISTS}/test_split/") and name.endswith(".txt"))
    split_lists = [f"{CULANE_LISTS}/{split}.txt" for split in CULANE_TARGETS]
    return {
        "images": images,
        "members": [name for name, _ in images] + annotations + scenarios + split_lists,
        "label_screening_exclusions": {},
    }
