"""Lab: add photos from one more CULane driver to training, read straight out of CULane.zip with rclone.

    python -m tools.fetch_driver --remote REMOTE:path/CULane.zip           look only, no photos
    python -m tools.fetch_driver --remote REMOTE:path/CULane.zip --fetch   download, label, write the split list

Then build with --annotations data/driver182/annotations --splits data/driver182/splits.csv
--raw-root data/final-clean/raw.
"""
import argparse
import csv
import io
import json
import shutil
import subprocess
import time
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from src.annotations import write_annotations
from src.convert_culane import convert

DRIVER = "driver_182_30frame"
BASE = Path("data/final-clean")
OUT = Path("data/driver182")
SLACK = 1024  # room for the local ZIP header's extra field
MAX_GAP, MAX_BLOCK = 128 * 1024, 4 * 1024 * 1024  # nearby files share one request


def rclone(*args: str) -> bytes:
    return subprocess.run(["rclone", *args], check=True, stdout=subprocess.PIPE).stdout


def read_range(remote: str, offset: int, count: int) -> bytes:
    for attempt in range(5):
        try:
            data = rclone("cat", remote, "--offset", str(offset), "--count", str(count))
            if len(data) == count:
                return data
        except subprocess.CalledProcessError:
            pass
        time.sleep(2 ** attempt)
    raise OSError(f"Could not read {remote} at {offset}; run again to resume")


class RemoteFile(io.RawIOBase):
    """Just enough of a file for ZipFile to read the file list."""

    def __init__(self, remote: str):
        self.remote, self.pos = remote, 0
        self.size = json.loads(rclone("lsjson", remote))[0]["Size"]

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, count=-1):
        if count < 0 or count > self.size - self.pos:
            count = self.size - self.pos
        data = read_range(self.remote, self.pos, count) if count else b""
        self.pos += len(data)
        return data


def choose(names: list[str], count: int) -> dict[str, Path]:
    """Pick labelled photos evenly across the driver's clips; map ZIP name to its place under raw/."""
    listed = set(names)
    photos = sorted(
        n for n in names
        if f"/{DRIVER}/" in f"/{n}" and n.endswith(".jpg") and n[:-4] + ".lines.txt" in listed
    )
    if not photos:
        return {}
    count = min(count, len(photos))
    wanted = {}
    for photo in (photos[i * len(photos) // count] for i in range(count)):
        clip, name = photo.split("/")[-2:]
        target = Path("CULane", DRIVER, DRIVER, clip, name)
        wanted[photo] = target
        wanted[photo[:-4] + ".lines.txt"] = target.with_suffix(".lines.txt")
    # CULane ships corrected labels for some photos in annotations_new; the converter prefers them.
    corrected = {n.split("annotations_new/")[1]: n for n in listed if "annotations_new/" in n}
    for target in list(wanted.values()):
        if target.suffix == ".txt":
            key = f"{DRIVER}/{target.parent.name}/{target.name}"
            if key in corrected:
                wanted[corrected[key]] = Path("CULane/annotations_new", key)
    return wanted


def blocks_of(members: list, size: int) -> list:
    blocks = []
    for info, target in sorted(members, key=lambda m: m[0].header_offset):
        start = info.header_offset
        end = min(start + 30 + len(info.filename.encode()) + SLACK + info.compress_size, size)
        if blocks and start - blocks[-1][1] <= MAX_GAP and end - blocks[-1][0] <= MAX_BLOCK:
            blocks[-1][1] = max(blocks[-1][1], end)
            blocks[-1][2].append((info, target))
        else:
            blocks.append([start, end, [(info, target)]])
    return blocks


def unpack(info, raw: bytes) -> bytes:
    """Turn bytes starting at a member's local header into the checked file."""
    if raw[:4] != b"PK\x03\x04":
        raise ValueError(f"Bad ZIP header: {info.filename}")
    start = 30 + int.from_bytes(raw[26:28], "little") + int.from_bytes(raw[28:30], "little")
    data = raw[start:start + info.compress_size]
    if info.compress_type == ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    elif info.compress_type != ZIP_STORED:
        raise ValueError(f"Unsupported compression: {info.filename}")
    if len(data) != info.file_size or zlib.crc32(data) != info.CRC:
        raise ValueError(f"Damaged data: {info.filename}")
    return data


def fetch_block(remote: str, block: list) -> int:
    start, end, members = block
    raw = read_range(remote, start, end - start)
    for info, target in members:
        data = unpack(info, raw[info.header_offset - start:])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return len(members)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--remote", required=True, help="rclone path of CULane.zip")
    parser.add_argument("--count", type=int, default=2000, help="photos to add")
    parser.add_argument("--fetch", action="store_true", help="download; without it, only report")
    args = parser.parse_args()

    print("reading the ZIP file list", flush=True)
    stream = RemoteFile(args.remote)
    with ZipFile(stream) as archive:
        names = archive.namelist()
        wanted = choose(names, args.count)
        members = [(archive.getinfo(name), BASE / "raw" / target) for name, target in wanted.items()]
    if not members:
        drivers = sorted({p for n in names for p in n.split("/")[:-1] if p.startswith("driver_")})
        raise SystemExit(f"No labelled {DRIVER} photos in the ZIP. Drivers listed: {drivers}")
    photos = [t for _, t in members if t.suffix == ".jpg"]
    print(f"{len(photos):,} photos from {len({t.parent for t in photos}):,} clips, "
          f"{sum(i.compress_size for i, _ in members) / 1e6:,.0f} MB with labels")
    if not args.fetch:
        print("nothing downloaded; add --fetch to download")
        return

    missing = [
        (i, t) for i, t in members
        if not (t.is_file() and t.stat().st_size == i.file_size and zlib.crc32(t.read_bytes()) == i.CRC)
    ]
    blocks = blocks_of(missing, stream.size)
    total = sum(end - start for start, end, _ in blocks)
    print(f"{len(missing):,} files to fetch, {total / 1e6:,.0f} MB in {len(blocks):,} requests", flush=True)
    done, shown, started = 0, 0.0, time.time()
    with ThreadPoolExecutor(8) as pool:
        for job in as_completed([pool.submit(fetch_block, args.remote, b) for b in blocks]):
            done += job.result()
            if time.time() - shown > 10 or done == len(missing):
                shown = time.time()
                print(f"  {done:,}/{len(missing):,} after {(shown - started) / 60:.1f} min", flush=True)

    # Labels: the current ones plus the new driver, then the current split list plus the new photos as train.
    annotations = OUT / "annotations"
    annotations.mkdir(parents=True, exist_ok=True)
    for path in (BASE / "annotations").glob("*.jsonl"):
        shutil.copy(path, annotations / path.name)
    raw = (BASE / "raw").resolve()
    ids = {t.as_posix() for t in photos}
    new = [r for r in convert(raw, raw / "CULane", [DRIVER]) if (BASE / "raw" / r["orig_path"]).as_posix() in ids]
    write_annotations(annotations / "culane_driver182.jsonl", new)
    with (BASE / "selection.csv").open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    rows += [{"image_id": r["image_id"], "upstream_split": "train"} for r in new]
    with (OUT / "splits.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, ("image_id", "upstream_split"), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{OUT / 'splits.csv'}: {len(rows):,} photos, {len(new):,} of them new")


if __name__ == "__main__":
    main()
