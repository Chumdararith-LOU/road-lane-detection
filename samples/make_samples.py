"""Synthetic sample generator — NOT the project's mask renderer (that is src/masks.py, Phayuk, S1-06).

Creates 6 synthetic road scenes in the shared formats (docs/INTERFACES.md C1–C3) so every
member can develop without real data. Run from the repo root:  python samples/make_samples.py
"""
import csv, json, pathlib

import cv2
import numpy as np

OUT = pathlib.Path(__file__).resolve().parent
DST_W, DST_H, THICK = 640, 360, 5
SCENES = [  # id, split, (w, h), time, weather, style
    ("syn_0001", "train", (1280, 720), "day", "clear", "solid"),
    ("syn_0002", "train", (1280, 720), "day", "overcast", "dashed_noise"),
    ("syn_0003", "train", (1280, 720), "night", "unknown", "night"),
    ("syn_0004", "train", (1280, 720), "day", "clear", "no_lanes"),
    ("syn_0005", "val", (1640, 590), "dawn_dusk", "rain", "solid"),
    ("syn_0006", "test", (1280, 720), "day", "fog", "fog"),
]


def scene(w, h, style, rng):
    img = np.full((h, w, 3), (170, 200, 220) if style != "night" else (25, 20, 15), np.uint8)  # sky
    road = np.array([[0, h], [w, h], [int(w * .56), int(h * .5)], [int(w * .44), int(h * .5)]], np.int32)
    cv2.fillPoly(img, [road], (90, 90, 90) if style != "night" else (35, 35, 35))
    lanes = [] if style == "no_lanes" else [
        [[w * .2, h], [w * .47, h * .5]], [[w * .8, h], [w * .53, h * .5]]]
    color = (230, 230, 230) if style != "night" else (150, 150, 150)
    for (x0, y0), (x1, y1) in lanes:
        if style.startswith("dashed"):
            for t in np.arange(0, 1, .2):
                p = lambda s: (int(x0 + (x1 - x0) * s), int(y0 + (y1 - y0) * s))
                cv2.line(img, p(t), p(t + .1), color, max(3, w // 120))
        else:
            cv2.line(img, (int(x0), int(y0)), (int(x1), int(y1)), color, max(3, w // 120))
    if "noise" in style:
        img = np.clip(img + rng.normal(0, 12, img.shape), 0, 255).astype(np.uint8)
    if style == "fog":
        img = cv2.addWeighted(img, .45, np.full_like(img, 210), .55, 0)
    return img, [[[round(x, 1), round(y, 1)] for x, y in lane] for lane in lanes]


def letterbox_pair(img, lanes, w, h):
    s = min(DST_W / w, DST_H / h)
    nw, nh = round(w * s), round(h * s)
    px, py = (DST_W - nw) // 2, (DST_H - nh) // 2
    canvas = np.full((DST_H, DST_W, 3), 114, np.uint8)
    canvas[py:py + nh, px:px + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    mask = np.full((DST_H, DST_W), 255, np.uint8)
    mask[py:py + nh, px:px + nw] = 0
    for lane in lanes:
        pts = np.array([[x * s + px, y * s + py] for x, y in lane], np.int32)
        cv2.polylines(mask, [pts], False, 1, THICK, cv2.LINE_8)
    return canvas, mask, s, px, py


def main():
    rng = np.random.default_rng(0)
    ann, rows = [], []
    for i, (sid, split, (w, h), time, weather, style) in enumerate(SCENES, 1):
        img, lanes = scene(w, h, style, rng)
        out_img, mask, s, px, py = letterbox_pair(img, lanes, w, h)
        for sub, arr, ext in (("images", out_img, "jpg"), ("masks", mask, "png")):
            (OUT / sub / split).mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(OUT / sub / split / f"{sid}.{ext}"), arr)
        seq = f"syn_seq_{i:02d}"
        ann.append({"image_id": sid, "source": "synthetic", "orig_path": f"synthetic/{sid}.png", "sequence_id": seq,
                    "width": w, "height": h, "lanes": lanes, "label_status": "labeled", "time": time,
                    "weather": weather, "raw_category": style})
        rows.append([sid, split, "synthetic", seq, time, weather, int((mask == 1).any()), "labeled", style,
                     w, h, round(s, 6), px, py])
    (OUT / "annotations.jsonl").write_text("".join(json.dumps(a) + "\n" for a in ann))
    with open(OUT / "manifest.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["image_id", "split", "source", "sequence_id", "time", "weather", "has_lanes", "label_status",
                     "raw_category", "orig_w", "orig_h", "scale", "pad_x", "pad_y"])
        wr.writerows(rows)
    (OUT / "data.yaml").write_text("path: samples\ntrain: images/train\nval: images/val\ntest: images/test\n"
                                   "masks_dir: masks\nnames:\n  0: background\n  1: lane\n")


if __name__ == "__main__":
    main()
