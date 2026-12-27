"""Tests for letterbox and render_mask (docs/INTERFACES.md C4, docs/DATA_POLICY.md)."""
import csv
import json
import pathlib

import cv2
import numpy as np
import pytest

from src.masks import letterbox, render_mask

S = pathlib.Path(__file__).resolve().parents[1] / "samples"


@pytest.mark.parametrize("w,h,scale,pad_x,pad_y", [
    (1280, 720, 0.5, 0, 0),              # BDD100K
    (1640, 590, 640 / 1640, 0, 65),      # CULane: bars above and below
    (400, 400, 0.9, 140, 0),             # square: bars left and right
    (320, 180, 2.0, 0, 0),               # smaller than the target
])
def test_letterbox_geometry(w, h, scale, pad_x, pad_y):
    out, s, px, py = letterbox(np.full((h, w, 3), 200, np.uint8))
    assert out.shape == (360, 640, 3) and out.dtype == np.uint8
    assert s == pytest.approx(scale) and (px, py) == (pad_x, pad_y)
    is_pad = (out == 114).all(axis=2)
    assert is_pad[:py].all() and is_pad[:, :px].all()
    assert (out[180, 320] == 200).all()


def test_mask_padding_matches_image_padding():
    img, *_ = letterbox(np.full((590, 1640, 3), 200, np.uint8))
    mask = render_mask([], (1640, 590))
    np.testing.assert_array_equal(mask == 255, (img == 114).all(axis=2))


def test_no_lanes_gives_background_only():
    mask = render_mask([], (1280, 720))
    assert mask.shape == (360, 640) and mask.dtype == np.uint8 and not mask.any()


def test_line_position_and_thickness():
    mask = render_mask([[[640, 0], [640, 720]]], (1280, 720))
    assert np.flatnonzero(mask[180]).tolist() == [318, 319, 320, 321, 322]


@pytest.mark.parametrize("end", [(500, 180), (450, 280), (420, 280), (320, 330)])
def test_width_is_about_5px_at_any_angle(end):
    p, q = np.array([140, 60]), np.array(end)
    mask = render_mask([[p.tolist(), q.tolist()]], (640, 360))
    direction = (q - p) / np.linalg.norm(q - p)
    yy, xx = np.mgrid[:360, :640]
    along = (xx - p[0]) * direction[0] + (yy - p[1]) * direction[1]
    assert mask[(along > 50) & (along < 250)].sum() / 200 == pytest.approx(5, abs=0.8)


def test_lane_never_spills_into_padding():
    lanes = [[[0, 589], [1639, 589]], [[-300, 700], [2000, -100]]]  # bottom edge; partly outside
    mask = render_mask(lanes, (1640, 590))
    empty = render_mask([], (1640, 590))
    np.testing.assert_array_equal(mask == 255, empty == 255)
    assert set(np.unique(mask)) == {0, 1, 255}


def test_single_point_lane_is_skipped():
    assert not render_mask([[[100, 100]], []], (1280, 720)).any()


def test_image_and_mask_stay_aligned():
    """Paint a line on the photo itself; after letterboxing it must sit under the mask line."""
    img = np.zeros((590, 1640, 3), np.uint8)
    cv2.line(img, (300, 580), (900, 100), (255, 255, 255), 3)
    out, *_ = letterbox(img)
    mask = render_mask([[[300, 580], [900, 100]]], (1640, 590))
    bright = (out > 130).all(axis=2)
    assert bright.any() and (mask[bright] == 1).all()


def test_bad_size_is_rejected():
    with pytest.raises(ValueError):
        render_mask([], (0, 720))


def test_agrees_with_synthetic_samples():
    split = {r["image_id"]: r["split"] for r in csv.DictReader((S / "manifest.csv").open())}
    for line in (S / "annotations.jsonl").read_text().splitlines():
        a = json.loads(line)
        ref = cv2.imread(str(S / "masks" / split[a["image_id"]] / f"{a['image_id']}.png"), cv2.IMREAD_UNCHANGED)
        mask = render_mask(a["lanes"], (a["width"], a["height"]))
        # The generator uses cv2 thickness=5 (about 7 px wide) and spills into the padding, so compare
        # position, not exact pixels: each line must lie within a few pixels of the other.
        valid = mask != 255
        ours, theirs = ((m == 1).astype(np.uint8) for m in (mask, ref))
        near = np.ones((7, 7), np.uint8)
        assert not (ours & (cv2.dilate(theirs, near) == 0) & valid).any(), a["image_id"]
        assert not (theirs & (cv2.dilate(ours, near) == 0) & valid).any(), a["image_id"]
