"""Tests for the C7 lane metrics, with counts worked out by hand."""
import math
import pathlib

import cv2
import numpy as np
import pytest

from src.metrics import confusion, dice, lane_iou, precision, recall

SAMPLES = pathlib.Path(__file__).resolve().parents[1] / "samples"


def u8(rows):
    return np.array(rows, np.uint8)


def test_hand_computed_counts_and_ratios():
    gt = u8([[1, 1, 1, 0],
             [0, 0, 0, 0]])
    pred = u8([[1, 1, 0, 1],
               [1, 1, 0, 0]])
    tp, fp, fn = confusion(pred, gt)
    assert (tp, fp, fn) == (2, 3, 1)
    assert lane_iou(tp, fp, fn) == pytest.approx(2 / 6)
    assert dice(tp, fp, fn) == pytest.approx(4 / 8)
    assert precision(tp, fp) == pytest.approx(2 / 5)
    assert recall(tp, fn) == pytest.approx(2 / 3)


def test_ignored_pixels_are_excluded():
    gt = u8([[255, 255, 1, 0]])
    pred = u8([[1, 0, 1, 0]])
    assert confusion(pred, gt) == (1, 0, 0)


def test_custom_ignore_value():
    assert confusion(u8([[1, 1]]), u8([[7, 1]]), ignore=7) == (1, 0, 0)


def test_all_ignored_gives_zero_counts():
    assert confusion(u8([[1, 0]]), u8([[255, 255]])) == (0, 0, 0)


def test_bool_prediction_is_accepted():
    assert confusion(np.array([[True, False]]), u8([[1, 1]])) == (1, 0, 1)


def test_counts_are_plain_ints():
    assert all(type(n) is int for n in confusion(u8([[1]]), u8([[1]])))


def test_zero_denominators_are_nan():
    assert math.isnan(lane_iou(0, 0, 0))
    assert math.isnan(dice(0, 0, 0))
    assert math.isnan(precision(0, 0))
    assert math.isnan(recall(0, 0))


def test_one_sided_errors_score_zero_not_nan():
    # Lanes predicted on a lane-free image: IoU and precision are 0, recall undefined.
    assert lane_iou(0, 5, 0) == dice(0, 5, 0) == precision(0, 5) == 0.0
    assert math.isnan(recall(0, 0))
    # Every lane missed: IoU and recall are 0, precision undefined.
    assert lane_iou(0, 0, 5) == dice(0, 0, 5) == recall(0, 5) == 0.0
    assert math.isnan(precision(0, 0))


def test_group_score_comes_from_summed_counts():
    # A large good image and a tiny bad one: micro IoU is not the mean of per-image IoUs.
    big, small = (90, 5, 5), (0, 1, 1)
    summed = [a + b for a, b in zip(big, small)]
    assert lane_iou(*summed) == pytest.approx(90 / 102)
    assert lane_iou(*summed) != pytest.approx((lane_iou(*big) + lane_iou(*small)) / 2)


def test_matches_pixel_by_pixel_count_on_random_masks():
    rng = np.random.default_rng(0)
    pred = rng.integers(0, 2, (37, 53), dtype=np.uint8)
    gt = rng.choice(u8([0, 1, 255]), (37, 53))
    pairs = [(p, g) for p, g in zip(pred.ravel().tolist(), gt.ravel().tolist()) if g != 255]
    assert confusion(pred, gt) == (pairs.count((1, 1)), pairs.count((1, 0)), pairs.count((0, 1)))


@pytest.mark.parametrize("path", sorted(SAMPLES.glob("masks/*/*.png")), ids=lambda p: p.stem)
def test_perfect_prediction_on_samples(path):
    gt = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    tp, fp, fn = confusion((gt == 1).astype(np.uint8), gt)
    assert (tp, fp, fn) == (int((gt == 1).sum()), 0, 0)


@pytest.mark.parametrize("pred, gt", [
    (u8([[1, 0]]), u8([[1], [0]])),                            # shape mismatch
    (np.zeros((2, 2, 3), np.uint8), np.zeros((2, 2, 3), np.uint8)),  # 3-channel read
    (u8([[255, 0]]), u8([[1, 0]])),                            # prediction saved as 0/255
    (u8([[1, 0]]), u8([[128, 0]])),                            # unexpected value in gt
    (np.array([[0.7, 0.2]]), u8([[1, 0]])),                    # probabilities, not classes
])
def test_bad_input_is_rejected(pred, gt):
    with pytest.raises(ValueError):
        confusion(pred, gt)
