"""Lane segmentation metrics (C7). Micro-average from summed counts; gt == 255 is ignored.

Owner: Phak — card S1-08. Contracts: docs/INTERFACES.md.

For a group of images, sum tp, fp and fn over all its images first, then call the
ratio functions once on the sums. Do not average per-image ratios.

A ratio with a zero denominator is undefined and returned as NaN, so that "nothing
to measure" is never mistaken for a score of 0 or 1. Aggregate counts, not ratios,
and NaN only appears when a whole group gives nothing to measure.
"""
import math

import numpy as np


def confusion(pred: np.ndarray, gt: np.ndarray, ignore: int = 255) -> tuple[int, int, int]:
    """Return (tp, fp, fn) pixel counts for the lane class (1).

    Args:
        pred: HxW predicted class map with values {0, 1}.
        gt: HxW ground-truth mask with values {0, 1, ignore}, same shape as pred.
        ignore: ground-truth value whose pixels are excluded from all counts.

    Raises:
        ValueError: if the shapes differ or are not 2-D, or a mask holds other values.
            This catches masks saved as 0/255 and 3-channel image reads.
    """
    if pred.ndim != 2 or pred.shape != gt.shape:
        raise ValueError(f"pred and gt must be 2-D with equal shapes, got {pred.shape} and {gt.shape}")
    if not np.isin(pred, (0, 1)).all():
        raise ValueError("pred must contain only 0 and 1")
    if not np.isin(gt, (0, 1, ignore)).all():
        raise ValueError(f"gt must contain only 0, 1 and {ignore}")

    valid = gt != ignore
    pred_lane = (pred == 1) & valid
    gt_lane = (gt == 1) & valid
    tp = int(np.count_nonzero(pred_lane & gt_lane))
    fp = int(np.count_nonzero(pred_lane)) - tp
    fn = int(np.count_nonzero(gt_lane)) - tp
    return tp, fp, fn


def _ratio(numerator: int, denominator: int) -> float:
    """numerator / denominator, or NaN when the denominator is zero."""
    return numerator / denominator if denominator else math.nan


def lane_iou(tp: int, fp: int, fn: int) -> float:
    """tp / (tp + fp + fn). NaN if there is no lane pixel in either mask."""
    return _ratio(tp, tp + fp + fn)


def dice(tp: int, fp: int, fn: int) -> float:
    """2tp / (2tp + fp + fn) (equals F1). NaN if there is no lane pixel in either mask."""
    return _ratio(2 * tp, 2 * tp + fp + fn)


def precision(tp: int, fp: int) -> float:
    """tp / (tp + fp). NaN if no lane pixel was predicted."""
    return _ratio(tp, tp + fp)


def recall(tp: int, fn: int) -> float:
    """tp / (tp + fn). NaN if the ground truth has no lane pixel."""
    return _ratio(tp, tp + fn)
