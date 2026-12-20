"""Lane segmentation metrics (C7). Micro-average from summed counts; gt == 255 is ignored.

Owner: Phak — card S1-08. Contracts: docs/INTERFACES.md.
Skeleton only: implementation is the owner's work.
"""
import numpy as np


def confusion(pred: np.ndarray, gt: np.ndarray, ignore: int = 255) -> tuple[int, int, int]:
    """Return (tp, fp, fn) for the lane class (1)."""
    raise NotImplementedError("TODO(Phak, S1-08)")


def lane_iou(tp: int, fp: int, fn: int) -> float:
    """tp / (tp + fp + fn)."""
    raise NotImplementedError("TODO(Phak, S1-08)")


def dice(tp: int, fp: int, fn: int) -> float:
    """2tp / (2tp + fp + fn) (equals F1)."""
    raise NotImplementedError("TODO(Phak, S1-08)")


def precision(tp: int, fp: int) -> float:
    """tp / (tp + fp)."""
    raise NotImplementedError("TODO(Phak, S1-08)")


def recall(tp: int, fn: int) -> float:
    """tp / (tp + fn)."""
    raise NotImplementedError("TODO(Phak, S1-08)")
