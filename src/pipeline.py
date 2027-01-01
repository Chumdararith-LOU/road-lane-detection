"""Shared inference pipeline used by the app and the benchmark (C6).

Owner: Seyla — card S2-03. Contracts: docs/INTERFACES.md.
"""
from time import perf_counter
from typing import Protocol

import cv2
import numpy as np

from src import enhance as image_enhancement

DEFAULT_OVERLAY_ALPHA = 0.45


class LanePredictor(Protocol):
    """The C5 prediction methods used by the shared pipeline."""

    def predict(self, img_bgr: np.ndarray) -> np.ndarray: ...

    def predict_proba(self, img_bgr: np.ndarray) -> np.ndarray | None: ...


class EnhancementUnavailable(NotImplementedError):
    """The selected enhancement is unavailable in the C4 implementation."""


def build_overlay(
    img_bgr: np.ndarray,
    mask: np.ndarray,
    color_bgr: tuple[int, int, int] = (80, 230, 80),
    alpha: float = DEFAULT_OVERLAY_ALPHA,
) -> np.ndarray:
    """Blend lane pixels over a copy of the BGR image."""
    overlay = img_bgr.copy()
    lane_pixels = mask == 1
    if not lane_pixels.any():
        return overlay
    painted = overlay.copy()
    painted[lane_pixels] = color_bgr
    return cv2.addWeighted(painted, alpha, overlay, 1.0 - alpha, 0.0)


def run(
    img_bgr: np.ndarray,
    method: str,
    params: dict,
    predictor: LanePredictor,
    threshold: float = 0.5,
) -> dict:
    """Enhance a BGR image, predict lanes, and return the timed C6 result."""
    if (
        not isinstance(img_bgr, np.ndarray)
        or img_bgr.ndim != 3
        or img_bgr.shape[2] != 3
        or img_bgr.dtype != np.uint8
        or not img_bgr.size
    ):
        raise ValueError("Expected a nonempty HxWx3 uint8 BGR image")
    if method not in image_enhancement.METHODS:
        raise ValueError(f"Unknown enhancement method: {method!r}")

    started = perf_counter()
    enhanced = img_bgr.copy()
    if method != "none":
        try:
            enhanced = image_enhancement.enhance(enhanced, method=method, **params)
        except NotImplementedError as error:
            raise EnhancementUnavailable(f"Enhancement {method!r} is unavailable") from error
        if (
            not isinstance(enhanced, np.ndarray)
            or enhanced.shape != img_bgr.shape
            or enhanced.dtype != img_bgr.dtype
        ):
            raise ValueError("Enhancement must preserve the image shape and dtype")
    enhance_end = perf_counter()

    prob = predictor.predict_proba(enhanced)
    classes = predictor.predict(enhanced) if prob is None else None
    inference_end = perf_counter()

    shape = enhanced.shape[:2]
    if prob is None:
        mask = np.asarray(classes)
        if mask.shape != shape or not np.all((mask == 0) | (mask == 1)):
            raise ValueError("Predictor must return an HxW mask with values 0 or 1")
        mask = mask.astype(np.uint8, copy=False)
    else:
        prob = np.asarray(prob, dtype=np.float32)
        if prob.shape != shape:
            raise ValueError("Predictor probabilities must match the image's HxW dimensions")
        mask = (prob >= threshold).astype(np.uint8)
    overlay = build_overlay(enhanced, mask)
    finished = perf_counter()

    return {
        "enhanced": enhanced,
        "mask": mask,
        "overlay": overlay,
        "prob": prob,
        "timings_ms": {
            "enhance": (enhance_end - started) * 1000,
            "inference": (inference_end - enhance_end) * 1000,
            "post": (finished - inference_end) * 1000,
            "total": (finished - started) * 1000,
        },
    }
