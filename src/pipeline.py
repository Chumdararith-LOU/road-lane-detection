"""Shared inference pipeline used by the app and the evaluation (C6)."""
import time

import cv2
import numpy as np

from src.enhance import enhance


def run(img_bgr: np.ndarray, method: str, params: dict, predictor, threshold: float = 0.5) -> dict:
    """Return {"enhanced", "mask", "overlay", "prob", "timings_ms": {"enhance", "inference", "post", "total"}}."""
    start = time.perf_counter()
    enhanced = enhance(img_bgr, method, **params)
    enhanced_at = time.perf_counter()
    prob = predictor.predict_proba(enhanced)
    mask = predictor.predict(enhanced) if prob is None else (prob >= threshold).astype(np.uint8)
    predicted_at = time.perf_counter()
    colour = enhanced.copy()
    colour[mask == 1] = (80, 230, 80)
    overlay = cv2.addWeighted(colour, 0.45, enhanced, 0.55, 0)
    end = time.perf_counter()
    spans = {"enhance": (start, enhanced_at), "inference": (enhanced_at, predicted_at),
             "post": (predicted_at, end), "total": (start, end)}
    return {"enhanced": enhanced, "mask": mask, "overlay": overlay, "prob": prob,
            "timings_ms": {name: (b - a) * 1000 for name, (a, b) in spans.items()}}
