"""Pure-Python adapters and image helpers for the Streamlit application.

This module isolates UI helpers and temporary Sprint-1 fallbacks inside ``app/``
so teammates' ``src/`` modules can evolve independently without merge conflicts.
All array-processing interfaces expect and return OpenCV BGR uint8 images
unless explicitly noted (docs/INTERFACES.md C4, C5, C6).
"""

from __future__ import annotations

import pathlib
import time
from typing import Any

import cv2
import numpy as np
import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_SAMPLES_DIR = REPO_ROOT / "samples"
DEFAULT_LOCAL_CONFIG = REPO_ROOT / "configs" / "local.yaml"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_local_config(config_path: pathlib.Path = DEFAULT_LOCAL_CONFIG) -> dict[str, Any]:
    """Read local machine config if present, falling back to safe defaults."""
    defaults: dict[str, Any] = {
        "processed_root": "data/processed",
        "models_dir": "models",
        "device": "cpu",
    }
    if not config_path.is_file():
        return defaults
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8-sig")) or {}
    if not isinstance(loaded, dict):
        return defaults
    return {**defaults, **loaded}


def list_sample_images(samples_dir: pathlib.Path = DEFAULT_SAMPLES_DIR) -> list[pathlib.Path]:
    """Return synthetic sample image paths from train/val splits only (C12)."""
    paths: list[pathlib.Path] = []
    for split in ("train", "val"):
        split_dir = samples_dir / "images" / split
        if not split_dir.is_dir():
            continue
        paths.extend(
            sorted(
                p for p in split_dir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
            )
        )
    return paths


def decode_image_bytes(raw_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes into a 3-channel OpenCV BGR uint8 array."""
    buffer = np.frombuffer(raw_bytes, dtype=np.uint8)
    if buffer.size == 0:
        raise ValueError("Uploaded file is empty.")
    img_bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError("Could not decode uploaded bytes as an image.")
    return img_bgr


def load_bgr_image(image_path: pathlib.Path) -> np.ndarray:
    """Load an image file from disk as a 3-channel OpenCV BGR uint8 array."""
    data = np.fromfile(image_path, dtype=np.uint8)
    if data.size == 0:
        raise ValueError(f"Image file is empty or unreadable: {image_path}")
    img_bgr = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise ValueError(f"Could not decode image file: {image_path}")
    return img_bgr


def bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR image to RGB for Streamlit display."""
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def mask_to_display(mask: np.ndarray) -> np.ndarray:
    """Convert a {0, 1} (and optional 255 ignore) mask to visible grayscale uint8."""
    vis = np.zeros(mask.shape[:2], dtype=np.uint8)
    vis[mask == 1] = 255
    vis[mask == 255] = 128
    return vis


def build_overlay(
    img_bgr: np.ndarray,
    mask: np.ndarray,
    color_bgr: tuple[int, int, int] = (80, 230, 80),
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend lane pixels (mask == 1) over a BGR image without mutating the input."""
    overlay = img_bgr.copy()
    lane_pixels = mask == 1
    if not np.any(lane_pixels):
        return overlay
    blended = overlay.copy()
    blended[lane_pixels] = color_bgr
    return cv2.addWeighted(blended, alpha, overlay, 1.0 - alpha, 0.0)


def encode_png_bytes(image: np.ndarray) -> bytes:
    """Encode a BGR or single-channel uint8 image as PNG bytes in memory."""
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Failed to encode image to PNG.")
    return encoded.tobytes()


def _try_enhance(img_bgr: np.ndarray, method: str, params: dict[str, Any]) -> tuple[np.ndarray, bool]:
    """Call src.enhance.enhance when implemented, else return a clean copy."""
    try:
        from src.enhance import enhance
    except ImportError:
        return img_bgr.copy(), False
    try:
        return enhance(img_bgr, method=method, **params), True
    except NotImplementedError:
        return img_bgr.copy(), False


def _try_histogram(img_bgr: np.ndarray) -> tuple[dict[str, np.ndarray] | None, bool]:
    """Call src.enhance.histogram when implemented, else return (None, False)."""
    try:
        from src.enhance import histogram
    except ImportError:
        return None, False
    try:
        return histogram(img_bgr), True
    except NotImplementedError:
        return None, False


def run_inference_pipeline(
    img_bgr: np.ndarray,
    method: str,
    params: dict[str, Any],
    predictor: Any,
    threshold: float = 0.5,
    overlay_alpha: float = 0.45,
) -> dict[str, Any]:
    """Run C6 pipeline.run if implemented, otherwise use the Sprint-1 app fallback.

    Returns the C6 keys (``enhanced``, ``mask``, ``overlay``, ``prob``, ``timings_ms``)
    plus UI metadata (``enhance_available``, ``histogram``, ``histogram_available``,
    ``pipeline_source``).
    """
    try:
        from src.pipeline import run as shared_run
        result = shared_run(img_bgr, method, params, predictor, threshold=threshold)
        hist, hist_ok = _try_histogram(result["enhanced"])
        return {
            **result,
            "enhance_available": True,
            "histogram": hist,
            "histogram_available": hist_ok,
            "pipeline_source": "src.pipeline.run",
        }
    except (ImportError, NotImplementedError):
        pass

    t_start = time.perf_counter()

    t_enh_start = time.perf_counter()
    enhanced, enhance_ok = _try_enhance(img_bgr, method, params)
    enhance_ms = (time.perf_counter() - t_enh_start) * 1000.0

    t_inf_start = time.perf_counter()
    prob = predictor.predict_proba(enhanced)
    if prob is not None:
        mask = (prob >= threshold).astype(np.uint8)
    else:
        mask = predictor.predict(enhanced).astype(np.uint8, copy=False)
    inference_ms = (time.perf_counter() - t_inf_start) * 1000.0

    t_post_start = time.perf_counter()
    overlay = build_overlay(enhanced, mask, alpha=overlay_alpha)
    hist, hist_ok = _try_histogram(enhanced)
    post_ms = (time.perf_counter() - t_post_start) * 1000.0

    total_ms = (time.perf_counter() - t_start) * 1000.0
    return {
        "enhanced": enhanced,
        "mask": mask,
        "overlay": overlay,
        "prob": prob,
        "timings_ms": {
            "enhance": enhance_ms,
            "inference": inference_ms,
            "post": post_ms,
            "total": total_ms,
        },
        "enhance_available": enhance_ok,
        "histogram": hist,
        "histogram_available": hist_ok,
        "pipeline_source": "app_shell_fallback",
    }
