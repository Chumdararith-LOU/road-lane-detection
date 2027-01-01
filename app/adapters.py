"""Pure-Python adapters and image helpers for the Streamlit application.

This module adapts the shared pipeline for the Streamlit UI.
All array-processing interfaces expect and return OpenCV BGR uint8 images
unless explicitly noted (docs/INTERFACES.md C4, C5, C6).
"""

from __future__ import annotations

import pathlib
from typing import Any

import cv2
import numpy as np
import yaml

from src import pipeline
from src.pipeline import build_overlay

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


def encode_png_bytes(image: np.ndarray) -> bytes:
    """Encode a BGR or single-channel uint8 image as PNG bytes in memory."""
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise ValueError("Failed to encode image to PNG.")
    return encoded.tobytes()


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
    predictor: pipeline.LanePredictor,
    threshold: float = 0.5,
    overlay_alpha: float = pipeline.DEFAULT_OVERLAY_ALPHA,
) -> dict[str, Any]:
    """Run the shared C6 pipeline and add UI metadata.

    Returns the C6 keys (``enhanced``, ``mask``, ``overlay``, ``prob``, ``timings_ms``)
    plus UI metadata (``enhance_available``, ``histogram``, ``histogram_available``,
    ``pipeline_source``).
    """
    enhance_ok = True
    try:
        result = pipeline.run(img_bgr, method, params, predictor, threshold=threshold)
    except pipeline.EnhancementUnavailable:
        result = pipeline.run(img_bgr, "none", {}, predictor, threshold=threshold)
        enhance_ok = False
    if overlay_alpha != pipeline.DEFAULT_OVERLAY_ALPHA:
        result["overlay"] = build_overlay(result["enhanced"], result["mask"], alpha=overlay_alpha)
    hist, hist_ok = _try_histogram(result["enhanced"])
    return {
        **result,
        "enhance_available": enhance_ok,
        "histogram": hist,
        "histogram_available": hist_ok,
        "pipeline_source": "src.pipeline.run",
    }
