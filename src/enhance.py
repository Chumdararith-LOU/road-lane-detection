"""Image quality enhancement and histograms (C4)."""
import cv2
import numpy as np

METHODS = ("none", "clahe", "gamma", "denoise", "combined")


def enhance(img_bgr: np.ndarray, method: str = "none", **params) -> np.ndarray:
    """Return an enhanced copy with the same shape and dtype as img_bgr.

    params: clip_limit, tile_grid_size (clahe); gamma, >1 brightens (gamma); strength (denoise).
    "combined" runs denoise, then gamma, then clahe.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    out = img_bgr.copy()
    if method in ("denoise", "combined"):
        out = cv2.bilateralFilter(out, 5, 10 * params.get("strength", 5), 5)
    if method in ("gamma", "combined"):
        lut = 255 * (np.arange(256) / 255) ** (1 / params.get("gamma", 1.2))
        out = cv2.LUT(out, np.rint(lut).astype(np.uint8))
    if method in ("clahe", "combined"):
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)  # equalise lightness only, so colours stay
        tile = int(params.get("tile_grid_size", 8))
        clahe = cv2.createCLAHE(clipLimit=params.get("clip_limit", 2.0), tileGridSize=(tile, tile))
        lab[..., 0] = clahe.apply(lab[..., 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return out


def histogram(img_bgr: np.ndarray) -> dict[str, np.ndarray]:
    """Return 256-bin counts per channel name."""
    planes = dict(zip("bgr", cv2.split(img_bgr)), gray=cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY))
    return {name: np.bincount(plane.ravel(), minlength=256) for name, plane in planes.items()}
