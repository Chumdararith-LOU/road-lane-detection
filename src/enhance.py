"""Image quality enhancement and histograms (C4).

Owner: Phayuk — card S1-07. Contracts: docs/INTERFACES.md.
Skeleton only: implementation is the owner's work.
"""
import numpy as np

METHODS = ("none", "clahe", "gamma", "denoise", "combined")


def enhance(img_bgr: np.ndarray, method: str = "none", **params) -> np.ndarray:
    """Return an enhanced copy with the same shape and dtype as img_bgr."""
    raise NotImplementedError("TODO(Phayuk, S1-07)")


def histogram(img_bgr: np.ndarray) -> dict[str, np.ndarray]:
    """Return 256-bin counts per channel name."""
    raise NotImplementedError("TODO(Phayuk, S1-07)")
