"""Shared inference pipeline used by the app and the benchmark (C6).

Owner: Seyla — card S2-03. Contracts: docs/INTERFACES.md.
Skeleton only: implementation is the owner's work.
"""
import numpy as np


def run(img_bgr: np.ndarray, method: str, params: dict, predictor, threshold: float = 0.5) -> dict:
    """Return {"enhanced", "mask", "overlay", "prob", "timings_ms": {"enhance", "inference", "post", "total"}}."""
    raise NotImplementedError("TODO(Seyla, S2-03)")
