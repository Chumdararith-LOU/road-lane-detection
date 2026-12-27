"""Predictor wrapping the trained model (C5): U-Net checkpoint (main) or YOLO26n-Sem weights (comparison), D14.

Owner: Rith — card S1-02. Contracts: docs/INTERFACES.md.
Skeleton only: implementation is the owner's work.
"""
import numpy as np


class Predictor:
    """Load trained weights and predict lane masks."""

    def __init__(self, weights_path: str, device: str = "cpu", imgsz: int = 640) -> None:
        raise NotImplementedError("TODO(Rith, S1-02)")

    def predict(self, img_bgr: np.ndarray) -> np.ndarray:
        """Return a uint8 HxW class map {0,1} the same size as img_bgr."""
        raise NotImplementedError("TODO(Rith, S1-02)")

    def predict_proba(self, img_bgr: np.ndarray) -> np.ndarray | None:
        """Return float32 HxW lane probability (U-Net), or None for YOLO26n-Sem, which gives a class map only."""
        raise NotImplementedError("TODO(Rith, S1-02)")
