"""Mock for parallel development; not a model.

MockPredictor follows the Predictor interface (docs/INTERFACES.md C5) so the app,
pipeline and evaluation can be built before a trained model exists.
"""
import cv2
import numpy as np


class MockPredictor:
    def __init__(self, weights_path: str = "", device: str = "cpu", imgsz: int = 640) -> None:
        self.weights_path, self.device, self.imgsz = weights_path, device, imgsz

    def predict(self, img_bgr: np.ndarray) -> np.ndarray:
        """Two straight 5 px lines from the bottom corners toward the centre, values {0,1}."""
        h, w = img_bgr.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        for x0 in (int(w * 0.15), int(w * 0.85)):
            cv2.line(mask, (x0, h - 1), (w // 2 + (x0 - w // 2) // 6, int(h * 0.55)), 1, 5)
        return mask

    def predict_proba(self, img_bgr: np.ndarray) -> None:
        return None
