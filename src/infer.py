"""Predictor wrapping the trained model (C5): U-Net checkpoint (main) or YOLO26n-Sem weights (comparison), D14.

Owner: Rith — card S1-02. Contracts: docs/INTERFACES.md.
"""
import pickle

import cv2
import numpy as np
import torch

from src.masks import letterbox
from src.train import torch_device
from src.unet import ARCH, UNetResNet18, preprocess


class Predictor:
    """Load trained weights and predict lane masks at the input image's size."""

    def __init__(self, weights_path: str, device: str = "cpu", imgsz: int = 640) -> None:
        self.device, self.imgsz = str(device), imgsz
        try:  # our U-Net checkpoint is plain data, so the safe loader accepts it; YOLO files are not
            ckpt = torch.load(weights_path, map_location="cpu", weights_only=True)
        except pickle.UnpicklingError:
            ckpt = None
        if isinstance(ckpt, dict) and ckpt.get("arch") == ARCH:
            self.yolo = None
            self.model = UNetResNet18(pretrained=False)  # never downloads: the checkpoint has every weight
            self.model.load_state_dict(ckpt["state_dict"])
            self.model.to(torch_device(self.device)).eval()
            self.h, self.w = ckpt["imgsz"]
            self.threshold = float(ckpt.get("threshold", 0.5))
        else:
            from ultralytics import YOLO
            self.yolo = YOLO(weights_path)

    def predict(self, img_bgr: np.ndarray) -> np.ndarray:
        """Return a uint8 HxW class map {0,1} the same size as img_bgr."""
        if self.yolo is None:
            return (self.predict_proba(img_bgr) >= self.threshold).astype(np.uint8)
        result = self.yolo.predict(img_bgr, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        classes = result.semantic_mask.data  # argmax class map, already at the original image size
        classes = classes.cpu().numpy() if hasattr(classes, "cpu") else np.asarray(classes)
        return (classes == 1).astype(np.uint8)

    def predict_proba(self, img_bgr: np.ndarray) -> np.ndarray | None:
        """Return float32 HxW lane probability (U-Net), or None for YOLO26n-Sem, which gives a class map only."""
        if self.yolo is not None:
            return None
        h, w = img_bgr.shape[:2]
        boxed, scale, pad_x, pad_y = letterbox(img_bgr, (self.w, self.h))
        x = preprocess(boxed)[None].to(next(self.model.parameters()).device)
        with torch.inference_mode():
            prob = torch.sigmoid(self.model(x))[0, 0].float().cpu().numpy()
        # Same rounding as src.masks._fit, so the crop removes exactly the padding.
        new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
        prob = prob[pad_y:pad_y + new_h, pad_x:pad_x + new_w]
        return cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
