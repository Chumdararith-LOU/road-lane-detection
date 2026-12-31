"""Canny + Hough classical lane baseline."""
import cv2
import numpy as np


def predict_classical(img_bgr: np.ndarray) -> np.ndarray:
    """Return a uint8 HxW lane mask {0,1}: edges in the road area, kept if they form slanted lines."""
    h, w = img_bgr.shape[:2]
    gray = cv2.GaussianBlur(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)
    road = np.zeros_like(edges)
    corners = np.array([[0, h], [w * 0.4, h * 0.5], [w * 0.6, h * 0.5], [w, h]], np.int32)
    cv2.fillPoly(road, [corners], 255)
    lines = cv2.HoughLinesP(edges & road, 1, np.pi / 180, 30, minLineLength=w // 20, maxLineGap=w // 30)
    mask = np.zeros((h, w), np.uint8)
    for x1, y1, x2, y2 in (lines.reshape(-1, 4) if lines is not None else []):
        if abs(y2 - y1) > 0.3 * abs(x2 - x1):  # near-flat lines are cars, shadows and the horizon
            cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)), 1, max(1, round(w / 128)))
    return mask
