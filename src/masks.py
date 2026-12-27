"""Letterboxing and lane mask rendering (C4).

Owner: Phayuk — card S1-06. Contracts: docs/INTERFACES.md.

Both functions get their numbers from _fit(), so a photo and its mask always line up.
"""
import cv2
import numpy as np

BACKGROUND, LANE, IGNORE = 0, 1, 255


def _fit(src_wh: tuple[int, int], dst_wh: tuple[int, int]) -> tuple[float, int, int, int, int]:
    """Return (scale, new_w, new_h, pad_x, pad_y) that fits src inside dst without stretching."""
    (src_w, src_h), (dst_w, dst_h) = src_wh, dst_wh
    if min(src_w, src_h, dst_w, dst_h) <= 0:
        raise ValueError(f"sizes must be positive, got src={src_wh}, dst={dst_wh}")
    scale = min(dst_w / src_w, dst_h / src_h)  # the smaller ratio, so that both sides fit
    new_w, new_h = max(1, round(src_w * scale)), max(1, round(src_h * scale))
    return scale, new_w, new_h, (dst_w - new_w) // 2, (dst_h - new_h) // 2


def letterbox(img: np.ndarray, dst_wh: tuple[int, int] = (640, 360), pad_value: int = 114) -> tuple[np.ndarray, float, int, int]:
    """Resize keeping aspect ratio and pad to dst_wh. Returns (img_out, scale, pad_x, pad_y)."""
    h, w = img.shape[:2]
    scale, new_w, new_h, pad_x, pad_y = _fit((w, h), dst_wh)
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    out = np.full((dst_wh[1], dst_wh[0], *img.shape[2:]), pad_value, img.dtype)
    out[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = cv2.resize(img, (new_w, new_h), interpolation=interpolation)
    return out, scale, pad_x, pad_y


def render_mask(lanes: list[list[list[float]]], src_wh: tuple[int, int], dst_wh: tuple[int, int] = (640, 360), thickness: int = 5) -> np.ndarray:
    """Draw lane polylines (original pixel coords) into a letterboxed uint8 HxW mask: 0 bg, 1 lane, 255 padding."""
    scale, new_w, new_h, pad_x, pad_y = _fit(src_wh, dst_wh)
    drawn = np.full((dst_wh[1], dst_wh[0]), BACKGROUND, np.uint8)
    for lane in lanes:
        if len(lane) < 2:  # a single point is not a line
            continue
        points = np.asarray(lane, np.float64) * scale + (pad_x, pad_y)
        # LINE_8 = no anti-aliasing, so no in-between pixel values
        cv2.polylines(drawn, [np.rint(points).astype(np.int32)], False, LANE, 1, cv2.LINE_8)
    # Thicken 1 px lines ourselves: OpenCV 5.1 draws "thickness=5" about 7 px wide.
    drawn = cv2.dilate(drawn, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thickness, thickness)))
    # Keep only the photo area: thick lines at the edge must not spill into the padding.
    mask = np.full_like(drawn, IGNORE)
    photo = np.s_[pad_y:pad_y + new_h, pad_x:pad_x + new_w]
    mask[photo] = drawn[photo]
    return mask
