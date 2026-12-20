"""Letterboxing and lane mask rendering (C4).

Owner: Phayuk — card S1-06. Contracts: docs/INTERFACES.md.
Skeleton only: implementation is the owner's work.
"""
import numpy as np


def letterbox(img: np.ndarray, dst_wh: tuple[int, int] = (640, 360), pad_value: int = 114) -> tuple[np.ndarray, float, int, int]:
    """Resize keeping aspect ratio and pad to dst_wh. Returns (img_out, scale, pad_x, pad_y)."""
    raise NotImplementedError("TODO(Phayuk, S1-06)")


def render_mask(lanes: list[list[list[float]]], src_wh: tuple[int, int], dst_wh: tuple[int, int] = (640, 360), thickness: int = 5) -> np.ndarray:
    """Draw lane polylines (original pixel coords) into a letterboxed uint8 HxW mask: 0 bg, 1 lane, 255 padding."""
    raise NotImplementedError("TODO(Phayuk, S1-06)")
