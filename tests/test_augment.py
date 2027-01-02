import random

import numpy as np

from src.train import IGNORE, zoom_shift_tilt


def test_zoom_shift_tilt_keeps_photo_and_mask_aligned():
    img = np.zeros((360, 640, 3), np.uint8)
    img[150:250, 280:380] = 255
    mask = (img[..., 0] == 255).astype(np.uint8)
    for seed in range(20):
        random.seed(seed)
        out, moved = zoom_shift_tilt(img, mask)
        assert out.shape == img.shape and moved.shape == mask.shape
        assert set(np.unique(moved)) <= {0, 1, IGNORE}
        both = ((out[..., 0] > 127) & (moved == 1)).sum()
        either = ((out[..., 0] > 127) | (moved == 1)).sum()
        assert both / either > 0.95
