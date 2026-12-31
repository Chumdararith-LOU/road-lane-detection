import numpy as np
import pytest

from src.enhance import METHODS, enhance, histogram


@pytest.mark.parametrize("method", METHODS)
def test_enhance_keeps_shape_and_input(method):
    image = np.random.default_rng(0).integers(0, 200, (36, 64, 3), np.uint8)
    before = image.copy()
    out = enhance(image, method)
    assert out.shape == image.shape and out.dtype == image.dtype
    assert np.array_equal(image, before)


def test_gamma_brightens_and_histogram_counts_every_pixel():
    image = np.full((4, 5, 3), 64, np.uint8)
    assert enhance(image, "gamma", gamma=2.0).mean() > 64
    assert all(counts.sum() == 20 for counts in histogram(image).values())
