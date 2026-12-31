import numpy as np

from src import pipeline
from src.mock import MockPredictor


def test_run_returns_c6_keys():
    image = np.zeros((360, 640, 3), np.uint8)
    result = pipeline.run(image, "none", {}, MockPredictor())
    assert set(result) == {"enhanced", "mask", "overlay", "prob", "timings_ms"}
    assert result["mask"].shape == (360, 640) and result["prob"] is None
    assert set(result["timings_ms"]) == {"enhance", "inference", "post", "total"}
