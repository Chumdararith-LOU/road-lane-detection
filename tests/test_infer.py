"""U-Net shape checks and a tiny train -> Predictor round trip on samples/ (C5, C9). No downloads."""
import csv
import pathlib

import numpy as np
import pytest
import torch
import yaml

from src.infer import Predictor
from src.train import COLUMNS, train_unet
from src.unet import UNetResNet18

REPO = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("h,w", [(360, 640), (100, 150)])
def test_unet_output_matches_input_size(h, w):
    model = UNetResNet18(pretrained=False).eval()
    with torch.no_grad():
        assert model(torch.zeros(1, 3, h, w)).shape == (1, 1, h, w)


def test_train_on_samples_then_predict(tmp_path):
    cfg = yaml.safe_load((REPO / "configs" / "baseline.yaml").read_text())
    cfg.update(data=str(REPO / "samples" / "data.yaml"), epochs=2, batch=2, workers=0,
               encoder_weights="none", device="cpu", run_id="test")
    weights = train_unet(cfg, tmp_path)

    with (tmp_path / "results" / "runs" / "test" / "results.csv").open() as f:
        rows = list(csv.reader(f))
    assert rows[0] == COLUMNS and [r[0] for r in rows[1:]] == ["1", "2"]

    predictor = Predictor(str(weights))
    img = np.random.default_rng(0).integers(0, 256, (590, 1640, 3), dtype=np.uint8)  # CULane size, padded
    prob, mask = predictor.predict_proba(img), predictor.predict(img)
    assert prob.shape == mask.shape == (590, 1640)
    assert prob.dtype == np.float32 and 0 <= prob.min() and prob.max() <= 1
    assert mask.dtype == np.uint8 and set(np.unique(mask)) <= {0, 1}
    assert np.array_equal(mask, (prob >= 0.5).astype(np.uint8))
    weights.unlink()  # ~50 MB; keep nothing on the dev machine
