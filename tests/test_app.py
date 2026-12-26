"""Automated tests for the Streamlit application shell and UI adapters (S1-10)."""

from __future__ import annotations

import pathlib

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from app.adapters import (
    bgr_to_rgb,
    build_overlay,
    decode_image_bytes,
    encode_png_bytes,
    list_sample_images,
    load_bgr_image,
    load_local_config,
    mask_to_display,
    run_inference_pipeline,
)
from app.streamlit_app import render_histogram_figure
from src.mock import MockPredictor

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


class _ProbaPredictor:
    """Test double mimicking a U-Net predictor that exposes float32 probabilities."""

    def predict(self, img_bgr: np.ndarray) -> np.ndarray:
        return (self.predict_proba(img_bgr) >= 0.5).astype(np.uint8)

    def predict_proba(self, img_bgr: np.ndarray) -> np.ndarray:
        h, w = img_bgr.shape[:2]
        probs = np.zeros((h, w), dtype=np.float32)
        probs[h // 2 :, :] = 0.8
        probs[: h // 2, :] = 0.3
        return probs


def test_list_sample_images_excludes_test_split():
    samples = list_sample_images()
    assert samples, "Expected synthetic train/val images in samples/"
    splits = {p.parent.name for p in samples}
    assert splits <= {"train", "val"}
    assert "test" not in splits


def test_bgr_rgb_roundtrip_and_png_encoding():
    img_bgr = np.zeros((20, 30, 3), dtype=np.uint8)
    img_bgr[:, :, 0] = 200  # pure blue in BGR
    ok, raw = cv2.imencode(".png", img_bgr)
    assert ok
    decoded_bgr = decode_image_bytes(raw.tobytes())
    assert decoded_bgr.shape == (20, 30, 3) and decoded_bgr.dtype == np.uint8
    rgb = bgr_to_rgb(decoded_bgr)
    assert rgb[0, 0].tolist() == [0, 0, 200]

    png_bytes = encode_png_bytes(decoded_bgr)
    reloaded = cv2.imdecode(np.frombuffer(png_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert reloaded is not None and reloaded.shape == (20, 30, 3)


def test_decode_rejects_empty_or_invalid_bytes():
    with pytest.raises(ValueError):
        decode_image_bytes(b"")
    with pytest.raises(ValueError):
        decode_image_bytes(b"not-an-image")


def test_mask_to_display_and_overlay():
    img_bgr = np.full((16, 16, 3), 50, dtype=np.uint8)
    mask = np.zeros((16, 16), dtype=np.uint8)
    mask[4:8, 4:8] = 1
    mask[0:2, :] = 255

    vis = mask_to_display(mask)
    assert vis.dtype == np.uint8 and vis[4, 4] == 255 and vis[10, 10] == 0 and vis[0, 0] == 128

    overlay = build_overlay(img_bgr, mask)
    assert overlay.shape == img_bgr.shape and overlay.dtype == np.uint8
    assert not np.array_equal(overlay[5, 5], img_bgr[5, 5])
    assert np.array_equal(overlay[12, 12], img_bgr[12, 12])


def test_pipeline_with_mock_predictor_on_sample():
    sample = list_sample_images()[0]
    img_bgr = load_bgr_image(sample)
    result = run_inference_pipeline(img_bgr, method="none", params={}, predictor=MockPredictor())

    assert result["enhanced"].shape == img_bgr.shape
    assert result["mask"].shape == img_bgr.shape[:2]
    assert result["mask"].dtype == np.uint8
    assert set(np.unique(result["mask"])) <= {0, 1}
    assert result["overlay"].shape == img_bgr.shape
    assert result["prob"] is None
    assert set(result["timings_ms"].keys()) == {"enhance", "inference", "post", "total"}
    assert result["timings_ms"]["total"] >= 0.0


def test_pipeline_applies_threshold_when_prob_exists():
    img_bgr = np.zeros((20, 30, 3), dtype=np.uint8)
    pred = _ProbaPredictor()
    low_thresh = run_inference_pipeline(img_bgr, "none", {}, pred, threshold=0.25)
    high_thresh = run_inference_pipeline(img_bgr, "none", {}, pred, threshold=0.6)

    assert low_thresh["prob"] is not None
    assert low_thresh["mask"].all()
    assert high_thresh["mask"][10:, :].all() and not high_thresh["mask"][:10, :].any()


def test_load_local_config_missing_file_returns_defaults(tmp_path):
    cfg = load_local_config(tmp_path / "missing.yaml")
    assert cfg["device"] == "cpu" and cfg["models_dir"] == "models"


def test_streamlit_app_renders_offline_on_samples():
    app = AppTest.from_file(str(REPO_ROOT / "app" / "streamlit_app.py"))
    app.run(timeout=15)

    assert not app.exception
    assert len(app.title) == 1 and "Road Lane Detection" in app.title[0].value
    assert len(app.metric) == 4
    assert any(
        "Confidence threshold hidden" in cap.value for cap in app.sidebar.caption
    )

    # Switch enhancement selector to verify contextual controls render cleanly
    app.sidebar.selectbox("enhance_method").set_value("clahe").run(timeout=15)
    assert not app.exception
    assert any("clip" in s.label.lower() for s in app.sidebar.slider)

    # Switch to upload mode with no file yet: should render a friendly prompt, no crash
    app.sidebar.radio("input_source").set_value("Upload road image").run(timeout=15)
    assert not app.exception
    assert any("upload a driving image" in info.value.lower() for info in app.info)


def test_render_histogram_figure():
    bins = np.zeros(256, dtype=np.int64)
    bins[128] = 100
    fig = render_histogram_figure({"b": bins, "g": bins, "r": bins})
    assert len(fig.axes) == 1 and len(fig.axes[0].lines) == 3
    fig.clf()
