"""C6 tests for both predictor types and the Streamlit adapter's shared path."""

import numpy as np
import pytest

from app.adapters import run_inference_pipeline
from src import enhance, pipeline
from src.mock import MockPredictor


class ProbabilityPredictor:
    def __init__(self, prob):
        self.prob = prob
        self.inputs = []

    def predict_proba(self, image):
        self.inputs.append(image)
        return self.prob

    def predict(self, image):
        pytest.fail("A probability predictor should only be called once")


def test_pipeline_enhances_then_thresholds_the_probability_map(monkeypatch):
    image = np.full((2, 3, 3), 40, dtype=np.uint8)
    prob = np.array([[0.1, 0.5, 0.9], [0.6, 0.3, 0.8]], dtype=np.float32)
    predictor = ProbabilityPredictor(prob)

    def gamma(input_image, method, **params):
        assert method == "gamma" and params == {"gamma": 1.2}
        assert not np.shares_memory(input_image, image)
        return input_image + 20

    monkeypatch.setattr(enhance, "enhance", gamma)
    result = pipeline.run(image, "gamma", {"gamma": 1.2}, predictor)

    assert set(result) == {"enhanced", "mask", "overlay", "prob", "timings_ms"}
    assert len(predictor.inputs) == 1 and predictor.inputs[0] is result["enhanced"]
    assert np.all(image == 40) and np.all(result["enhanced"] == 60)
    np.testing.assert_array_equal(result["prob"], prob)
    np.testing.assert_array_equal(result["mask"], [[0, 1, 1], [1, 0, 1]])
    assert result["mask"].dtype == np.uint8
    np.testing.assert_array_equal(result["overlay"][result["mask"] == 0], result["enhanced"][result["mask"] == 0])
    assert result["overlay"].shape == image.shape and result["overlay"].dtype == np.uint8
    assert result["overlay"][0, 1, 1] > result["enhanced"][0, 1, 1]
    timings = result["timings_ms"]
    assert set(timings) == {"enhance", "inference", "post", "total"}
    assert all(isinstance(t, float) and t >= 0 for t in timings.values())
    assert timings["total"] == pytest.approx(timings["enhance"] + timings["inference"] + timings["post"])


def test_pipeline_ignores_threshold_for_class_maps():
    image = np.zeros((48, 64, 3), dtype=np.uint8)
    predictor = MockPredictor()
    low = pipeline.run(image, "none", {}, predictor, threshold=0.1)
    high = pipeline.run(image, "none", {}, predictor, threshold=0.9)

    assert low["prob"] is None and high["prob"] is None
    np.testing.assert_array_equal(low["mask"], predictor.predict(image))
    np.testing.assert_array_equal(low["mask"], high["mask"])
    np.testing.assert_array_equal(low["enhanced"], image)
    assert not np.shares_memory(low["enhanced"], image)


@pytest.mark.parametrize("uses_probabilities", [True, False])
def test_pipeline_rejects_predictions_at_the_wrong_size(uses_probabilities):
    class WrongSize:
        def predict_proba(self, image):
            return np.zeros((2, 3), dtype=np.float32) if uses_probabilities else None

        def predict(self, image):
            return np.zeros((2, 3), dtype=np.uint8)

    with pytest.raises(ValueError, match="HxW"):
        pipeline.run(np.zeros((3, 4, 3), np.uint8), "none", {}, WrongSize())


def test_adapter_keeps_shared_inference_when_enhancement_is_unavailable(monkeypatch):
    image = np.full((48, 64, 3), 40, dtype=np.uint8)
    predictor = MockPredictor()
    methods = []
    shared_run = pipeline.run

    def unavailable(*args, **kwargs):
        raise NotImplementedError

    def record_run(image, method, *args, **kwargs):
        methods.append(method)
        return shared_run(image, method, *args, **kwargs)

    monkeypatch.setattr(enhance, "enhance", unavailable)
    monkeypatch.setattr(pipeline, "run", record_run)
    result = run_inference_pipeline(image, "clahe", {}, predictor, overlay_alpha=0.0)

    assert methods == ["clahe", "none"]
    assert result["pipeline_source"] == "src.pipeline.run"
    assert result["enhance_available"] is False
    assert result["mask"].any()
    np.testing.assert_array_equal(result["overlay"], image)


def test_adapter_propagates_predictor_errors():
    class UnavailablePredictor:
        def predict_proba(self, image):
            raise NotImplementedError("predictor error")

    with pytest.raises(NotImplementedError, match="predictor error"):
        run_inference_pipeline(np.zeros((3, 4, 3), np.uint8), "none", {}, UnavailablePredictor())
