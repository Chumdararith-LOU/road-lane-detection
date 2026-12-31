"""Streamlit demo app. Owner: Thorn — cards S1-10, S2-06, S3-07, S4-07.

Required features:
 1. Upload unseen driving images          6. Image histogram visualisation
 2. Original image preview                7. Predicted binary lane mask
 3. Image enhancement selection           8. Lane overlay visualisation
 4. Adjustable enhancement parameters     9. Inference time
 5. Before-and-after comparison          10. Download prediction results
Must work offline. Uses src.mock.MockPredictor until trained Predictor weights exist.
"""

from __future__ import annotations

import pathlib
import sys
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from app.adapters import (
    bgr_to_rgb,
    decode_image_bytes,
    encode_png_bytes,
    list_sample_images,
    load_bgr_image,
    load_local_config,
    mask_to_display,
    run_inference_pipeline,
)
from src.enhance import METHODS as ENHANCE_METHODS
from src.mock import MockPredictor

DEFAULT_THRESHOLD = 0.5


@st.cache_resource
def get_predictor(weights: str, device: str):
    """Load a trained model once."""
    from src.infer import Predictor

    return Predictor(weights, device=device)


@st.cache_resource
def get_mock_predictor(device: str = "cpu") -> MockPredictor:
    """Create and cache the Sprint-1 MockPredictor instance."""
    return MockPredictor(device=device)


def render_enhancement_controls() -> tuple[str, dict[str, Any]]:
    """Render enhancement method selector and contextual parameter controls."""
    method = st.sidebar.selectbox(
        "Enhancement method",
        options=list(ENHANCE_METHODS),
        index=0,
        key="enhance_method",
    )
    params: dict[str, Any] = {}
    if method in {"clahe", "combined"}:
        params["clip_limit"] = st.sidebar.slider(
            "CLAHE clip limit", min_value=1.0, max_value=8.0, value=2.0, step=0.5, key="clahe_clip"
        )
        params["tile_grid_size"] = st.sidebar.slider(
            "CLAHE tile grid size", min_value=4, max_value=16, value=8, step=2, key="clahe_tile"
        )
    if method in {"gamma", "combined"}:
        params["gamma"] = st.sidebar.slider(
            "Gamma", min_value=0.3, max_value=2.5, value=1.2, step=0.1, key="gamma_value"
        )
    if method in {"denoise", "combined"}:
        params["strength"] = st.sidebar.slider(
            "Denoise strength", min_value=1, max_value=15, value=5, step=1, key="denoise_strength"
        )
    if method == "none":
        st.sidebar.caption("No preprocessing applied; original road image passed to predictor.")
    return method, params


def render_histogram_figure(hist: dict[str, np.ndarray]) -> plt.Figure:
    """Build a Matplotlib histogram figure from C4 channel counts."""
    fig, ax = plt.subplots(figsize=(6, 3))
    color_map = {"b": "tab:blue", "g": "tab:green", "r": "tab:red", "gray": "black"}
    bins = np.arange(256)
    for name, counts in hist.items():
        ax.plot(bins, counts, label=name.upper(), color=color_map.get(name.lower()), linewidth=1.3)
    ax.set_title("Pixel Intensity Histogram")
    ax.set_xlabel("Intensity (0–255)")
    ax.set_ylabel("Pixel count")
    ax.set_xlim(0, 255)
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def select_input_image() -> tuple[np.ndarray | None, str]:
    """Load a BGR image either from user upload or offline synthetic samples."""
    st.sidebar.subheader("1. Image Input")
    sample_paths = list_sample_images()
    source_options = ["Upload road image"]
    if sample_paths:
        source_options.append("Synthetic sample (offline)")

    default_idx = 1 if sample_paths else 0
    source_mode = st.sidebar.radio("Input source", source_options, index=default_idx, key="input_source")

    if source_mode == "Upload road image":
        uploaded = st.sidebar.file_uploader(
            "Upload unseen driving image",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            key="image_uploader",
        )
        if uploaded is None:
            return None, ""
        return decode_image_bytes(uploaded.getvalue()), pathlib.Path(uploaded.name).stem

    labels = [f"{p.parent.name}/{p.name}" for p in sample_paths]
    chosen_label = st.sidebar.selectbox("Synthetic sample", labels, index=0, key="sample_select")
    chosen_path = sample_paths[labels.index(chosen_label)]
    return load_bgr_image(chosen_path), chosen_path.stem


def main() -> None:
    """Render the Road Lane Detection Streamlit application."""
    st.set_page_config(page_title="Road Lane Detection", layout="wide")
    st.title("Road Lane Detection Under Varying Conditions")
    st.caption("Offline semantic lane-segmentation workspace (pick a trained model in the sidebar).")

    local_cfg = load_local_config()
    try:
        img_bgr, image_stem = select_input_image()
    except ValueError as err:
        st.error(f"Could not load image: {err}")
        return

    st.sidebar.subheader("2. Image Enhancement (S2-06)")
    method, params = render_enhancement_controls()

    st.sidebar.subheader("3. Model & Overlay")
    local_models = REPO_ROOT / str(local_cfg.get("models_dir", "models"))
    weights = st.sidebar.selectbox(
        "Model",
        options=["MockPredictor (no real model)", *sorted(p.name for p in local_models.glob("*.pt"))],
        key="model_backend",
    )
    overlay_alpha = st.sidebar.slider(
        "Overlay opacity", min_value=0.1, max_value=0.9, value=0.45, step=0.05, key="overlay_alpha"
    )
    threshold_slot = st.sidebar.empty()

    if img_bgr is None:
        st.info("Upload a driving image from the sidebar or switch to a synthetic sample to preview.")
        return

    device = str(local_cfg.get("device", "cpu"))
    if weights.endswith(".pt"):
        predictor = get_predictor(str(local_models / weights), device)
    else:
        predictor = get_mock_predictor(device=device)
    threshold = float(st.session_state.get("confidence_threshold", DEFAULT_THRESHOLD))

    result = run_inference_pipeline(
        img_bgr=img_bgr,
        method=method,
        params=params,
        predictor=predictor,
        threshold=threshold,
        overlay_alpha=overlay_alpha,
    )

    if result["prob"] is not None:
        threshold_slot.slider(
            "Lane probability threshold",
            min_value=0.1,
            max_value=0.9,
            value=threshold,
            step=0.05,
            key="confidence_threshold",
        )
    else:
        threshold_slot.caption(
            "Confidence threshold hidden: active predictor returns binary class maps only (D12)."
        )

    h, w = img_bgr.shape[:2]
    st.caption(
        f"Image: `{image_stem}` ({w}×{h} px) · Pipeline: `{result['pipeline_source']}` · "
        f"Enhancement: `{method}`"
    )

    if not result["enhance_available"] and method != "none":
        st.warning(
            "Image enhancement module (`src/enhance.py`, S1-07) is not implemented on this branch yet; "
            "showing the original image in the Enhanced preview."
        )

    # Features 2 & 5: Original preview + Before-and-after enhancement comparison
    st.subheader("Original vs. Enhanced Comparison")
    col_orig, col_enh = st.columns(2)
    with col_orig:
        st.image(bgr_to_rgb(img_bgr), caption="Original Road Image", use_container_width=True)
    with col_enh:
        enh_caption = (
            f"Enhanced ({method})" if result["enhance_available"] else f"Enhanced Preview ({method} — S1 fallback)"
        )
        st.image(bgr_to_rgb(result["enhanced"]), caption=enh_caption, use_container_width=True)

    # Features 7 & 8: Predicted binary mask + Lane overlay
    st.subheader("Lane Prediction Results")
    col_mask, col_over = st.columns(2)
    with col_mask:
        mask_vis = mask_to_display(result["mask"])
        lane_ratio = float(np.mean(result["mask"] == 1) * 100.0)
        st.image(
            mask_vis,
            caption=f"Predicted Binary Lane Mask (white = lane 1, black = bg 0; {lane_ratio:.2f}% lane pixels)",
            use_container_width=True,
        )
    with col_over:
        st.image(bgr_to_rgb(result["overlay"]), caption="Lane Overlay Visualisation", use_container_width=True)

    # Features 6 & 9: Image histogram + Inference timing breakdown
    st.subheader("Diagnostics: Timing & Histogram")
    timings = result["timings_ms"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Enhance (ms)", f"{timings['enhance']:.2f}")
    m2.metric("Inference (ms)", f"{timings['inference']:.2f}")
    m3.metric("Post-process (ms)", f"{timings['post']:.2f}")
    m4.metric("Total (ms)", f"{timings['total']:.2f}")

    if result["histogram_available"] and result["histogram"] is not None:
        fig = render_histogram_figure(result["histogram"])
        st.pyplot(fig)
        plt.close(fig)
    else:
        st.info(
            "Histogram panel reserved for S2-06 (`src.enhance.histogram` from S1-07 is not integrated yet)."
        )

    # Feature 10: Download prediction results
    st.subheader("Download Results")
    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            label="Download Lane Overlay (PNG)",
            data=encode_png_bytes(result["overlay"]),
            file_name=f"{image_stem}_overlay.png",
            mime="image/png",
            key="download_overlay_png",
        )
    with dl2:
        st.download_button(
            label="Download Binary Mask ({0,1} PNG)",
            data=encode_png_bytes(result["mask"]),
            file_name=f"{image_stem}_mask_01.png",
            mime="image/png",
            key="download_binary_mask_png",
        )
    with dl3:
        st.download_button(
            label="Download Visual Mask (0/255 PNG)",
            data=encode_png_bytes(mask_to_display(result["mask"])),
            file_name=f"{image_stem}_mask_vis.png",
            mime="image/png",
            key="download_visual_mask_png",
        )


if __name__ == "__main__":
    main()
