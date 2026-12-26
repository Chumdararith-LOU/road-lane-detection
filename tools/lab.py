"""Visual lab: look at each image-processing step on real images. A team testing tool, not the final app.

Run from the repo root:  bash tools/lab.sh
It calls the real functions in src/, so what you see is what the project does.
Everything it saves goes to data/lab/, which Git ignores.
"""
import csv
import pathlib
import sys

import cv2
import numpy as np
import streamlit as st

ROOT = pathlib.Path(__file__).resolve().parents[1]
for folder in (ROOT, ROOT / "tools"):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from lab_data import DATASETS  # noqa: E402
from src.enhance import METHODS, enhance, histogram  # noqa: E402
from src.masks import letterbox, render_mask  # noqa: E402

OUT = ROOT / "data" / "lab"
STAGES = ["Original", "Letterbox", "Enhanced", "Mask", "Overlay"]


@st.cache_data
def load(name: str):
    return DATASETS[name]()


def move(step: int, ids: list[str]) -> None:
    """Previous / Next buttons."""
    st.session_state.image = ids[(ids.index(st.session_state.image) + step) % len(ids)]


def colour_mask(mask: np.ndarray) -> np.ndarray:
    """0 -> black, 1 -> white, 255 (padding, ignored) -> blue-grey."""
    view = np.zeros((*mask.shape, 3), np.uint8)
    view[mask == 1] = 255
    view[mask == 255] = (90, 60, 60)
    return view


st.set_page_config(page_title="Lane lab", layout="wide")
st.title("Lane lab")

# --- Sidebar: choose an image and settings
side = st.sidebar
dataset = side.selectbox("Dataset", list(DATASETS), key="dataset")
items = load(dataset)
if not items:
    st.warning(f"No {dataset} images found in data/raw/.")
    st.stop()
times = side.multiselect("Time of day", sorted({i.time for i in items}), key="times", placeholder="All")
weathers = side.multiselect("Weather", sorted({i.weather for i in items}), key="weathers", placeholder="All")
lanes_only = side.checkbox("Only images with lanes", key="lanes_only")
shown = {i.image_id: i for i in items
         if (not times or i.time in times) and (not weathers or i.weather in weathers) and (i.lanes or not lanes_only)}
if not shown:
    st.info("No images match these filters.")
    st.stop()
ids = list(shown)
if st.session_state.get("image") not in shown:
    st.session_state.image = ids[0]
side.selectbox(f"Image ({len(ids)} match)", ids, key="image")
left, right = side.columns(2)
left.button("← Previous", on_click=move, args=(-1, ids), width="stretch")
right.button("Next →", on_click=move, args=(1, ids), width="stretch")
method = side.selectbox("Enhancement", METHODS, key="method")
thickness = side.slider("Lane thickness (project rule: 5)", 1, 15, 5, key="thickness")

# --- Run the real project functions
item = shown[st.session_state.image]
original = cv2.imread(str(item.path))
if original is None:
    st.error(f"Cannot read {item.path}")
    st.stop()
h, w = original.shape[:2]
boxed, scale, pad_x, pad_y = letterbox(original)
mask = render_mask(item.lanes, (w, h), thickness=thickness)
enhanced = boxed
if method != "none":
    try:
        enhanced = enhance(boxed, method)
    except NotImplementedError:
        st.info(f"enhance(method='{method}') isn't written yet, so the photo is unchanged. It will work here once it's in src/enhance.py.")
overlay = enhanced.copy()
overlay[mask == 1] = (0, 255, 0)
views = dict(zip(STAGES, [original, boxed, enhanced, colour_mask(mask), overlay]))

st.caption(f"{item.image_id} · {w}×{h} · {item.time} · {item.weather} · {len(item.lanes)} lane lines · "
           f"scale {scale:.3f} · padding x {pad_x}, y {pad_y} · lane pixels {(mask == 1).sum() / (mask != 255).sum():.1%}")

# --- Show
compare, every, hist = st.tabs(["Before and after", "All steps", "Histogram"])
with compare:
    cols = st.columns(2)
    before = cols[0].selectbox("Before", STAGES, index=1, key="before")
    after = cols[1].selectbox("After", STAGES, index=4, key="after")
    cols[0].image(views[before], channels="BGR", width="stretch")
    cols[1].image(views[after], channels="BGR", width="stretch")
with every:
    cols = st.columns(3)
    for n, (name, view) in enumerate(views.items()):
        cols[n % 3].image(view, caption=name, channels="BGR", width="stretch")
with hist:
    photo = np.s_[pad_y:boxed.shape[0] - pad_y, pad_x:boxed.shape[1] - pad_x]  # leave out the grey bars
    try:
        cols = st.columns(2)
        for col, name, img in ((cols[0], "Letterbox", boxed), (cols[1], "Enhanced", enhanced)):
            counts = histogram(img[photo])
            col.write(name)
            col.line_chart(counts, x_label="0 = dark, 255 = bright", y_label="pixels")
    except NotImplementedError:
        st.info("histogram() isn't written yet. The chart will appear here once it's in src/enhance.py.")

# --- Save
st.divider()
note = st.text_input("Note about this image (optional)", key=f"note_{dataset}_{item.image_id}")
save_picture, save_pick = st.columns(2)
if save_picture.button("Save before/after picture", width="stretch"):
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / f"{item.image_id}_{before}_{after}_{method}.jpg".lower()
    pair = [letterbox(views[name])[0] for name in (before, after)]
    if cv2.imwrite(str(target), np.hstack(pair)):
        st.success(f"Saved {target.relative_to(ROOT)}")
    else:
        st.error("Could not save the picture.")
if save_pick.button("Add image and note to my list", width="stretch"):
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / "picks.csv"
    is_new = not target.exists()
    with open(target, "a", newline="") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["dataset", "image_id", "time", "weather", "method", "thickness", "note"])
        writer.writerow([dataset, item.image_id, item.time, item.weather, method, thickness, note])
    st.success(f"Added to {target.relative_to(ROOT)}")
