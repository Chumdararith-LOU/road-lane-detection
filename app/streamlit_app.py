"""Streamlit demo app. Owner: Thorn — cards S1-10, S2-06, S3-07, S4-07.

Required features:
 1. Upload unseen driving images          6. Image histogram visualisation
 2. Original image preview                7. Predicted binary lane mask
 3. Image enhancement selection           8. Lane overlay visualisation
 4. Adjustable enhancement parameters     9. Inference time
 5. Before-and-after comparison          10. Download prediction results
Must work offline. Use src.mock.MockPredictor until the real Predictor exists.
"""
import streamlit as st

st.title("Road Lane Detection")
# TODO(Thorn)
