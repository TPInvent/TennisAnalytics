"""Tennis CV — Talk App (entry point).

Run:  streamlit run 08_TalkApp/app.py

A live demo for a Data Science talk on CNNs & YOLO, built on the TennisAnalytics
repo. Two theory decks + an interactive single-image inference Lab. Designed to
be demo-robust: it never hard-fails on missing models or no network.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib import settings  # noqa: E402

st.set_page_config(
    page_title="Tennis CV · Talk",
    page_icon="🎾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("🎾 Tennis Computer Vision — Live Talk")
st.markdown(
    "A stage demo for **CNNs** and **YOLO**, using a real tennis-analytics codebase "
    "as the running example."
)

st.markdown("### Where to go")
c1, c2, c3 = st.columns(3)
with c1:
    with st.container(border=True):
        st.markdown("#### 🧠 Theory · CNN")
        st.write("Convolution → feature maps → U-Net → the repo's BallTrackNet heatmap.")
        st.page_link("pages/1_Theory_CNN.py", label="Open CNN deck →")
with c2:
    with st.container(border=True):
        st.markdown("#### 🟦 Theory · YOLO")
        st.write("Single-shot detection, confidence, NMS, and YOLOv11 for players.")
        st.page_link("pages/2_Theory_YOLO.py", label="Open YOLO deck →")
with c3:
    with st.container(border=True):
        st.markdown("#### 🎾 Interactive Lab")
        st.write("Upload or pick an image; watch boxes, keypoints, confidences & latency.")
        st.page_link("pages/3_Interactive_Lab.py", label="Open the Lab →")

st.divider()

# --------------------------------------------------------------------------- #
# Pre-talk status panel — at a glance, is the demo ready?
# --------------------------------------------------------------------------- #
st.markdown("### System check")

left, right = st.columns(2)
with left:
    st.markdown("**Models**")
    for spec in settings.MODELS.values():
        ok = spec.exists()
        icon = "✅" if ok else "❌"
        tail = "" if spec.single_image else " · needs a 5-frame clip"
        st.markdown(f"{icon} `{spec.filename}` — {spec.label}{tail}")
    if settings.missing_models():
        st.caption(f"Missing models? Fetch them in the Lab, or see the README. Models dir: `{settings.MODELS_DIR}`")

with right:
    st.markdown("**Runtime**")
    st.markdown(f"- Inference backend: `{settings.INFERENCE_BACKEND}`")
    if settings.INFERENCE_BACKEND == "remote":
        st.markdown(f"- Remote URL set: {'✅' if settings.REMOTE_INFER_URL else '❌'}")
    samples = list(settings.SAMPLE_IMAGES_DIR.glob("*.jpg")) if settings.SAMPLE_IMAGES_DIR.exists() else []
    st.markdown(f"- Bundled samples: {len(samples)}")
    cached = list(settings.CACHE_DIR.glob("*.json")) if settings.CACHE_DIR.exists() else []
    st.markdown(f"- Pre-computed cached results: {len(cached)}")
    st.caption(f"Latency budget: {settings.LATENCY_BUDGET_S:.1f}s (over this → switch to remote/cached)")

st.divider()
st.caption(
    "Demo-robust by design: theory decks need no models or network; the Lab degrades to "
    "cached/placeholder results when models or connectivity are unavailable."
)

# Sidebar quick reference for the presenter.
with st.sidebar:
    st.markdown("### Presenter")
    st.markdown(
        f"- Backend: `{settings.INFERENCE_BACKEND}`\n"
        f"- Models dir: `{settings.MODELS_DIR}`\n"
        f"- Kaggle: [{settings.KAGGLE_DATASET}]({settings.KAGGLE_URL})"
    )
    st.caption("Switch backends with the INFERENCE_BACKEND env var (local | remote | cached).")
