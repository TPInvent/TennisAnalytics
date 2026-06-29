"""Interactive Lab — live single-image inference on stage.

Pick a bundled sample (works offline), upload an image, or use the camera; then
"Analyse" runs YOLO player detection (+ court keypoints if available), draws the
overlay, and shows latency, a detections table, and a before/after comparison.
Everything is wrapped so a missing model or odd image shows a card, not a trace.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import drawing, inference, model_loader, settings  # noqa: E402

st.set_page_config(page_title="Interactive Lab · Tennis CV", page_icon="🎾", layout="wide")

st.title("🎾 Interactive Lab")
st.caption("Live single-image inference — watch the model think.")


# --------------------------------------------------------------------------- #
# Backend badge
# --------------------------------------------------------------------------- #
def backend_badge() -> None:
    backend = settings.INFERENCE_BACKEND
    if backend == "remote":
        label, color = "Remote GPU", "#A78BFA"
    elif backend == "cached":
        label, color = "Cached", "#FBBF24"
    else:  # local
        try:
            label, color = f"Local · {model_loader.device_label()}", "#34D399"
        except Exception:  # noqa: BLE001 — torch not importable yet
            label, color = "Local", "#34D399"
    st.markdown(
        f"<span style='background:{color}22;color:{color};border:1px solid {color}55;"
        f"padding:.25rem .7rem;border-radius:999px;font-size:.85rem;font-weight:600'>"
        f"backend · {label}</span>",
        unsafe_allow_html=True,
    )


backend_badge()


# --------------------------------------------------------------------------- #
# Models-missing banner (never blocks the page)
# --------------------------------------------------------------------------- #
missing = settings.missing_models()
if not settings.model("player").exists():
    with st.container(border=True):
        st.warning("⚠️ The player model is missing — live local inference is unavailable.")
        st.markdown(model_loader.manual_fetch_instructions())
        if st.button("⬇️ Fetch from Kaggle", type="primary"):
            with st.spinner("Downloading from Kaggle…"):
                ok, msg = model_loader.fetch_models_from_kaggle()
            (st.success if ok else st.error)(msg)
            if ok:
                st.rerun()
        cached_available = any(
            inference.has_cache(p.stem) for p in settings.SAMPLE_IMAGES_DIR.glob("*.jpg")
        )
        if cached_available:
            st.info("Pre-computed sample results are available — bundled samples still work below.")
elif missing:
    st.info(
        "Optional models missing: "
        + ", ".join(m.filename for m in missing)
        + ". Player detection still works."
    )


# --------------------------------------------------------------------------- #
# Input
# --------------------------------------------------------------------------- #
def list_samples() -> list[Path]:
    if not settings.SAMPLE_IMAGES_DIR.exists():
        return []
    return sorted(settings.SAMPLE_IMAGES_DIR.glob("*.jpg")) + sorted(
        settings.SAMPLE_IMAGES_DIR.glob("*.png")
    )


st.markdown("### 1 · Choose an image")
source = st.radio(
    "Input source",
    ["Bundled sample", "Upload", "Camera"],
    horizontal=True,
    label_visibility="collapsed",
)

image_bgr = None
cache_key = None  # set only for bundled samples → enables the cached backend

if source == "Bundled sample":
    samples = list_samples()
    if not samples:
        st.error(
            "No bundled samples found. Run "
            "`python 08_TalkApp/scripts/make_sample_images.py` to generate placeholders."
        )
    else:
        names = [p.name for p in samples]
        picked = st.selectbox("Sample", names)
        chosen_path = settings.SAMPLE_IMAGES_DIR / picked
        cache_key = chosen_path.stem
        import cv2

        image_bgr = cv2.imread(str(chosen_path))

elif source == "Upload":
    up = st.file_uploader("Upload a tennis still", type=["jpg", "jpeg", "png", "bmp", "webp"])
    if up is not None:
        try:
            from PIL import Image

            image_bgr = drawing.pil_to_bgr(Image.open(up))
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read that image: {exc}")

else:  # Camera
    shot = st.camera_input("Take a photo")
    if shot is not None:
        try:
            from PIL import Image

            image_bgr = drawing.pil_to_bgr(Image.open(shot))
        except Exception as exc:  # noqa: BLE001
            st.error(f"Could not read the camera frame: {exc}")


# --------------------------------------------------------------------------- #
# Controls + run
# --------------------------------------------------------------------------- #
st.markdown("### 2 · Settings")
c1, c2 = st.columns(2)
with c1:
    conf = st.slider(
        "Confidence threshold", 0.05, 0.95, settings.DEFAULT_CONF, 0.05,
        help="Lower → more detections (recall ↑, precision ↓). 0.30 matches the repo default.",
    )
with c2:
    do_court = st.toggle(
        "Overlay court keypoints", value=settings.model("court").exists(),
        disabled=not settings.model("court").exists(),
        help="Requires the court model. Players run regardless.",
    )

run = st.button("🔍 Analyse", type="primary", use_container_width=True, disabled=image_bgr is None)

if image_bgr is None:
    st.info("Pick a sample, upload an image, or take a photo to begin.")
    st.stop()

# Always show the raw image immediately so the stage never looks frozen.
st.markdown("### 3 · Result")
before_col, after_col = st.columns(2)
with before_col:
    st.markdown("**Raw**")
    st.image(drawing.to_rgb(image_bgr), use_container_width=True)

if not run:
    with after_col:
        st.markdown("**Annotated**")
        st.caption("Press *Analyse* to run the model.")
    st.stop()

# --------------------------------------------------------------------------- #
# Inference (fully guarded)
# --------------------------------------------------------------------------- #
try:
    with st.spinner("Running inference…"):
        ann = inference.run_image(image_bgr, conf=conf, do_court=do_court, cache_key=cache_key)
except inference.InferenceUnavailable as exc:
    with after_col:
        st.markdown("**Annotated**")
        st.error("No backend could serve this image.")
        st.caption(str(exc))
    st.stop()
except Exception as exc:  # noqa: BLE001 — last-resort guard for the live demo
    with after_col:
        st.markdown("**Annotated**")
        st.error(f"Inference failed: {exc}")
    st.stop()

with after_col:
    st.markdown("**Annotated**")
    st.image(drawing.to_rgb(ann.annotated_bgr), use_container_width=True)

# Headline numbers.
m1, m2, m3 = st.columns(3)
m1.metric("Latency", f"{ann.latency_ms:.0f} ms")
m2.metric("Players", len(ann.players))
m3.metric("Court keypoints", sum(1 for k in ann.keypoints if k and k[0] == k[0]))  # x==x → not NaN

over_budget = ann.latency_ms > settings.LATENCY_BUDGET_S * 1000
if over_budget and ann.backend.startswith("Local"):
    st.warning(
        f"Latency exceeded the {settings.LATENCY_BUDGET_S:.1f}s budget — consider "
        "`INFERENCE_BACKEND=remote` or `cached` for the talk (see README, Plan B)."
    )

# Detections table.
if ann.players:
    import pandas as pd

    rows = [
        {
            "object": f"player {i + 1}",
            "confidence": round(p["confidence"], 3),
            "x1": int(p["xtl"]), "y1": int(p["ytl"]),
            "x2": int(p["xbr"]), "y2": int(p["ybr"]),
        }
        for i, p in enumerate(ann.players)
    ]
    st.markdown("#### Detections")
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
else:
    st.info("No players above the confidence threshold — try lowering it.")

if ann.notes:
    with st.expander("Notes", expanded=False):
        for note in ann.notes:
            st.markdown(f"- {note}")
