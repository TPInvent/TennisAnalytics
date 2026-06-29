"""Model loading, caching, and (optional) Kaggle fetch.

Plan A = run models locally. This module:
  * puts ``07_GUI/Helpers`` on ``sys.path`` so we can import the existing nets;
  * loads YOLO (player) and the court-keypoint CNN once per session via
    ``st.cache_resource``;
  * can fetch the gitignored model files from Kaggle on demand.

Heavy imports (torch, ultralytics) are done lazily inside functions so that
importing this module — or the theory pages — never pays that cost.
"""

from __future__ import annotations

import gc
import shutil
import sys
from pathlib import Path

import streamlit as st

from . import settings

# Make the existing helper layer importable: `from Helpers.X import ...`.
if str(settings.GUI_DIR) not in sys.path:
    sys.path.insert(0, str(settings.GUI_DIR))


# --------------------------------------------------------------------------- #
# Device
# --------------------------------------------------------------------------- #
def get_device():
    """CUDA if available else CPU — the pattern used everywhere in 07_GUI."""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def device_label() -> str:
    import torch

    if torch.cuda.is_available():
        try:
            return f"GPU · {torch.cuda.get_device_name(0)}"
        except Exception:
            return "GPU · CUDA"
    return "CPU"


def clear_gpu_memory() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# Cached loaders (load once per session, not per click)
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner="Loading YOLOv11 player model…")
def load_player_model(model_path: str):
    """Load the ultralytics YOLOv11 player detector. Cached for the session."""
    from ultralytics import YOLO

    return YOLO(model_path)


@st.cache_resource(show_spinner="Loading court-keypoint CNN…")
def load_court_model(model_path: str):
    """Load the court-keypoint CNN (Court_TN) and its state dict.

    Imports the network class from the existing helper — no model definition is
    duplicated here. Mirrors the state-dict / ``module.`` handling in
    07_GUI/Helpers/Inference_Court_Detection.py.
    """
    from collections import OrderedDict

    import torch
    from Helpers.Inference_Court_Detection import Court_TN

    device = get_device()
    model = Court_TN(input_size=1, output_size=15)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    if any(k.startswith("module.") for k in state_dict):
        state_dict = OrderedDict((k.replace("module.", ""), v) for k, v in state_dict.items())
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


# --------------------------------------------------------------------------- #
# Kaggle fetch (Plan A bootstrap if models are absent)
# --------------------------------------------------------------------------- #
def fetch_models_from_kaggle() -> tuple[bool, str]:
    """Try to download the dataset via kagglehub and copy model files into
    ``MODELS_DIR``. Returns (success, message). Never raises — the slides must
    keep working even if this fails.
    """
    try:
        import kagglehub
    except ImportError:
        return False, "kagglehub is not installed. Run `uv pip install kagglehub`."

    try:
        src_root = Path(kagglehub.dataset_download(settings.KAGGLE_DATASET))
    except Exception as exc:  # noqa: BLE001 — surface any auth/network error as a message
        return False, (
            f"Kaggle download failed: {exc}\n\n"
            "Check your Kaggle credentials (~/.kaggle/kaggle.json or "
            "KAGGLE_USERNAME / KAGGLE_KEY), or download manually — see the README."
        )

    settings.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    copied, found_any = [], False
    for spec in settings.MODELS.values():
        matches = list(src_root.rglob(spec.filename))
        if not matches:
            continue
        found_any = True
        dest = settings.MODELS_DIR / spec.filename
        if not dest.exists():
            shutil.copy2(matches[0], dest)
            copied.append(spec.filename)

    if not found_any:
        return False, (
            f"Downloaded the dataset but found none of the model files in {src_root}. "
            "The Kaggle dataset layout may have changed — copy the .pt/.pth files into "
            f"{settings.MODELS_DIR} manually."
        )
    if copied:
        return True, f"Fetched into {settings.MODELS_DIR}: {', '.join(copied)}"
    return True, f"All model files already present in {settings.MODELS_DIR}."


def manual_fetch_instructions() -> str:
    """Markdown shown when automatic fetch isn't possible."""
    return (
        f"**Models are missing.** They are distributed via the Kaggle dataset, not git.\n\n"
        f"Expected location: `{settings.MODELS_DIR}` "
        "(override with the `TENNIS_MODELS_DIR` env var).\n\n"
        "**Option A — automatic:** click *Fetch from Kaggle* below (needs `kagglehub` "
        "and Kaggle credentials).\n\n"
        "**Option B — manual:**\n"
        f"1. Open {settings.KAGGLE_URL} and download, or run\n"
        f"   `kaggle datasets download -d {settings.KAGGLE_DATASET}`\n"
        "2. Place these files in the models dir:\n"
        + "\n".join(f"   - `{m.filename}` — {m.label}" for m in settings.MODELS.values())
    )
