"""Central configuration for the Talk App.

Single source of truth for: where the repo lives, where models are, where the
07_GUI helper layer is, which models exist, and the runtime env flags that pick
the inference backend (Plan A local vs. Plan B remote/cached).

Nothing here imports torch/ultralytics — keep it cheap so it can be imported
from any page without paying model-load cost.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
# settings.py lives in 08_TalkApp/lib/ → repo root is two levels up from the app.
APP_DIR = Path(__file__).resolve().parent.parent          # .../08_TalkApp
REPO_ROOT = APP_DIR.parent                                # .../TennisAnalytics

# The existing Gradio app is our model layer. We import its helpers, never edit.
GUI_DIR = REPO_ROOT / "07_GUI"
HELPERS_DIR = GUI_DIR / "Helpers"

# Models are gitignored and distributed via Kaggle. Default location is the
# 07_GUI/models/ dir the existing helpers already expect; override with an env
# var so a presenter can point at a downloaded Kaggle folder without copying.
DEFAULT_MODELS_DIR = GUI_DIR / "models"
MODELS_DIR = Path(os.environ.get("TENNIS_MODELS_DIR", str(DEFAULT_MODELS_DIR)))

# App-local assets.
ASSETS_DIR = APP_DIR / "assets"
SAMPLE_IMAGES_DIR = ASSETS_DIR / "sample_images"
SLIDES_DIR = ASSETS_DIR / "slides"
# Pre-computed annotations for the bundled samples (Plan B option 1).
CACHE_DIR = ASSETS_DIR / "cache"

# Kaggle dataset that ships data + images + models.
KAGGLE_DATASET = "benediktvoss/tennisanalytics"
KAGGLE_URL = f"https://www.kaggle.com/datasets/{KAGGLE_DATASET}"


# --------------------------------------------------------------------------- #
# Model registry
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ModelSpec:
    key: str            # internal id
    filename: str       # expected file name inside MODELS_DIR
    label: str          # human label for the UI
    kind: str           # "yolo" | "cnn_heatmap"
    single_image: bool  # can it run on one still? (TrackNet cannot)
    note: str = ""

    @property
    def path(self) -> Path:
        return MODELS_DIR / self.filename

    def exists(self) -> bool:
        return self.path.is_file()


MODELS: dict[str, ModelSpec] = {
    "player": ModelSpec(
        key="player",
        filename="YOLOv11_Player.pt",
        label="YOLOv11 — Player detection",
        kind="yolo",
        single_image=True,
        note="Single-shot detector. Runs on one still in well under a second on CPU.",
    ),
    "court": ModelSpec(
        key="court",
        filename="CourtTracking.pth",
        label="Court keypoint CNN",
        kind="cnn_heatmap",
        single_image=True,
        note="U-Net style heatmap net. 15 keypoints; works on a single frame.",
    ),
    "ball": ModelSpec(
        key="ball",
        filename="BallTracking.pt",
        label="BallTrackNet (TrackNet CNN)",
        kind="cnn_heatmap",
        single_image=False,
        note="Consumes a 5-frame window — needs a short clip, NOT a single still.",
    ),
}


def model(key: str) -> ModelSpec:
    return MODELS[key]


def missing_models() -> list[ModelSpec]:
    """Models the registry knows about but can't find on disk."""
    return [m for m in MODELS.values() if not m.exists()]


def any_model_present() -> bool:
    return any(m.exists() for m in MODELS.values())


# --------------------------------------------------------------------------- #
# Runtime flags
# --------------------------------------------------------------------------- #
# INFERENCE_BACKEND: "local" (run models here), "remote" (call a GPU endpoint),
# or "cached" (only serve pre-computed sample results — zero compute on stage).
INFERENCE_BACKEND = os.environ.get("INFERENCE_BACKEND", "local").strip().lower()

# Remote endpoint (Plan B option 2). Only used when backend == "remote".
REMOTE_INFER_URL = os.environ.get("REMOTE_INFER_URL", "").strip()
REMOTE_INFER_TOKEN = os.environ.get("REMOTE_INFER_TOKEN", "").strip()
REMOTE_TIMEOUT_S = float(os.environ.get("REMOTE_TIMEOUT_S", "8"))

# If local annotated inference exceeds this on the demo machine, the README tells
# you to switch to a remote/cached backend. We also surface it in the Lab badge.
LATENCY_BUDGET_S = float(os.environ.get("LATENCY_BUDGET_S", "1.5"))

# Default confidence threshold for the player detector (matches 07_GUI: 0.3).
DEFAULT_CONF = 0.3
