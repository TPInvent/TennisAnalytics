# 🎾 Tennis CV — Talk App

A live Streamlit demo for a Data Science talk on **CNNs** and **YOLO object
detection**, using this repo's tennis-analytics models as the running example.

- **Theory · CNN** — convolution → feature maps → pooling → U-Net → the repo's
  `BallTrackNet` heatmap.
- **Theory · YOLO** — single-shot detection, confidence, NMS → the repo's
  YOLOv11 player detector.
- **Interactive Lab** — pick/upload a tennis still and watch player boxes, court
  keypoints, confidences and **latency** appear live.

Built to be **demo-robust**: the slides need no models and no network, and the
Lab degrades gracefully (cached → placeholder) if a model or the Wi-Fi is gone.

---

## One-command run

This is a uv project. From the repo root:

```bash
uv run --project 08_TalkApp streamlit run 08_TalkApp/app.py
```

or from inside the app folder:

```bash
cd 08_TalkApp
uv run streamlit run app.py
```

`uv` creates/syncs the venv from `pyproject.toml` automatically on first run. The
theory decks work immediately, and the Lab works on the **bundled sample images**
(synthetic placeholders in `assets/sample_images/`). Real player detection needs
the models (below).

### Environment (uv)

The app reuses `07_GUI/Helpers/*` as the model layer.

```bash
# Base env (slides + Lab UI + cached/placeholder path, no torch):
uv sync --project 08_TalkApp

# Plan A (local inference) — add the heavy ML deps (torch, ultralytics, …):
uv sync --project 08_TalkApp --extra local

# For the EXACT CUDA pins the repo uses (torch 2.5.1+cu118 …) install the repo
# requirements into the same venv instead:
uv pip install --python 08_TalkApp/.venv -r requirements.txt
```

`requirements.txt` (repo root, UTF-16) has `streamlit` and `kagglehub` added on
top of the existing pins; nothing was removed.

---

## Where the models come from

Models are **gitignored** and distributed via the Kaggle dataset, *not* committed:

- `YOLOv11_Player.pt` — player detection (YOLOv11)
- `CourtTracking.pth` — court keypoint CNN
- `BallTracking.pt` — TrackNet ball CNN *(needs a 5-frame clip — not used in the single-image Lab)*

Default location: `07_GUI/models/` (override with `TENNIS_MODELS_DIR`).

**Fetch them:**

- **Automatic** — in the Lab, click *Fetch from Kaggle* (uses `kagglehub` +
  Kaggle credentials in `~/.kaggle/kaggle.json` or `KAGGLE_USERNAME`/`KAGGLE_KEY`).
- **Manual** — download from
  <https://www.kaggle.com/datasets/benediktvoss/tennisanalytics> or
  `kaggle datasets download -d benediktvoss/tennisanalytics`, then drop the
  `.pt`/`.pth` files into the models dir.

If models are absent the app **does not crash** — slides work, and the Lab shows
fetch instructions plus any cached/placeholder results.

---

## Backends — the `INFERENCE_BACKEND` switch

The Lab calls one function (`lib.inference.run_image`); the backend is picked by
an env var and the UI shows a badge for what's running.

| `INFERENCE_BACKEND` | What runs | When to use |
|---|---|---|
| `local` (default) | YOLO (+ court CNN) on this machine | Plan A. CPU is fine for a single still. |
| `remote` | POST to a GPU HTTP endpoint | Plan B option 2 — when local is too slow. Falls back to local → cached. |
| `cached` | Pre-computed sample results, zero compute | Plan B option 1 — the most reliable stage safety net. Unknown uploads fall back to local. |

```bash
# Live remote GPU:
INFERENCE_BACKEND=remote REMOTE_INFER_URL=https://gpu-host:8000 \
REMOTE_INFER_TOKEN=secret streamlit run 08_TalkApp/app.py

# Zero-compute, zero-network (after building the cache):
INFERENCE_BACKEND=cached streamlit run 08_TalkApp/app.py
```

### Plan B option 1 — pre-compute the cache (do this before the talk)

**Locally** (if you have the models):
```bash
python 08_TalkApp/scripts/build_cache.py        # needs the models present
# writes assets/cache/<sample>.json + .png, then use INFERENCE_BACKEND=cached
```

**On Kaggle — no model on your laptop** (recommended if you don't want the
weights/torch on the demo machine): run the notebook in
[`kaggle/`](kaggle/README.md). It loads the models + real frames *on Kaggle*,
and you download the raw frames + cache into `assets/`. Then:
```bash
INFERENCE_BACKEND=cached uv run streamlit run app.py   # instant, fully offline
```

### Plan B option 2 — remote GPU endpoint

A tiny FastAPI service is in `remote/server.py` (reuses the same wrappers as
local, so behaviour is identical):

```bash
uv pip install fastapi uvicorn
REMOTE_INFER_TOKEN=secret uvicorn remote.server:app --host 0.0.0.0 --port 8000
```

### Kaggle GPU — the honest caveat

**Kaggle has no real-time inference endpoint.** It offers *batch* kernel
execution (`kaggle kernels push` / `kaggle kernels output`, turnaround in
**minutes**) and model hosting. So use Kaggle GPU to **generate the cache
offline** (`lib/kaggle_batch.py`), and a dedicated endpoint (option 2) for
anything live. The Kaggle path is intentionally an offline cache-builder, not a
live backend.

---

## Latency

Measure on the actual demo laptop and record it here:

> _TODO: fill in after a dry run — e.g. "YOLOv11 player, single image, CPU: ~XXX ms."_

The Lab shows the measured latency per image. If local single-image inference
exceeds the budget (`LATENCY_BUDGET_S`, default **1.5 s**), the UI nudges you to
switch to `remote` or `cached`.

---

## Pre-talk checklist

1. **Models present?** `streamlit run 08_TalkApp/app.py` → "System check" shows ✅
   for `YOLOv11_Player.pt` (court is optional). If ❌, *Fetch from Kaggle*.
2. **Warm the cache:** `python 08_TalkApp/scripts/build_cache.py`, then test with
   `INFERENCE_BACKEND=cached`.
3. **Click through all pages:** CNN deck, YOLO deck, Lab (sample + an upload).
4. **Measure latency** on the venue laptop; if over budget, set `remote`/`cached`.
5. **Kill the Wi-Fi** and confirm: slides still render, Lab still serves cached +
   placeholder samples.
6. **Projector test:** dark theme (`.streamlit/config.toml`) is readable from the
   back of the room.

---

## Layout

```
08_TalkApp/
  app.py                     # entry + system-check landing
  pages/                     # 1_Theory_CNN, 2_Theory_YOLO, 3_Interactive_Lab
  lib/                       # settings, model_loader, inference, drawing, slides, kaggle_batch
  remote/server.py           # optional FastAPI GPU endpoint (Plan B option 2)
  scripts/                   # make_sample_images, build_cache
  assets/sample_images/      # bundled placeholder stills (offline-safe)
  assets/cache/              # pre-computed results (built by build_cache.py)
  .streamlit/config.toml     # projector-friendly dark theme
```

Reuses (never modifies) `07_GUI/Helpers/*`. The `07_GUI/` Gradio app is untouched.
