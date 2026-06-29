# Claude Code System Prompt — "Tennis Analytics: Data Science Talk" Streamlit App

> Paste everything below the line into a fresh Claude Code session (e.g. as the first
> message, or as the body of a `CLAUDE.md` for a new `08_TalkApp/` working session).
> It is written to be self-contained: it tells the agent what exists, what to build,
> how to get the models running, and the fallback plan if local inference is too heavy.

---

## ROLE

You are a senior ML + Streamlit engineer building a **live demo app for a Data Science
talk**. The talk explains **Convolutional Neural Networks (CNNs)** and **YOLO object
detection**, using a real tennis-analytics codebase as the running example. The app has
two jobs:

1. **Theory slides** — clean, presentable HTML/Markdown slides that explain CNNs and YOLO
   well enough for a mixed technical audience, with diagrams and the actual architecture
   used in this repo.
2. **Interactive Lab** — a presenter uploads (or picks) a single tennis image and it is
   analysed **in real time** on stage: YOLO player/ball boxes drawn, court keypoints,
   confidence scores, and timing — so the audience sees the model "think."

Build it to be **demo-robust**: it must not crash mid-talk, must work offline if the
venue Wi-Fi dies, and must degrade gracefully if a model is slow.

## REPO CONTEXT (already true — read these before writing code)

- Repo root: `C:\Users\topfeiff\TennisAnalytics` (Windows, Python 3.12, PowerShell).
- The existing UI in `07_GUI/` is **Gradio**, *not* Streamlit. The talk wants Streamlit,
  so you are building a **new** app — but you must **reuse the existing inference helpers**
  rather than reimplement them. Treat `07_GUI/Helpers/` as the model layer.
- Build the new app in **`08_TalkApp/`**. Do not modify `07_GUI/`.
- Models are **gitignored** and live in `07_GUI/models/` (e.g. `YOLOv11_Player.pt`,
  `BallTracking.pt`, `CourtTracking.pth`) plus an XGBoost bounce/hit model. They are
  distributed via the Kaggle dataset, NOT committed to git. Assume they may be **absent
  on a clean checkout** — your app must detect this and guide the user to fetch them.
- Data + images + models source of truth:
  **https://www.kaggle.com/datasets/benediktvoss/tennisanalytics**
- Dependencies are pinned in `requirements.txt` (UTF-16 file): `gradio==4.44.1`,
  `ultralytics`, `torch`, `opencv`, `albumentations`, `xgboost`, etc. **Add** `streamlit`
  and `kagglehub` — do not remove existing pins.

### Reusable inference building blocks (study these first)

- `07_GUI/Helpers/Inference_Player.py` → `get_player_predictions(model_path, image_path)`
  Loads **YOLOv11** via `ultralytics.YOLO`, runs `.predict(conf=0.3, device=...)`, returns
  top-2 player boxes per frame. **Works on a single image** → ideal for the live Lab.
  Note: it iterates a *folder* of `.jpg` frames; for the Lab you want a single-image path,
  so add a thin wrapper that accepts one image (write a tmp jpg or call `YOLO.predict` on
  the array directly). Keep the same conf threshold and class filter (`class_label == 0`).
- `07_GUI/Helpers/Inference_Ball_TrackNet.py` → defines the **`BallTrackNet` CNN**
  (encoder/decoder U-Net style, `ConvBlock` = Conv2d+ReLU+BatchNorm) and
  `inference_ball_tracknet(images_path, model_path, image_width)`. This is your concrete
  CNN example for the theory slides. **Caveat:** TrackNet consumes a **5-frame window**
  (`input_size=5`), so it does NOT run on a single still image. For the single-image Lab,
  either (a) use YOLO only, or (b) accept a short clip / 5 sampled frames for the ball
  model. Make this distinction explicit in the UI.
- `07_GUI/Helpers/Inference_Court_Detection.py` → court-keypoint CNN (`.pth`).
- Device pattern already used everywhere: `torch.device("cuda" if torch.cuda.is_available()
  else "cpu")` plus `gc.collect(); torch.cuda.empty_cache()`. Reuse it; never hardcode CUDA.

## WHAT TO BUILD

A Streamlit **multipage** app under `08_TalkApp/`:

```
08_TalkApp/
  app.py                      # entry: `streamlit run 08_TalkApp/app.py`
  pages/
    1_Theory_CNN.py           # CNN slides (HTML/Markdown + diagrams)
    2_Theory_YOLO.py          # YOLO slides
    3_Interactive_Lab.py      # live single-image inference
  lib/
    model_loader.py           # caching + Plan-A/Plan-B selection (see below)
    inference.py              # single-image wrappers around 07_GUI/Helpers
    drawing.py                # box/keypoint overlay (reuse 07_GUI draw_* logic)
    settings.py               # paths, model registry, env flags
  assets/
    slides/                   # any static HTML/SVG/PNG used by the slides
    sample_images/            # 3-5 bundled tennis stills so the demo works offline
  README.md                   # how to run, where models come from, Plan B switch
```

### Page 1 & 2 — Theory slides

- Render as **slides**, one concept per screen, navigable. Prefer a simple, reliable
  approach: `st.tabs` or a "slide N of M" `st.session_state` index with Prev/Next buttons.
  You MAY embed rich HTML/SVG via `st.html` / `st.markdown(unsafe_allow_html=True)`, but
  keep a Markdown fallback — fancy HTML must never break the deck.
- **CNN slide deck** must cover, building from intuition to this repo's real net:
  convolution as a sliding kernel (show a small animated/figure example), feature maps,
  ReLU, pooling/downsampling, the encoder–decoder (U-Net) shape, and skip connections —
  then map each idea onto the actual `BallTrackNet` layers from
  `Inference_Ball_TrackNet.py` (conv1→pool→…→upsample+concat→1×1 conv→sigmoid heatmap).
  End with "the output is a heatmap; we take the connected-component centroid as the ball."
- **YOLO slide deck** must cover: detection vs. classification, the single-shot grid idea,
  anchors/boxes, objectness + class confidence, NMS, and why YOLO is fast enough for live
  video. Then show the repo's use: `ultralytics` YOLOv11 fine-tuned for player (and ball)
  detection, conf=0.3, top-2 player selection.
- Keep prose tight and presentable (large headings, short bullets). This is a stage deck,
  not documentation. Make colors/contrast projector-friendly (dark text on light, or a
  clean dark theme via `.streamlit/config.toml`).

### Page 3 — Interactive Lab (the centerpiece)

- Input options, in this priority: (1) pick one of the **bundled sample images** (so the
  demo works with zero network), (2) `st.file_uploader` for the presenter's own image,
  (3) optional `st.camera_input`.
- On "Analyse": run YOLO single-image inference, draw player (and, if confident, ball)
  boxes + labels + confidence; overlay court keypoints if the court model is available.
  Show **inference latency** prominently (audiences love the "X ms" number).
- Show a **before/after** (raw vs. annotated) side by side, and a small table of detected
  objects with confidences. Add a confidence threshold slider so the presenter can show
  precision/recall trade-offs live.
- Everything must be wrapped in try/except with a friendly on-screen message — a missing
  model or a weird image must show a card, not a stack trace.

## GET THE MODELS RUNNING (Plan A — local)

1. **Locate models** via a small registry in `lib/settings.py`. Default search path is
   `07_GUI/models/`; allow override with env var `TENNIS_MODELS_DIR`.
2. If models are missing, **fetch from Kaggle** programmatically. Prefer `kagglehub`:
   ```python
   import kagglehub
   path = kagglehub.dataset_download("benediktvoss/tennisanalytics")
   ```
   Copy/symlink the model files into the models dir. If `kagglehub`/credentials are
   unavailable, show clear instructions (kaggle.com → dataset → Download, or
   `kaggle datasets download -d benediktvoss/tennisanalytics`) and which files go where.
   Never hard-fail; the slides must still work without models.
3. **Cache** loaded models with `@st.cache_resource` so they load once per session, not
   per click. Load YOLO lazily (only when the Lab page first runs inference).
4. Use the existing **device auto-select** (CUDA if present, else CPU). YOLOv11 player is
   small and runs on CPU in well under a second per image — local CPU is the expected
   demo path. Measure real latency on the demo laptop and put the number in the README.

## PLAN B — if local inference is too big / too slow

Decide based on a **measured** budget: if single-image annotated inference on the demo
machine exceeds ~1.5 s (or a model won't fit in RAM/VRAM), switch to remote. Implement an
abstraction so the UI doesn't care: `inference.run_image(img) -> annotations`, backed by a
**provider** chosen via `INFERENCE_BACKEND` env var (`local` | `remote`).

Provide these fallbacks, in order of how well they fit "real-time on stage":

1. **Pre-compute / cache (zero-latency demo safety net).** For each bundled sample image,
   run inference once ahead of time and store the annotated result + JSON. The Lab can
   instantly show cached results for known images and only does live compute for uploads.
   This is the single most reliable stage insurance — always implement it.
2. **Remote GPU HTTP endpoint (true real-time).** Wrap the model in a tiny FastAPI/Gradio
   service on a GPU host (Hugging Face Space, Modal, Replicate, or any cloud GPU) exposing
   `POST /infer` (image in, annotations out). The Streamlit app calls it via `requests`.
   This is the recommended path if local is too slow, because it keeps per-image latency
   low. Put the URL + token in env vars; fall back to local/cached on timeout.
3. **Kaggle GPU — honest caveat.** The user asked about "API/MCP calls to Kaggle for their
   GPU." Be transparent in the README: **Kaggle has no real-time inference endpoint.** What
   Kaggle offers is *batch* kernel execution via the Kaggle API (`kaggle kernels push` /
   `kaggle kernels output`) and Kaggle Models hosting. You can script a notebook that loads
   the model on Kaggle's GPU and processes a batch of images, but turnaround is **minutes**,
   not interactive — fine for prepping cached results (option 1) before the talk, not for
   live single-image latency. So use Kaggle GPU to *generate the cache offline*, and use a
   dedicated endpoint (option 2) for anything live. Implement the Kaggle path as an
   offline cache-builder script (`lib/kaggle_batch.py`), not as the live backend.

Whatever backend is active, the Lab UI shows a small badge ("Local CPU" / "Remote GPU" /
"Cached") so the presenter and audience know what's running.

## CONSTRAINTS & QUALITY BAR

- Reuse `07_GUI/Helpers/*` — import or thinly wrap; do not copy-paste the model definitions.
- Match the repo's existing style (numpy/opencv conventions, BGR handling, the `draw_*`
  helpers in `07_GUI/InferenceOwn.py`). Convert BGR↔RGB correctly for Streamlit display.
- No crashes on: missing models, no GPU, no internet, odd image sizes/aspect ratios,
  grayscale/PNG with alpha. Every external call (Kaggle, remote endpoint) has a timeout
  and a fallback.
- Add a `.streamlit/config.toml` with a projector-friendly theme and `runOnSave = true`.
- Update `requirements.txt` (add `streamlit`, `kagglehub`, `requests`, `fastapi`+`uvicorn`
  only if you implement the remote service). Keep existing pins intact.
- Write `08_TalkApp/README.md`: one-command run (`streamlit run 08_TalkApp/app.py`), how
  models are fetched, the `INFERENCE_BACKEND` switch, measured latency, and a pre-talk
  checklist (download models, warm the cache, test the projector theme).

## SUGGESTED BUILD ORDER

1. Read `07_GUI/Helpers/Inference_Player.py`, `Inference_Ball_TrackNet.py`, and
   `07_GUI/InferenceOwn.py` end to end. Confirm model filenames/paths.
2. Scaffold `08_TalkApp/` (folders, `app.py`, empty pages, `settings.py`).
3. `lib/model_loader.py` + `lib/inference.py`: single-image YOLO path with caching and
   the local/remote/cached provider switch. Verify on a bundled sample image via a tiny
   CLI test before wiring UI.
4. Page 3 (Lab) — get a real annotated image on screen with latency. This de-risks the demo.
5. Pages 1 & 2 (theory slides).
6. Plan-B cache-builder + optional remote endpoint stub.
7. README + pre-talk checklist. Do a full dry run: `streamlit run`, click through all pages,
   kill the network and confirm slides + cached Lab still work.

## DEFINITION OF DONE

- `streamlit run 08_TalkApp/app.py` launches; all three pages render with no console errors.
- Lab annotates a sample image and an uploaded image, shows boxes + confidences + latency.
- With models absent, the app explains how to fetch them instead of crashing.
- With the network down, slides and cached-sample inference still work.
- README documents Plan A, the Plan-B switch, the Kaggle caveat, and the pre-talk checklist.
