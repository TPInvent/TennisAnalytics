# Build the Lab cache on Kaggle (no model on your laptop)

Kaggle has **no real-time inference endpoint** — kernels run in *batch* (minutes),
not as an HTTP service. But Kaggle already has the models *and* real tennis
frames, so it's the perfect place to **pre-compute the cache** once. The demo
laptop then serves those results instantly with `INFERENCE_BACKEND=cached` — no
model, no torch, no network on stage.

## Easiest path — browser (no CLI, no setup)

1. Go to kaggle.com → **Create → New Notebook**.
2. **Add Input** → search `benediktvoss/tennisanalytics` → add it.
3. Paste all of [`build_cache_kernel.py`](build_cache_kernel.py) into a cell → **Run All**.
   (CPU is fine; flip to GPU in Settings if you want it faster.)
4. **Output** tab → **Download** the `talk_cache/` folder.
5. On your laptop, copy the contents into the app:
   - `talk_cache/raw_frames/*.jpg` → `08_TalkApp/assets/sample_images/`
   - `talk_cache/cache/*`          → `08_TalkApp/assets/cache/`
6. Run the talk:
   ```powershell
   $env:INFERENCE_BACKEND="cached"; uv run streamlit run app.py
   ```
   Pick a sample → it annotates **instantly**, fully offline.

> Tweak `N_SAMPLES` at the top of the script for more/fewer cached frames.

## Alternative — Kaggle CLI (scripted)

```bash
uv pip install kaggle            # configure ~/.kaggle/kaggle.json first
# edit kernel-metadata.json: set "id" to "<your-username>/tennis-talk-build-cache"
kaggle kernels push -p 08_TalkApp/kaggle
# wait a few minutes for it to finish, then:
kaggle kernels output <your-username>/tennis-talk-build-cache -p 08_TalkApp/assets/cache
```

(`lib/kaggle_batch.py` wraps these two commands.)

## Why not call Kaggle live from the app?

Because there's nothing to call — Kaggle exposes batch kernels and model *storage*,
not a low-latency `POST /infer`. For genuinely live inference on a presenter's
own upload, host the model on a Hugging Face Space (or Modal/Replicate) and use
`INFERENCE_BACKEND=remote` with `remote/server.py`. For a scripted talk, the
cached path here is more reliable and needs no live connection at all.
