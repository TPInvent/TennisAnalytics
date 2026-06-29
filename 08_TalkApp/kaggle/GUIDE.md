# Detailed guide — build the Lab cache on Kaggle (step by step)

Goal: run the models **once on Kaggle**, download the annotated results, and let
the talk laptop serve them instantly with `INFERENCE_BACKEND=cached` — no model,
no torch, no network on stage.

Two routes below. **Route A (browser)** is the recommended one — no CLI, no local
install. Route B is the scripted CLI version. Troubleshooting is at the end.

---

## Route A — Browser (recommended, ~10 min)

### 1. Sign in
- Go to <https://www.kaggle.com> and sign in (free account). If you've never run
  a notebook before, open **Settings → Account → Phone verification** and verify
  your phone — Kaggle requires this before it lets a notebook use the **Internet**
  toggle and accelerators.

### 2. Create a notebook
- Top-left **Create → New Notebook**. A notebook editor opens with one code cell.

### 3. Attach the data + models
- Right sidebar → **Input → + Add Input**.
- In the search box type `benediktvoss/tennisanalytics`.
- Click the **＋** on the dataset to attach it. It mounts read-only under
  `/kaggle/input/tennisanalytics/`.
- **Important:** the model weights (`YOLOv11_Player.pt`, `CourtTracking.pth`) may
  or may not be inside that dataset. Don't worry yet — the script's DIAGNOSTICS
  step will tell you in step 6. If they're missing, see **Troubleshooting → "model
  not found"**.

### 4. Turn Internet ON
- Right sidebar → **Settings** (or the **⋮** / "Session options").
- Set **Internet → On**. (This lets the script `pip install ultralytics` if the
  base image doesn't have it. Requires the phone verification from step 1.)
- **Accelerator** can stay **None** (CPU). A still image takes well under a second;
  GPU is optional.

### 5. Paste the script
- Click the empty code cell.
- Open `08_TalkApp/kaggle/build_cache_kernel.py` on your machine, copy **the whole
  file**, and paste it into the cell.

### 6. Run it
- Press **Run All** (the ▶▶ button) or `Ctrl+Enter` in the cell.
- Read the output top-to-bottom. You should see:
  ```
  ============================================================
  DIAGNOSTICS — contents of /kaggle/input
    attached inputs (1): ['tennisanalytics']
    model files (*.pt/*.pth): 2
       /kaggle/input/tennisanalytics/.../YOLOv11_Player.pt
       /kaggle/input/tennisanalytics/.../CourtTracking.pth
    .jpg frames found: 1234
  ============================================================
  device: cpu
  player model: /kaggle/input/.../YOLOv11_Player.pt
  ...
    sample_01: 2 players, 380 ms  <- 0042.jpg
    sample_02: 2 players, 350 ms  <- 0815.jpg
  Done. Download /kaggle/working/talk_cache/ ...
  ```
- If `model files (*.pt/*.pth): 0` → jump to **Troubleshooting**.

### 7. Download the results
- Right sidebar → **Output** (or **Data → Output**). You'll see a `talk_cache/`
  folder with `raw_frames/` and `cache/`.
- Click the **⋮ / Download** to download `talk_cache` as a zip. (If you only see
  individual files, download the `cache/*.json`, `cache/*.png`, and
  `raw_frames/*.jpg` — you need all three groups.)

### 8. Put the files in the app
- Unzip on your laptop. Copy:
  - everything in `talk_cache/raw_frames/`  →  `08_TalkApp/assets/sample_images/`
  - everything in `talk_cache/cache/`        →  `08_TalkApp/assets/cache/`
- After copying you should have, for each sample, a matching trio, e.g.:
  ```
  08_TalkApp/assets/sample_images/sample_01.jpg     (raw)
  08_TalkApp/assets/cache/sample_01.png             (annotated)
  08_TalkApp/assets/cache/sample_01.json            (boxes + latency)
  ```
  The names must match (the app keys the cache off the raw file's stem).

### 9. Run the talk in cached mode
PowerShell, from `08_TalkApp/`:
```powershell
$env:INFERENCE_BACKEND="cached"
uv run streamlit run app.py
```
Open the **Interactive Lab** → pick `sample_01` → **Analyse**. It shows the
annotated image, boxes, confidences and latency **instantly**, fully offline. The
badge reads **backend · Cached**.

> To go back to live local inference later: `Remove-Item Env:\INFERENCE_BACKEND`
> (or open a fresh terminal) and run normally.

---

## Route B — Kaggle CLI (scripted)

```bash
# one-time
uv pip install kaggle
# Kaggle → Settings → API → "Create New Token" downloads kaggle.json
#   put it at  C:\Users\<you>\.kaggle\kaggle.json

# edit 08_TalkApp/kaggle/kernel-metadata.json:
#   "id": "<your-kaggle-username>/tennis-talk-build-cache"

kaggle kernels push -p 08_TalkApp/kaggle
# wait a few minutes (check status):
kaggle kernels status <your-username>/tennis-talk-build-cache
# pull the outputs straight into the cache dir:
kaggle kernels output <your-username>/tennis-talk-build-cache -p 08_TalkApp/assets/cache
# move the raw_frames/*.jpg from that output into assets/sample_images/
```
Then run step 9 above. (`lib/kaggle_batch.py` wraps push/output if you'd rather
call it from Python.)

---

## Troubleshooting

**`ModuleNotFoundError: No module named 'ultralytics'`**
The kernel had Internet off so it couldn't install it. Fix: Settings → Internet →
On (needs phone verification), then Run All again. The script auto-installs it.

**`SystemExit: YOLOv11_Player.pt not found` / DIAGNOSTICS shows `model files: 0`**
The attached dataset doesn't contain the weights. Options, easiest first:
1. **You have the .pt file locally / in Drive:** Kaggle → **Create → New Dataset**,
   upload `YOLOv11_Player.pt` (and `CourtTracking.pth`), make it private. Back in
   the notebook: **Add Input** → your new dataset. Re-run. (This is the most
   reliable fix — the cache can only be built where the weights actually are.)
2. **The weights are a Kaggle *Models* entry, not a dataset:** Add Input → switch
   the tab to **Models** → search/attach it.
3. Confirm by reading the DIAGNOSTICS list — it prints every `.pt`/`.pth` path it
   can see under `/kaggle/input`.

**`.jpg frames found: 0`**
The dataset attached but has no images (or only videos). Edit the top of the
script: point `pick_frames` at the right subfolder, or attach a dataset that has
extracted frames. As a fallback you can upload a few tennis stills as a dataset
and attach them.

**Output download only gives single files**
Select the `talk_cache` folder node in the Output panel and use its ⋮ → Download,
or zip it in a final cell: `import shutil; shutil.make_archive('/kaggle/working/talk_cache','zip','/kaggle/working/talk_cache')`
then download the single zip.

**On the laptop the Raw and Annotated panes don't match**
Make sure each `raw_frames/sample_XX.jpg` went to `assets/sample_images/` and the
matching `sample_XX.png`/`.json` went to `assets/cache/`. Same stem on both sides.

**I just want it instant without any of this**
If you can get `YOLOv11_Player.pt` onto your laptop even once, run locally instead:
```powershell
uv sync --extra local                 # installs torch + ultralytics
# put the .pt files in 07_GUI/models/
uv run python scripts/build_cache.py  # builds assets/cache/ from the bundled samples
$env:INFERENCE_BACKEND="cached"; uv run streamlit run app.py
```
This needs the weights on the laptop once, but then the talk is identical and
instant — and you skip Kaggle entirely.
