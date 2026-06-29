"""Kaggle notebook: build the Lab cache on Kaggle's machine.

WHY: Kaggle has no live inference endpoint, but it DOES have your models and
real tennis frames. So we run inference here (once), and download the results.
The demo laptop then serves them instantly via INFERENCE_BACKEND=cached — with
no model, no torch, and no network needed on stage.

HOW TO USE (browser, zero setup):
  1. New Notebook on kaggle.com → Add Input → the `benediktvoss/tennisanalytics`
     dataset.  → Settings → Accelerator: None (CPU is fine) or GPU.
  2. Paste this whole file into a cell and Run All.
  3. It writes raw frames + cache files under /kaggle/working/talk_cache/.
  4. Notebook → Output → Download. On your laptop, copy:
        raw_frames/*.jpg   →  08_TalkApp/assets/sample_images/
        cache/*            →  08_TalkApp/assets/cache/
  5. Run the talk:  INFERENCE_BACKEND=cached  uv run streamlit run app.py

Self-contained: it does NOT import the repo (Kaggle can't see it). The Court_TN
net is copied verbatim from 07_GUI so keypoints match; it's wrapped in try/except
so a failure there never breaks the (more important) player cache.
"""

from __future__ import annotations

import json
import time
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np

# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
N_SAMPLES = 4                       # how many frames to cache
FRAME_W, FRAME_H = 1280, 720        # repo standard size
CONF = 0.3                          # matches Inference_Player.py
DO_COURT = True

INPUT_ROOT = Path("/kaggle/input")
OUT_ROOT = Path("/kaggle/working/talk_cache")
RAW_DIR = OUT_ROOT / "raw_frames"
CACHE_DIR = OUT_ROOT / "cache"

# Same palette as 07_GUI/InferenceOwn.py (BGR).
COL_PLAYER = (255, 0, 40)    # #2800ff
COL_COURT = (97, 235, 52)    # #34eb61


# --------------------------------------------------------------------------- #
# Environment / diagnostics — run this FIRST so failures are obvious
# --------------------------------------------------------------------------- #
def ensure_ultralytics():
    """Kaggle's base image may not ship ultralytics; install it if missing.

    Needs the kernel's **Internet** toggle ON (Settings → Internet → On, which in
    turn needs a phone-verified Kaggle account). If it can't be made importable we
    stop with a clear, actionable message rather than a raw traceback.
    """
    try:
        import ultralytics  # noqa: F401
        print("ultralytics: already available")
        return
    except ImportError:
        pass

    import subprocess
    import sys

    print("ultralytics not found — attempting install (requires Internet: On)…")
    for args in (
        [sys.executable, "-m", "pip", "install", "-q", "ultralytics"],
        [sys.executable, "-m", "pip", "install", "-q", "--no-deps", "ultralytics"],
    ):
        try:
            subprocess.run(args, check=True)
            import ultralytics  # noqa: F401
            print("ultralytics: installed OK")
            return
        except Exception:  # noqa: BLE001 — try the next strategy
            continue

    raise SystemExit(
        "\n" + "!" * 64 + "\n"
        "Could not import or install `ultralytics`, and the network is unreachable.\n"
        "This is the kernel's Internet being OFF — not a problem with your models\n"
        "(the DIAGNOSTICS above shows YOLOv11_Player.pt was found fine).\n\n"
        "FIX: in the notebook's right sidebar →\n"
        "  Settings / Session options → Internet → On   (needs a phone-verified\n"
        "  Kaggle account: Account → Phone Verification), then Run All again.\n\n"
        "Offline alternative: Add Input → search a public 'ultralytics' wheel\n"
        "dataset, then `pip install --no-index --find-links <that path> ultralytics`.\n"
        + "!" * 64
    )


def diagnostics():
    """Print what's actually mounted so 'model not found' is debuggable."""
    print("=" * 60)
    print("DIAGNOSTICS — contents of", INPUT_ROOT)
    if not INPUT_ROOT.exists():
        print("  /kaggle/input does not exist — are you running on Kaggle?")
        return
    datasets = sorted(p for p in INPUT_ROOT.iterdir() if p.is_dir())
    print(f"  attached inputs ({len(datasets)}):", [p.name for p in datasets] or "NONE")
    pts = list(INPUT_ROOT.rglob("*.pt")) + list(INPUT_ROOT.rglob("*.pth"))
    print(f"  model files (*.pt/*.pth): {len(pts)}")
    for p in pts[:20]:
        print("     ", p)
    n_jpg = sum(1 for _ in INPUT_ROOT.rglob("*.jpg"))
    print(f"  .jpg frames found: {n_jpg}")
    print("=" * 60)


# --------------------------------------------------------------------------- #
# Locate models + frames anywhere under the mounted dataset
# --------------------------------------------------------------------------- #
def find_one(*patterns: str) -> Path | None:
    """First file matching any of the patterns (case-insensitive), anywhere."""
    for pattern in patterns:
        hits = sorted(
            p for p in INPUT_ROOT.rglob("*")
            if p.is_file() and p.name.lower() == pattern.lower()
        )
        if hits:
            return hits[0]
    # Looser fallback: match by stem substring (e.g. any "*player*.pt").
    for pattern in patterns:
        stem = pattern.lower().split(".")[0]
        ext = "." + pattern.lower().split(".")[-1]
        hits = sorted(
            p for p in INPUT_ROOT.rglob("*")
            if p.is_file() and p.suffix.lower() == ext and stem.split("_")[-1] in p.name.lower()
        )
        if hits:
            return hits[0]
    return None


def pick_frames(n: int) -> list[Path]:
    """Pick n real .jpg frames, spaced out for visual variety."""
    jpgs = [p for p in INPUT_ROOT.rglob("*.jpg") if "thumb" not in p.name.lower()]
    jpgs = sorted(jpgs)
    if not jpgs:
        return []
    step = max(1, len(jpgs) // (n + 1))
    return jpgs[step : step * (n + 1) : step][:n]


# --------------------------------------------------------------------------- #
# Court_TN — copied verbatim from 07_GUI/Helpers/Inference_Court_Detection.py
# so cached keypoints are identical. (Kaggle can't import the repo.)
# --------------------------------------------------------------------------- #
def _build_court_model(model_path: Path, device):
    import torch
    import torch.nn as nn

    class ConvBlock(nn.Module):
        def __init__(self, i, o, k=3, p=1, s=1, bias=True):
            super().__init__()
            self.block = nn.Sequential(
                nn.Conv2d(i, o, k, stride=s, padding=p, bias=bias), nn.ReLU(), nn.BatchNorm2d(o)
            )

        def forward(self, x):
            return self.block(x)

    class Court_TN(nn.Module):
        def __init__(self, input_size=1, output_size=15):
            super().__init__()
            c = input_size * 3
            self.conv1, self.conv2 = ConvBlock(c, 64), ConvBlock(64, 64)
            self.pool1 = nn.MaxPool2d(2, 2)
            self.conv3, self.conv4 = ConvBlock(64, 128), ConvBlock(128, 128)
            self.pool2 = nn.MaxPool2d(2, 2)
            self.conv5, self.conv6, self.conv7 = ConvBlock(128, 256), ConvBlock(256, 256), ConvBlock(256, 256)
            self.pool3 = nn.MaxPool2d(2, 2)
            self.conv8, self.conv9, self.conv10 = ConvBlock(256, 512), ConvBlock(512, 512), ConvBlock(512, 512)
            self.up1 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv11, self.conv12, self.conv13 = ConvBlock(768, 256), ConvBlock(256, 256), ConvBlock(256, 256)
            self.up2 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv14, self.conv15 = ConvBlock(384, 128), ConvBlock(128, 128)
            self.up3 = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv16, self.conv17 = ConvBlock(192, 64), ConvBlock(64, 64)
            self.conv18 = nn.Conv2d(64, output_size, 1, padding=0)

        def forward(self, x):
            x1 = self.conv2(self.conv1(x)); x2 = self.pool1(x1)
            x2 = self.conv4(self.conv3(x2)); x3 = self.pool2(x2)
            x3 = self.conv7(self.conv6(self.conv5(x3))); x4 = self.pool3(x3)
            x4 = self.conv10(self.conv9(self.conv8(x4)))
            x5 = torch.cat([self.up1(x4), x3], 1); x5 = self.conv13(self.conv12(self.conv11(x5)))
            x6 = torch.cat([self.up2(x5), x2], 1); x6 = self.conv15(self.conv14(x6))
            x7 = torch.cat([self.up3(x6), x1], 1); x7 = self.conv17(self.conv16(x7))
            return torch.sigmoid(self.conv18(x7))

    model = Court_TN(1, 15)
    sd = torch.load(model_path, map_location=device, weights_only=True)
    if any(k.startswith("module.") for k in sd):
        sd = OrderedDict((k.replace("module.", ""), v) for k, v in sd.items())
    model.load_state_dict(sd)
    return model.to(device).eval()


def _court_keypoints(model, img_bgr, device):
    import torch

    h, w = img_bgr.shape[:2]
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    r = cv2.resize(rgb, (512, 288)).astype(np.float32) / 255.0
    r = (r - np.array([0.485, 0.456, 0.406])) / np.array([0.229, 0.224, 0.225])
    t = torch.from_numpy(r.transpose(2, 0, 1)).float().unsqueeze(0).to(device)
    with torch.no_grad():
        out = model(t)
    rx, ry = w / 512, h / 288
    pts = []
    for i in range(out.shape[1]):
        heat = (out[0, i].cpu().numpy() > 0.5).astype(np.uint8)
        nl, _, stats, cents = cv2.connectedComponentsWithStats(heat, connectivity=8)
        if nl > 1:
            lbl = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            pts.append((int(cents[lbl][0] * rx), int(cents[lbl][1] * ry)))
        else:
            pts.append((float("nan"), float("nan")))
    return pts


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    diagnostics()
    ensure_ultralytics()

    import torch
    from ultralytics import YOLO

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    yolo_path = find_one("YOLOv11_Player.pt")
    court_path = find_one("CourtTracking.pth")
    print("player model:", yolo_path)
    print("court  model:", court_path)
    if yolo_path is None:
        raise SystemExit(
            "YOLOv11_Player.pt not found under /kaggle/input.\n"
            "Check the DIAGNOSTICS listing above:\n"
            "  - If 'attached inputs' is empty → Add Input → benediktvoss/tennisanalytics.\n"
            "  - If the dataset is attached but has NO *.pt/*.pth files, the models live\n"
            "    in a separate Kaggle Models entry — attach that too (Add Input → Models),\n"
            "    or upload YOLOv11_Player.pt as a small private dataset and attach it."
        )

    yolo = YOLO(str(yolo_path))
    court_model = None
    if DO_COURT and court_path is not None:
        try:
            court_model = _build_court_model(court_path, device)
        except Exception as exc:  # noqa: BLE001
            print("court model load failed (skipping keypoints):", exc)

    frames = pick_frames(N_SAMPLES)
    print(f"selected {len(frames)} frames")
    if not frames:
        raise SystemExit("No .jpg frames found under /kaggle/input.")

    for i, src in enumerate(frames, 1):
        img = cv2.imread(str(src))
        if img is None:
            continue
        img = cv2.resize(img, (FRAME_W, FRAME_H))
        key = f"sample_{i:02d}"

        # Raw frame the laptop will show in the "Raw" pane.
        cv2.imwrite(str(RAW_DIR / f"{key}.jpg"), img)

        t0 = time.perf_counter()
        res = yolo.predict(source=img, conf=CONF, save=False, device=device, verbose=False)
        players = []
        for r in res:
            if r.boxes is None:
                continue
            for b in r.boxes:
                if int(b.cls[0].item()) != 0:
                    continue
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                players.append(
                    {"xtl": x1, "ytl": y1, "xbr": x2, "ybr": y2,
                     "confidence": b.conf[0].item(), "class_label": 0}
                )
        players = sorted(players, key=lambda p: p["confidence"], reverse=True)[:2]

        keypoints = []
        if court_model is not None:
            try:
                keypoints = _court_keypoints(court_model, img, device)
            except Exception as exc:  # noqa: BLE001
                print(f"  {key}: court skipped: {exc}")
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Draw the annotated PNG the laptop will show in the "Annotated" pane.
        ann = img.copy()
        for kp in keypoints:
            if kp[0] == kp[0]:  # not NaN
                cv2.circle(ann, (int(kp[0]), int(kp[1])), 4, COL_COURT, -1, cv2.LINE_AA)
        for p in players:
            x1, y1, x2, y2 = map(lambda v: int(float(v)), (p["xtl"], p["ytl"], p["xbr"], p["ybr"]))
            cv2.rectangle(ann, (x1, y1), (x2, y2), COL_PLAYER, 2)
            label = f"player {p['confidence']:.2f}"
            (tw, th), bs = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            yy = max(y1, th + bs + 2)
            cv2.rectangle(ann, (x1, yy - th - bs - 2), (x1 + tw + 4, yy), COL_PLAYER, -1)
            cv2.putText(ann, label, (x1 + 2, yy - bs), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(CACHE_DIR / f"{key}.png"), ann)

        payload = {
            "players": players,
            "ball": None,  # TrackNet needs a 5-frame clip, not a still
            "keypoints": [[float(a), float(b)] for a, b in keypoints],
            "latency_ms": latency_ms,
            "backend": "Cached (built on Kaggle)",
            "notes": [f"source frame: {src.name}",
                      "Ball (TrackNet) needs a 5-frame clip — not run on a single still."],
        }
        (CACHE_DIR / f"{key}.json").write_text(json.dumps(payload, indent=2))
        print(f"  {key}: {len(players)} players, {latency_ms:.0f} ms  <- {src.name}")

    print("\nDone. Download /kaggle/working/talk_cache/ and copy into 08_TalkApp/assets/.")


if __name__ == "__main__":
    main()
