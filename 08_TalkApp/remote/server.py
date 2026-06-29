"""Optional remote GPU inference service (Plan B, option 2).

A tiny FastAPI app exposing POST /infer (image in → annotations out), meant to
run on a GPU host (Hugging Face Space, Modal, Replicate, any cloud GPU). The
Streamlit Lab calls it when INFERENCE_BACKEND=remote, and falls back to local /
cached on timeout. This keeps per-image latency low when the demo laptop is too
slow for the ~1.5s budget.

Run on the GPU host (needs torch + ultralytics + the model files):
    uv pip install fastapi uvicorn
    REMOTE_INFER_TOKEN=secret uvicorn remote.server:app --host 0.0.0.0 --port 8000

Then on the laptop:
    INFERENCE_BACKEND=remote REMOTE_INFER_URL=https://host:8000 \
    REMOTE_INFER_TOKEN=secret streamlit run 08_TalkApp/app.py

This is a stub: it reuses the exact same single-image wrappers as the local
backend (lib.inference), so behaviour is identical — only the machine changes.
"""

from __future__ import annotations

import base64
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

try:
    from fastapi import FastAPI, Header, HTTPException
    from pydantic import BaseModel
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Install the remote deps first: uv pip install fastapi uvicorn") from exc

from lib import inference  # noqa: E402

app = FastAPI(title="Tennis CV — Remote Inference")
_TOKEN = os.environ.get("REMOTE_INFER_TOKEN", "").strip()


class InferRequest(BaseModel):
    image_b64: str
    conf: float = 0.3
    do_court: bool = True


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/infer")
def infer(req: InferRequest, authorization: str | None = Header(default=None)) -> dict:
    if _TOKEN and authorization != f"Bearer {_TOKEN}":
        raise HTTPException(status_code=401, detail="bad token")

    raw = base64.b64decode(req.image_b64)
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="could not decode image")

    # Force local compute on the GPU host; the client draws the overlay itself.
    ann = inference.run_image(img, conf=req.conf, do_court=req.do_court, backend="local")
    return ann.to_json()
