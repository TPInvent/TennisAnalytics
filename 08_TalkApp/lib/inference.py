"""Single-image inference with a swappable backend.

The Lab UI calls exactly one function — :func:`run_image` — and never cares
where the compute happens. The backend is chosen by ``INFERENCE_BACKEND``:

  * ``local``  — run YOLO (+ court CNN) on this machine (Plan A, default).
  * ``remote`` — POST the image to a GPU endpoint (Plan B option 2); on any
                 timeout/error fall back to local, then cached.
  * ``cached`` — serve pre-computed results for bundled samples (Plan B option 1,
                 the zero-latency stage safety net); fall back to local for
                 anything unknown (e.g. a presenter's upload).

Single-image wrappers thinly reuse 07_GUI helpers:
  * player: ultralytics YOLO on the array + ``select_top2_confidences``;
  * court:  the ``Court_TN`` CNN + ``calculate_position`` (same transforms).
TrackNet ball detection is intentionally absent here — it needs a 5-frame
window, not a still (see the registry note in settings.py).
"""

from __future__ import annotations

import base64
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import drawing, model_loader, settings

# Court CNN input geometry (matches CourtDatasetHeatmap in 07_GUI).
_COURT_H, _COURT_W = 288, 512
_IMAGENET_MEAN = (0.485, 0.456, 0.406)
_IMAGENET_STD = (0.229, 0.224, 0.225)


class InferenceUnavailable(RuntimeError):
    """Raised when no backend can serve a result (caught by the UI)."""


@dataclass
class Annotations:
    players: list[dict] = field(default_factory=list)
    ball: tuple[int, int] | None = None          # None for single-image (TrackNet needs a clip)
    keypoints: list[tuple] = field(default_factory=list)
    annotated_bgr: np.ndarray | None = None
    latency_ms: float = 0.0
    backend: str = "Local CPU"
    notes: list[str] = field(default_factory=list)

    def to_json(self) -> dict:
        return {
            "players": self.players,
            "ball": list(self.ball) if self.ball else None,
            "keypoints": [list(k) for k in self.keypoints],
            "latency_ms": self.latency_ms,
            "backend": self.backend,
            "notes": self.notes,
        }


# --------------------------------------------------------------------------- #
# Local single-image wrappers
# --------------------------------------------------------------------------- #
def _player_predictions(image_bgr: np.ndarray, conf: float) -> list[dict]:
    """Top-2 player boxes for one image. Reuses select_top2_confidences and the
    repo's conf threshold / class-0 filter — just on an array, not a folder.
    """
    from Helpers.Inference_Player import select_top2_confidences

    model = model_loader.load_player_model(str(settings.model("player").path))
    device = model_loader.get_device()
    results = model.predict(
        source=image_bgr, conf=conf, save=False, device=device, verbose=False
    )

    detections: list[dict] = []
    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        for box in boxes:
            if int(box.cls[0].item()) != 0:  # class 0 == player, as in 07_GUI
                continue
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            detections.append(
                {
                    "xtl": x1, "ytl": y1, "xbr": x2, "ybr": y2,
                    "confidence": box.conf[0].item(), "class_label": 0,
                }
            )
    # select_top2_confidences expects a list-of-frames; we have one frame.
    return select_top2_confidences([detections])[0]


def _court_keypoints(image_bgr: np.ndarray) -> list[tuple]:
    """15 court keypoints for one image via the Court_TN heatmap CNN."""
    import torch
    from Helpers.Inference_Court_Detection import calculate_position

    model = model_loader.load_court_model(str(settings.model("court").path))
    device = model_loader.get_device()

    h, w = image_bgr.shape[:2]
    rgb = cv2.cvtColor(drawing.ensure_bgr3(image_bgr), cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (_COURT_W, _COURT_H)).astype(np.float32) / 255.0
    resized = (resized - np.array(_IMAGENET_MEAN)) / np.array(_IMAGENET_STD)
    tensor = torch.from_numpy(resized.transpose(2, 0, 1)).float().unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)  # (1, 15, H, W)

    # Scale each axis independently so non-16:9 uploads still land sensibly.
    ratio_x, ratio_y = w / _COURT_W, h / _COURT_H
    keypoints: list[tuple] = []
    for i in range(output.shape[1]):
        heat = output[0, i].cpu().numpy()
        kx, ky = calculate_position(heat, threshold_probability=0.5)
        if kx is None or (isinstance(kx, float) and np.isnan(kx)):
            keypoints.append((np.nan, np.nan))
        else:
            keypoints.append((int(kx * ratio_x), int(ky * ratio_y)))
    return keypoints


def _annotate(image_bgr: np.ndarray, ann: Annotations) -> np.ndarray:
    out = image_bgr.copy()
    if ann.keypoints:
        out = drawing.draw_keypoints(out, ann.keypoints)
    if ann.ball:
        out = drawing.draw_balls(out, [ann.ball])
    if ann.players:
        out = drawing.draw_players(out, ann.players)
    return out


def _run_local(image_bgr: np.ndarray, conf: float, do_court: bool) -> Annotations:
    if not settings.model("player").exists():
        raise InferenceUnavailable(
            "The player model is not available locally. Fetch the models (see the "
            "banner) or switch INFERENCE_BACKEND to 'cached'/'remote'."
        )

    t0 = time.perf_counter()
    ann = Annotations(backend=f"Local {model_loader.device_label()}")
    ann.players = _player_predictions(image_bgr, conf)

    if do_court:
        if settings.model("court").exists():
            try:
                ann.keypoints = _court_keypoints(image_bgr)
            except Exception as exc:  # noqa: BLE001 — court is optional, never fatal
                ann.notes.append(f"Court keypoints skipped: {exc}")
        else:
            ann.notes.append("Court model absent — keypoints skipped.")

    ann.notes.append(
        "Ball (TrackNet) needs a 5-frame clip, so it's not run on a single still."
    )
    ann.annotated_bgr = _annotate(image_bgr, ann)
    ann.latency_ms = (time.perf_counter() - t0) * 1000.0
    model_loader.clear_gpu_memory()
    return ann


# --------------------------------------------------------------------------- #
# Remote backend (Plan B option 2) — GPU HTTP endpoint
# --------------------------------------------------------------------------- #
def _run_remote(image_bgr: np.ndarray, conf: float, do_court: bool) -> Annotations:
    import requests

    if not settings.REMOTE_INFER_URL:
        raise InferenceUnavailable("REMOTE_INFER_URL is not set.")

    _, buf = cv2.imencode(".jpg", image_bgr)
    payload = {
        "image_b64": base64.b64encode(buf.tobytes()).decode("ascii"),
        "conf": conf,
        "do_court": do_court,
    }
    headers = {"Authorization": f"Bearer {settings.REMOTE_INFER_TOKEN}"} if settings.REMOTE_INFER_TOKEN else {}

    t0 = time.perf_counter()
    resp = requests.post(
        settings.REMOTE_INFER_URL.rstrip("/") + "/infer",
        json=payload, headers=headers, timeout=settings.REMOTE_TIMEOUT_S,
    )
    resp.raise_for_status()
    data = resp.json()

    ann = Annotations(
        players=data.get("players", []),
        ball=tuple(data["ball"]) if data.get("ball") else None,
        keypoints=[tuple(k) for k in data.get("keypoints", [])],
        backend="Remote GPU",
        notes=data.get("notes", []),
    )
    ann.annotated_bgr = _annotate(image_bgr, ann)
    ann.latency_ms = (time.perf_counter() - t0) * 1000.0
    return ann


# --------------------------------------------------------------------------- #
# Cached backend (Plan B option 1) — pre-computed sample results
# --------------------------------------------------------------------------- #
def cache_paths(cache_key: str) -> tuple[Path, Path]:
    return (
        settings.CACHE_DIR / f"{cache_key}.json",
        settings.CACHE_DIR / f"{cache_key}.png",
    )


def has_cache(cache_key: str | None) -> bool:
    if not cache_key:
        return False
    jp, ip = cache_paths(cache_key)
    return jp.is_file() and ip.is_file()


def _run_cached(cache_key: str | None) -> Annotations:
    if not has_cache(cache_key):
        raise InferenceUnavailable(f"No cached result for '{cache_key}'.")
    jp, ip = cache_paths(cache_key)
    data = json.loads(jp.read_text(encoding="utf-8"))
    annotated = cv2.imread(str(ip))
    ann = Annotations(
        players=data.get("players", []),
        ball=tuple(data["ball"]) if data.get("ball") else None,
        keypoints=[tuple(k) for k in data.get("keypoints", [])],
        annotated_bgr=annotated,
        latency_ms=data.get("latency_ms", 0.0),
        backend="Cached",
        notes=data.get("notes", []) + ["Served from pre-computed cache."],
    )
    return ann


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #
def run_image(
    image_bgr: np.ndarray,
    *,
    conf: float = settings.DEFAULT_CONF,
    do_court: bool = True,
    cache_key: str | None = None,
    backend: str | None = None,
) -> Annotations:
    """Annotate one BGR image. Picks the backend and degrades gracefully.

    Order of fallbacks keeps the demo alive: a configured backend failing never
    raises to the UI unless *every* option is exhausted.
    """
    backend = (backend or settings.INFERENCE_BACKEND).lower()
    image_bgr = drawing.ensure_bgr3(image_bgr)
    errors: list[str] = []

    if backend == "cached":
        try:
            return _run_cached(cache_key)
        except InferenceUnavailable as exc:
            errors.append(str(exc))
        backend = "local"  # unknown image → compute it live

    if backend == "remote":
        try:
            return _run_remote(image_bgr, conf, do_court)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Remote failed: {exc}")
        try:
            ann = _run_local(image_bgr, conf, do_court)
            ann.notes.append("Fell back to local after remote failure.")
            return ann
        except InferenceUnavailable as exc:
            errors.append(str(exc))
        if has_cache(cache_key):
            return _run_cached(cache_key)
        raise InferenceUnavailable(" | ".join(errors))

    # backend == "local" (default)
    try:
        return _run_local(image_bgr, conf, do_court)
    except InferenceUnavailable as exc:
        errors.append(str(exc))
        if has_cache(cache_key):
            ann = _run_cached(cache_key)
            ann.notes.append("Local model absent — served cached result instead.")
            return ann
        raise InferenceUnavailable(" | ".join(errors))


# --------------------------------------------------------------------------- #
# Tiny CLI smoke test (Plan A de-risking before wiring the UI)
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Single-image inference smoke test")
    parser.add_argument("image", help="path to a tennis still")
    parser.add_argument("--no-court", action="store_true")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"Could not read image: {args.image}")
    result = run_image(img, do_court=not args.no_court)
    print(json.dumps(result.to_json(), indent=2))
    out_path = Path(args.image).with_suffix(".annotated.png")
    cv2.imwrite(str(out_path), result.annotated_bgr)
    print(f"Annotated image written to {out_path}")
