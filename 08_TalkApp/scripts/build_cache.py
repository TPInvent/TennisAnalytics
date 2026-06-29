"""Pre-compute annotated results for the bundled samples (Plan B, option 1).

This is the single most reliable stage safety net: run inference once, ahead of
the talk, and the Lab can serve the result instantly (and offline) for known
samples. Requires the models to be present locally.

Run:  python 08_TalkApp/scripts/build_cache.py
Then set INFERENCE_BACKEND=cached for a zero-compute, zero-network demo.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lib import inference, settings  # noqa: E402


def main() -> int:
    if not settings.model("player").exists():
        print(
            "Player model not found — cannot build the cache.\n"
            f"Place models in {settings.MODELS_DIR} (see README) and retry."
        )
        return 1

    samples = sorted(settings.SAMPLE_IMAGES_DIR.glob("*.jpg")) + sorted(
        settings.SAMPLE_IMAGES_DIR.glob("*.png")
    )
    if not samples:
        print("No sample images. Run scripts/make_sample_images.py first.")
        return 1

    settings.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    do_court = settings.model("court").exists()

    for path in samples:
        img = cv2.imread(str(path))
        if img is None:
            print(f"  skip (unreadable): {path.name}")
            continue
        # Force the local backend so we actually compute (not read an old cache).
        ann = inference.run_image(img, do_court=do_court, backend="local")
        key = path.stem
        json_path, img_path = inference.cache_paths(key)
        json_path.write_text(json.dumps(ann.to_json(), indent=2), encoding="utf-8")
        cv2.imwrite(str(img_path), ann.annotated_bgr)
        print(f"  cached {key}: {len(ann.players)} players, {ann.latency_ms:.0f} ms")

    print(f"\nDone. Cache written to {settings.CACHE_DIR}")
    print("Set INFERENCE_BACKEND=cached to serve these instantly during the talk.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
