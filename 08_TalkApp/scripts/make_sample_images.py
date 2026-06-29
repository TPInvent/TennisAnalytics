"""Generate bundled placeholder tennis stills so the Lab works fully offline.

These are *synthetic* (a drawn court + player silhouettes + a ball), not real
footage — the real images live in the Kaggle dataset. They exist so that:
  * the sample picker always has something to show with zero network;
  * drawing/overlay code can be exercised end to end;
  * the "models absent" path can be demoed (raw image still renders).

Run:  python 08_TalkApp/scripts/make_sample_images.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

OUT_DIR = Path(__file__).resolve().parent.parent / "assets" / "sample_images"
W, H = 1280, 720

COURT_BLUE = (140, 90, 30)      # BGR — hard-court blue
LINE = (245, 245, 245)
NET = (210, 210, 210)


def _court(bg: tuple[int, int, int]) -> np.ndarray:
    img = np.full((H, H), 0, np.uint8)  # placeholder, replaced below
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = bg
    # Perspective-ish court: outer doubles lines as a trapezoid.
    top = [(440, 180), (840, 180)]
    bot = [(180, 660), (1100, 660)]
    quad = np.array([top[0], top[1], bot[1], bot[0]], np.int32)
    cv2.fillPoly(img, [quad], COURT_BLUE)
    cv2.polylines(img, [quad], True, LINE, 3, cv2.LINE_AA)
    # Net across the middle.
    cv2.line(img, (250, 430), (1030, 430), NET, 3, cv2.LINE_AA)
    # Service line + center service line (rough).
    cv2.line(img, (360, 320), (910, 320), LINE, 2, cv2.LINE_AA)
    cv2.line(img, (635, 320), (640, 430), LINE, 2, cv2.LINE_AA)
    # Center mark on baseline.
    cv2.line(img, (640, 645), (640, 660), LINE, 2, cv2.LINE_AA)
    return img


def _player(img: np.ndarray, cx: int, cy: int, scale: float, color: tuple[int, int, int]) -> None:
    """Crude humanoid silhouette so detectors have a person-like blob."""
    h = int(120 * scale)
    w = int(34 * scale)
    cv2.circle(img, (cx, cy - h // 2 - int(14 * scale)), int(13 * scale), color, -1, cv2.LINE_AA)
    cv2.rectangle(img, (cx - w // 2, cy - h // 2), (cx + w // 2, cy + h // 2), color, -1)
    # legs
    cv2.line(img, (cx, cy + h // 2), (cx - w // 2, cy + h), color, int(8 * scale), cv2.LINE_AA)
    cv2.line(img, (cx, cy + h // 2), (cx + w // 2, cy + h), color, int(8 * scale), cv2.LINE_AA)


def _ball(img: np.ndarray, x: int, y: int) -> None:
    cv2.circle(img, (x, y), 7, (60, 230, 230), -1, cv2.LINE_AA)


def build():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scenes = [
        ("sample_baseline_rally", (90, 70, 40),
         [(560, 250, 0.8, (60, 60, 60)), (700, 600, 1.2, (50, 50, 70))], (640, 360)),
        ("sample_serve", (70, 60, 35),
         [(500, 240, 0.75, (40, 45, 60)), (820, 590, 1.25, (60, 50, 50))], (520, 200)),
        ("sample_net_play", (100, 80, 45),
         [(600, 300, 0.9, (55, 55, 55)), (640, 470, 1.05, (45, 55, 70))], (660, 420)),
    ]
    written = []
    for name, bg, players, ball in scenes:
        img = _court(bg)
        for cx, cy, sc, col in players:
            _player(img, cx, cy, sc, col)
        _ball(img, *ball)
        cv2.putText(img, "PLACEHOLDER - synthetic sample (real data: Kaggle)",
                    (20, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2, cv2.LINE_AA)
        path = OUT_DIR / f"{name}.jpg"
        cv2.imwrite(str(path), img)
        written.append(path.name)
    print(f"Wrote {len(written)} sample images to {OUT_DIR}:")
    for n in written:
        print(f"  - {n}")


if __name__ == "__main__":
    build()
    sys.exit(0)
