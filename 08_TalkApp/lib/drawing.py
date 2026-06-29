"""Overlay drawing for the Lab.

Ported from the BGR/OpenCV conventions in 07_GUI/InferenceOwn.py so the live
demo looks identical to the existing Gradio app (same colors, same shapes).
We re-implement the small ``draw_*`` helpers here rather than importing
InferenceOwn, because that module imports gradio and builds a Blocks UI at
import time — too heavy/fragile for a Streamlit page. No model code is copied.

All functions take and return **BGR** numpy arrays (OpenCV's native order).
Use :func:`to_rgb` right before handing an image to Streamlit's ``st.image``.
"""

from __future__ import annotations

import cv2
import numpy as np

# Same palette as 07_GUI/InferenceOwn.py.
COLOR_PLAYER_HEX = "#2800ff"   # blue boxes
COLOR_BALL_HEX = "#ffff00"     # yellow dot
COLOR_COURT_HEX = "#34eb61"    # green keypoints


def hex_to_bgr(hex_color: str) -> tuple[int, int, int]:
    """'#RRGGBB' -> (B, G, R) for OpenCV. Matches InferenceOwn.hex_to_bgr."""
    hex_color = hex_color.lstrip("#")
    rgb = tuple(int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
    return rgb[::-1]


def ensure_bgr3(image: np.ndarray) -> np.ndarray:
    """Normalize any input (grayscale, RGBA, RGB-from-PIL) to a 3-channel BGR uint8.

    Streamlit uploads arrive as RGB(A); OpenCV reads are BGR. The Lab always
    converts uploads to BGR via :func:`pil_to_bgr` before calling this, so here
    we only defend against odd channel counts / dtypes.
    """
    img = np.asarray(image)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:  # grayscale
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 4:  # has alpha
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    if img.ndim == 3 and img.shape[2] == 3:
        return img
    raise ValueError(f"Unsupported image shape for drawing: {img.shape}")


def pil_to_bgr(pil_image) -> np.ndarray:
    """PIL.Image (any mode) -> 3-channel BGR uint8 numpy array."""
    rgb = np.array(pil_image.convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """BGR -> RGB for display in Streamlit."""
    return cv2.cvtColor(ensure_bgr3(image_bgr), cv2.COLOR_BGR2RGB)


def draw_players(frame: np.ndarray, players, color=None, show_conf: bool = True) -> np.ndarray:
    """Draw player bounding boxes (+ optional confidence label)."""
    color = color or hex_to_bgr(COLOR_PLAYER_HEX)
    out = frame.copy()
    for player in players:
        x1, y1 = int(float(player["xtl"])), int(float(player["ytl"]))
        x2, y2 = int(float(player["xbr"])), int(float(player["ybr"]))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        if show_conf and "confidence" in player:
            label = f"player {player['confidence']:.2f}"
            _label(out, label, x1, y1, color)
    return out


def draw_balls(frame: np.ndarray, balls, color=None, fill=True, outline=True) -> np.ndarray:
    """Draw ball positions as a filled dot with a dark outline (as in 07_GUI)."""
    color = color or hex_to_bgr(COLOR_BALL_HEX)
    out = frame.copy()
    for ball in balls:
        x, y = int(ball[0]), int(ball[1])
        if fill:
            cv2.circle(out, (x, y), 5, color, -1, lineType=cv2.LINE_AA)
        if outline:
            cv2.circle(out, (x, y), 8, (0, 0, 0), 1, lineType=cv2.LINE_AA)
    return out


def draw_keypoints(frame: np.ndarray, keypoints, color=None) -> np.ndarray:
    """Draw court keypoints, skipping NaN/invalid entries."""
    color = color or hex_to_bgr(COLOR_COURT_HEX)
    out = frame.copy()
    for value in keypoints:
        if value is None:
            continue
        x_raw = value[0]
        if x_raw is None or (isinstance(x_raw, float) and np.isnan(x_raw)):
            continue
        x, y = int(float(value[0])), int(float(value[1]))
        cv2.circle(out, (x, y), 4, color, -1, lineType=cv2.LINE_AA)
    return out


def _label(img: np.ndarray, text: str, x: int, y: int, color) -> None:
    """Draw a small filled label box above (x, y), clamped into frame."""
    font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
    (tw, th), base = cv2.getTextSize(text, font, scale, thick)
    y = max(y, th + base + 2)
    top_left = (x, y - th - base - 2)
    bottom_right = (x + tw + 4, y)
    cv2.rectangle(img, top_left, bottom_right, color, -1)
    cv2.putText(img, text, (x + 2, y - base), font, scale, (255, 255, 255), thick, cv2.LINE_AA)
