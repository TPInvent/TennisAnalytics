"""Kaggle GPU as an OFFLINE cache-builder — with the honest caveat.

The talk asked about "API/MCP calls to Kaggle for their GPU" as a real-time
backend. Be transparent: **Kaggle has no real-time inference endpoint.** What it
offers is:

  * **batch kernel execution** via the Kaggle API
    (`kaggle kernels push` / `kaggle kernels output`), turnaround in *minutes*; and
  * **Kaggle Models** hosting (artifact storage, not low-latency serving).

So Kaggle GPU is great for *prepping the cache before the talk* (feed it the
bundled samples, get annotated results back, drop them in assets/cache/), and
useless for live single-image latency. For anything live, use a dedicated GPU
endpoint instead — see ``remote/server.py`` and ``INFERENCE_BACKEND=remote``.

This module is a thin, dependency-light wrapper around the Kaggle CLI for that
offline batch path. It is NOT wired into the live backend on purpose.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

from . import settings

CAVEAT = (
    "Kaggle has no real-time inference endpoint. Use it to generate the cache "
    "offline (turnaround = minutes), then serve results with INFERENCE_BACKEND=cached. "
    "For live latency, use a dedicated GPU endpoint (INFERENCE_BACKEND=remote)."
)


def kaggle_cli_available() -> bool:
    return shutil.which("kaggle") is not None


def push_batch_kernel(kernel_dir: Path) -> tuple[bool, str]:
    """Push a notebook/script kernel that runs batch inference on Kaggle's GPU.

    ``kernel_dir`` must contain a ``kernel-metadata.json`` and the script that
    loads the model and processes ``assets/sample_images`` into annotated outputs.
    Returns (success, message). Never raises.
    """
    if not kaggle_cli_available():
        return False, "kaggle CLI not found. `uv pip install kaggle` and configure kaggle.json."
    try:
        out = subprocess.run(
            ["kaggle", "kernels", "push", "-p", str(kernel_dir)],
            capture_output=True, text=True, timeout=120,
        )
    except Exception as exc:  # noqa: BLE001
        return False, f"kaggle push failed: {exc}"
    ok = out.returncode == 0
    return ok, (out.stdout or out.stderr).strip()


def pull_kernel_output(kernel_ref: str, dest: Path | None = None) -> tuple[bool, str]:
    """Download the batch kernel's outputs (annotated images + JSON) into the cache."""
    dest = dest or settings.CACHE_DIR
    if not kaggle_cli_available():
        return False, "kaggle CLI not found."
    dest.mkdir(parents=True, exist_ok=True)
    try:
        out = subprocess.run(
            ["kaggle", "kernels", "output", kernel_ref, "-p", str(dest)],
            capture_output=True, text=True, timeout=300,
        )
    except Exception as exc:  # noqa: BLE001
        return False, f"kaggle output failed: {exc}"
    ok = out.returncode == 0
    return ok, (out.stdout or out.stderr).strip()


if __name__ == "__main__":
    print(CAVEAT)
    print("kaggle CLI available:", kaggle_cli_available())
