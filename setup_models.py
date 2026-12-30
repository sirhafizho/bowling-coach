"""Download MediaPipe Pose & Hand Landmarker models on demand (keeps git repo lightweight)."""

from __future__ import annotations

import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"

MODEL_URLS = {
    "pose_landmarker_lite.task": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
    ),
    "pose_landmarker_full.task": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_full/float16/latest/pose_landmarker_full.task"
    ),
    "pose_landmarker_heavy.task": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
    ),
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/latest/hand_landmarker.task"
    ),
}


def ensure_model(filename: str = "pose_landmarker_lite.task", optional: bool = False) -> Path | None:
    """Return path to requested MediaPipe .task file, downloading automatically if missing."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dest = MODELS_DIR / filename
    if dest.exists() and dest.stat().st_size > 100_000:
        return dest
    url = MODEL_URLS.get(filename)
    if not url:
        raise ValueError(f"Unknown model: {filename}")
    try:
        print(f"[setup_models] Downloading {filename} from Google MediaPipe...")
        urllib.request.urlretrieve(url, dest)
        print(f"[setup_models] Saved {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
        return dest
    except Exception as exc:
        if optional:
            return None
        raise RuntimeError(f"Failed to download {filename}: {exc}") from exc


if __name__ == "__main__":
    ensure_model("pose_landmarker_lite.task")
    ensure_model("hand_landmarker.task", optional=True)
    print("Models ready! (pose_landmarker_full.task downloads automatically on CLI use.)")
