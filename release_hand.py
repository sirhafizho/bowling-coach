"""Sprint 2: Wrist-Cropped MediaPipe Hand Landmarker at ±100ms Release (Cup Angle, Behind-vs-Top & Axis Rotation)."""

from __future__ import annotations

import math
from typing import Any, Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from pose_engine import FramePose, L_ELBOW, L_WRIST, R_ELBOW, R_WRIST
from setup_models import ensure_model
from styles import normalize_hand


def analyze_release_hand_cup(
    frames: list[np.ndarray],
    poses: list[FramePose],
    release_idx: int,
    fps: float,
    hand: str = "right",
) -> dict[str, Any]:
    """
    Crop a tight 256x256 ROI around the throwing wrist at release ±100ms (~3-5 frames, <40ms total!),
    run MediaPipe Hand Landmarker, and compute:
      - Hand position: BEHIND/UNDER ball vs. ON-TOP ("Suitcasing / Topping")
      - Wrist cup angle (degrees)
      - Estimated Axis Rotation proxy (degrees: 0° = end-over-end, 45° = classic hook, 75°+ = spinner)
    Gracefully returns {available: False} if hand model is unavailable or hand is occluded.
    """
    model_path = ensure_model("hand_landmarker.task", optional=True)
    if model_path is None or not frames or release_idx >= len(frames):
        return {"available": False}

    is_left = normalize_hand(hand) == "left"
    w_id = L_WRIST if is_left else R_WRIST
    e_id = L_ELBOW if is_left else R_ELBOW

    h, w = frames[0].shape[:2]
    step = max(1, int(round(fps * 0.05)))
    sample_idxs = sorted({
        int(np.clip(release_idx + d, 0, len(frames) - 1))
        for d in (-step * 2, -step, 0, step)
    })

    try:
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=1,
            min_hand_detection_confidence=0.35,
        )
    except Exception:
        return {"available": False}

    cup_angles: list[float] = []
    palm_yaws: list[float] = []
    finger_below_wrist: list[float] = []

    with vision.HandLandmarker.create_from_options(opts) as detector:
        for fi in sample_idxs:
            p = poses[fi]
            if not p.detected or w_id not in p.landmarks_px:
                continue
            wx, wy, vis = p.landmarks_px[w_id]
            if vis < 0.25:
                continue
            crop_r = int(np.clip(p.shoulder_width_px * 0.95, 72, 180))
            x0, x1 = max(0, int(wx - crop_r)), min(w, int(wx + crop_r))
            y0, y1 = max(0, int(wy - crop_r)), min(h, int(wy + crop_r))
            if (x1 - x0) < 40 or (y1 - y0) < 40:
                continue
            roi = cv2.resize(frames[fi][y0:y1, x0:x1], (256, 256), interpolation=cv2.INTER_CUBIC)
            rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not res.hand_world_landmarks:
                continue
            hw = res.hand_world_landmarks[0]
            # Key hand landmarks: 0=WRIST, 5=INDEX_MCP, 9=MIDDLE_MCP, 12=MIDDLE_TIP, 17=PINKY_MCP
            p0 = np.array([hw[0].x, hw[0].y, hw[0].z])
            p5 = np.array([hw[5].x, hw[5].y, hw[5].z])
            p9 = np.array([hw[9].x, hw[9].y, hw[9].z])
            p12 = np.array([hw[12].x, hw[12].y, hw[12].z])
            p17 = np.array([hw[17].x, hw[17].y, hw[17].z])

            # Palm normal vector (index_mcp - wrist) x (pinky_mcp - wrist)
            n_palm = np.cross(p5 - p0, p17 - p0)
            norm = float(np.linalg.norm(n_palm)) + 1e-6
            n_palm = n_palm / norm
            if is_left:
                n_palm = -n_palm

            # Finger-tip curl / cup angle between palm vector (0->9) and finger vector (9->12)
            v_palm = p9 - p0
            v_fing = p12 - p9
            cos_c = float(np.clip(np.dot(v_palm, v_fing) / (np.linalg.norm(v_palm) * np.linalg.norm(v_fing) + 1e-6), -1.0, 1.0))
            cup_deg = math.degrees(math.acos(cos_c))
            cup_angles.append(cup_deg)

            # Axis rotation proxy: horizontal yaw of palm normal (0° = straight behind, 45° = hook, 80° = suitcase/spin)
            yaw_deg = abs(math.degrees(math.atan2(float(n_palm[0]), abs(float(n_palm[2])) + 1e-4)))
            palm_yaws.append(min(90.0, yaw_deg))

            # Vertical relation of middle fingertip vs wrist (in MediaPipe Y+ is down -> fingertip_y > wrist_y = staying UNDER!)
            hl2 = res.hand_landmarks[0]
            finger_below_wrist.append(float(hl2[12].y - hl2[0].y))

    if not cup_angles:
        return {"available": False}

    cup_med = float(np.median(cup_angles))
    yaw_med = float(np.median(palm_yaws))
    under_med = float(np.median(finger_below_wrist))

    # Classify release hand position
    if under_med >= 0.04 and yaw_med <= 58.0:
        pos_label = "BEHIND / UNDER BALL ✓"
        pos_grade = "GREEN"
        note = f"Fingers stayed under the equator (cup {cup_med:.0f}°, axis ~{yaw_med:.0f}°) — clean roll!"
    elif yaw_med > 65.0:
        pos_label = "SUITCASING / SIDE-TOP"
        pos_grade = "YELLOW"
        note = f"Hand turned around the side/top early (axis ~{yaw_med:.0f}°) — stay behind the ball longer."
    else:
        pos_label = "SLIGHTLY ON TOP"
        pos_grade = "YELLOW"
        note = f"Wrist uncupped slightly early (cup {cup_med:.0f}°) — keep palm underneath through release."

    return {
        "available": True,
        "hand_position": pos_label,
        "grade": pos_grade,
        "wrist_cup_deg": round(cup_med, 1),
        "axis_rotation_deg": round(yaw_med, 1),
        "note": note,
    }
