"""Pose estimation and multi-style (Right/Left-Handed, 1H Straight, 1H Hook, 2-Handed) bowling biomechanics engine."""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

# MediaPipe PoseLandmark indices
NOSE = 0
L_SHOULDER = 11
R_SHOULDER = 12
L_ELBOW = 13
R_ELBOW = 14
L_WRIST = 15
R_WRIST = 16
L_HIP = 23
R_HIP = 24
L_KNEE = 25
R_KNEE = 26
L_ANKLE = 27
R_ANKLE = 28

SKELETON_EDGES = [
    (L_SHOULDER, R_SHOULDER),
    (L_SHOULDER, L_ELBOW),
    (L_ELBOW, L_WRIST),
    (L_SHOULDER, L_HIP),
    (R_SHOULDER, R_HIP),
    (L_HIP, R_HIP),
    (L_HIP, L_KNEE),
    (L_KNEE, L_ANKLE),
    (R_HIP, R_KNEE),
    (R_KNEE, R_ANKLE),
]

BOWLING_ARM_EDGES = [
    (R_SHOULDER, R_ELBOW),
    (R_ELBOW, R_WRIST),
]


@dataclass
class FramePose:
    frame_idx: int
    timestamp_s: float
    detected: bool
    landmarks_px: dict[int, tuple[float, float, float]]  # id -> (x_px, y_px, visibility)
    shoulder_width_px: float = 0.0
    facing_away: bool = True
    # Biomechanics (throwing arm normalized to chosen handedness)
    swing_plane_dev: float = 0.0  # signed shoulder-widths; <0 behind back, >0 wide outside
    elbow_angle_deg: float = 180.0
    shoulder_tilt_deg: float = 0.0  # positive = throwing shoulder dropped lower
    wrist_rel_y: float = 0.0  # (throw_shoulder_y - throw_wrist_y) / shoulder_width (higher = more positive)
    head_y_px: float = 0.0
    hip_center_x_px: float = 0.0
    hip_center_y_px: float = 0.0
    wrist_speed_sw_s: float = 0.0  # shoulder-widths per second
    off_hand_dist_sw: float = 1.0  # distance between throwing wrist & guide wrist (for 2-handed)

    def to_summary(self) -> dict:
        return {
            "frame_idx": self.frame_idx,
            "timestamp_s": round(self.timestamp_s, 3),
            "swing_plane_dev_sw": round(self.swing_plane_dev, 3),
            "elbow_angle_deg": round(self.elbow_angle_deg, 1),
            "shoulder_tilt_deg": round(self.shoulder_tilt_deg, 1),
            "wrist_rel_y_sw": round(self.wrist_rel_y, 3),
            "wrist_speed_sw_s": round(self.wrist_speed_sw_s, 2),
        }


def _angle_deg(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    """2D Angle at vertex b formed by points a-b-c in degrees."""
    v1 = np.array([a[0] - b[0], a[1] - b[1]], dtype=np.float64)
    v2 = np.array([c[0] - b[0], c[1] - b[1]], dtype=np.float64)
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos_val = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(math.degrees(math.acos(cos_val)))


def _angle_deg_3d(a: tuple[float, float, float], b: tuple[float, float, float], c: tuple[float, float, float]) -> float:
    """True 3D angle at vertex b (eliminates behind-the-bowler perspective foreshortening!)."""
    v1 = np.array([a[0] - b[0], a[1] - b[1], a[2] - b[2]], dtype=np.float64)
    v2 = np.array([c[0] - b[0], c[1] - b[1], c[2] - b[2]], dtype=np.float64)
    n1 = np.linalg.norm(v1)
    n2 = np.linalg.norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos_val = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(math.degrees(math.acos(cos_val)))


def _select_primary_bowler(
    pose_list: list,
    width: int,
    height: int,
    prev_hip_center: Optional[tuple[float, float]],
) -> Optional[list]:
    """Pick the active bowler (closest to center/previous track & largest scale)."""
    if not pose_list:
        return None
    if len(pose_list) == 1:
        return pose_list[0]

    best_pose = None
    best_score = -1e9
    for pose in pose_list:
        lh = pose[L_HIP]
        rh = pose[R_HIP]
        ls = pose[L_SHOULDER]
        rs = pose[R_SHOULDER]
        cx = 0.5 * (lh.x + rh.x) * width
        cy = 0.5 * (lh.y + rh.y) * height
        sw = math.hypot((rs.x - ls.x) * width, (rs.y - ls.y) * height)
        scale_score = sw / max(width, 1)

        if prev_hip_center is not None:
            dist = math.hypot(cx - prev_hip_center[0], cy - prev_hip_center[1]) / max(width, 1)
            score = scale_score * 1.5 - dist * 3.0
        else:
            center_dist = abs(0.5 * (lh.x + rh.x) - 0.5)
            score = scale_score * 2.0 - center_dist * 1.5

        if score > best_score:
            best_score = score
            best_pose = pose
    return best_pose


def extract_video_poses(
    video_path: Path,
    model_path: Path,
    max_width: int = 1280,
    hand: str = "right",
) -> tuple[list[FramePose], dict]:
    """Run MediaPipe PoseLandmarker on every frame of a video."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 1.0 or fps > 240.0:
        fps = 30.0
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    scale = 1.0
    if max(orig_w, orig_h) > max_width:
        scale = max_width / max(orig_w, orig_h)
    proc_w = int(round(orig_w * scale))
    proc_h = int(round(orig_h * scale))

    # Fast MediaPipe inference size (landmarks are normalized 0..1, mapped back to proc_w x proc_h)
    inf_max = 640
    inf_scale = min(1.0, inf_max / max(orig_w, orig_h))
    inf_w = max(64, int(round(orig_w * inf_scale)))
    inf_h = max(64, int(round(orig_h * inf_scale)))

    if not Path(model_path).exists():
        from setup_models import ensure_model
        model_path = ensure_model(Path(model_path).name)
    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=3,
        min_pose_detection_confidence=0.45,
        min_pose_presence_confidence=0.45,
        min_tracking_confidence=0.45,
    )

    poses: list[FramePose] = []
    prev_hip: Optional[tuple[float, float]] = None
    prev_wrist: Optional[tuple[float, float]] = None
    prev_t: float = 0.0

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        frame_idx = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            mp_bgr = cv2.resize(frame_bgr, (inf_w, inf_h), interpolation=cv2.INTER_AREA) if inf_scale < 1.0 else frame_bgr

            ts_ms = int(round((frame_idx / fps) * 1000.0))
            ts_s = frame_idx / fps
            rgb = cv2.cvtColor(mp_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(mp_image, ts_ms)

            primary = _select_primary_bowler(result.pose_landmarks, proc_w, proc_h, prev_hip)
            if primary is None:
                poses.append(FramePose(frame_idx=frame_idx, timestamp_s=ts_s, detected=False, landmarks_px={}))
                frame_idx += 1
                continue

            # Grab matching 3D world landmarks (eliminates 2D perspective elbow foreshortening!)
            primary_w = None
            if result.pose_world_landmarks:
                try:
                    p_idx = result.pose_landmarks.index(primary)
                    if p_idx < len(result.pose_world_landmarks):
                        primary_w = result.pose_world_landmarks[p_idx]
                except Exception:
                    primary_w = result.pose_world_landmarks[0]

            lm_px: dict[int, tuple[float, float, float]] = {}
            for idx in (
                NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW,
                L_WRIST, R_WRIST, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE
            ):
                p = primary[idx]
                lm_px[idx] = (p.x * proc_w, p.y * proc_h, float(getattr(p, "visibility", 1.0)))

            ls = lm_px[L_SHOULDER]
            rs = lm_px[R_SHOULDER]
            lh = lm_px[L_HIP]
            rh = lm_px[R_HIP]
            nose = lm_px[NOSE]

            is_left = str(hand).lower() == "left"
            t_sh_id = L_SHOULDER if is_left else R_SHOULDER
            t_el_id = L_ELBOW if is_left else R_ELBOW
            t_wr_id = L_WRIST if is_left else R_WRIST
            o_wr_id = R_WRIST if is_left else L_WRIST
            t_sh = ls if is_left else rs
            o_sh = rs if is_left else ls
            t_el = lm_px[t_el_id]
            t_wr = lm_px[t_wr_id]
            o_wr = lm_px[o_wr_id]

            sw = max(math.hypot(rs[0] - ls[0], rs[1] - ls[1]), 15.0)
            facing_away = rs[0] >= ls[0]
            facing_sign = 1.0 if facing_away else -1.0
            hand_sign = -1.0 if is_left else 1.0

            swing_dev = ((t_wr[0] - t_sh[0]) / sw) * facing_sign * hand_sign
            if primary_w is not None:
                ws, we, ww = primary_w[t_sh_id], primary_w[t_el_id], primary_w[t_wr_id]
                elbow_deg = _angle_deg_3d((ws.x, ws.y, ws.z), (we.x, we.y, we.z), (ww.x, ww.y, ww.z))
            else:
                elbow_deg = _angle_deg((t_sh[0], t_sh[1]), (t_el[0], t_el[1]), (t_wr[0], t_wr[1]))

            # Shoulder tilt: positive when throwing shoulder is lower (larger y) than off shoulder
            dx_sh = abs(rs[0] - ls[0]) + 1e-6
            dy_sh = t_sh[1] - o_sh[1]
            shoulder_tilt = math.degrees(math.atan2(dy_sh, dx_sh))

            wrist_rel_y = (t_sh[1] - t_wr[1]) / sw
            off_hand_dist = math.hypot(t_wr[0] - o_wr[0], t_wr[1] - o_wr[1]) / sw
            hip_cx = 0.5 * (lh[0] + rh[0])
            hip_cy = 0.5 * (lh[1] + rh[1])

            wrist_speed = 0.0
            if prev_wrist is not None and (ts_s - prev_t) > 1e-4:
                dist_px = math.hypot(t_wr[0] - prev_wrist[0], t_wr[1] - prev_wrist[1])
                wrist_speed = (dist_px / sw) / (ts_s - prev_t)

            prev_hip = (hip_cx, hip_cy)
            prev_wrist = (t_wr[0], t_wr[1])
            prev_t = ts_s

            poses.append(
                FramePose(
                    frame_idx=frame_idx,
                    timestamp_s=ts_s,
                    detected=True,
                    landmarks_px=lm_px,
                    shoulder_width_px=sw,
                    facing_away=facing_away,
                    swing_plane_dev=swing_dev,
                    elbow_angle_deg=elbow_deg,
                    shoulder_tilt_deg=shoulder_tilt,
                    wrist_rel_y=wrist_rel_y,
                    head_y_px=nose[1],
                    hip_center_x_px=hip_cx,
                    hip_center_y_px=hip_cy,
                    wrist_speed_sw_s=wrist_speed,
                    off_hand_dist_sw=off_hand_dist,
                )
            )
            frame_idx += 1

    cap.release()
    meta = {
        "video_path": str(video_path),
        "fps": fps,
        "width": proc_w,
        "height": proc_h,
        "orig_width": orig_w,
        "orig_height": orig_h,
        "scale": scale,
        "total_frames": len(poses),
        "duration_s": round(len(poses) / fps, 2),
    }
    return poses, meta
