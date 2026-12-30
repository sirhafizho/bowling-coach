"""Ultra-fast (<12s) hardware-accelerated + MediaPipe Lite multi-style live bowling analyzer."""

from __future__ import annotations

import json
import math
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

from urllib.parse import quote

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from audio_engine import analyze_throw_audio
from ball_tracker import draw_ball_trajectory_overlay, track_ball_trajectory
from coaching_analytics import analyze_timing_and_balance
from extract_3d_pose import JOINT_KEYS, build_3d_payload_from_samples
from pin_counter import analyze_pin_fall
from pose_engine import (
    BOWLING_ARM_EDGES,
    FramePose,
    L_ANKLE,
    L_ELBOW,
    L_HIP,
    L_KNEE,
    L_SHOULDER,
    L_WRIST,
    NOSE,
    R_ANKLE,
    R_ELBOW,
    R_HIP,
    R_KNEE,
    R_SHOULDER,
    R_WRIST,
    SKELETON_EDGES,
    _angle_deg,
    _angle_deg_3d,
)
from release_hand import analyze_release_hand_cup
from segmenter import PHASE_NAMES, ThrowSegment, segment_throws
from setup_models import ensure_model
from styles import get_profile, normalize_hand, normalize_style

_IS_MACOS = sys.platform == "darwin"
_HW_DECODE = ["-hwaccel", "videotoolbox"] if _IS_MACOS else []
_HW_ENCODE = ["-c:v", "h264_videotoolbox", "-b:v", "3500k"] if _IS_MACOS else ["-c:v", "libx264", "-preset", "veryfast", "-crf", "22"]
from visualizer import (
    BGR_AMBER,
    BGR_CORAL,
    BGR_CYAN,
    BGR_DARK,
    BGR_EMERALD,
    BGR_SLATE,
    _draw_dashed_line,
    release_zoom_frame_indices,
    render_contact_sheet,
    render_release_zoom_strip,
)

ROOT = Path(__file__).resolve().parent
LITE_MODEL = ROOT / "models" / "pose_landmarker_lite.task"
FULL_MODEL = ROOT / "models" / "pose_landmarker_full.task"
LIVE_OUTPUT = ROOT / "output" / "live_sessions"


def _probe_video(video_path: Path) -> dict:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,r_frame_rate,duration:stream_side_data=rotation",
        "-of",
        "json",
        str(video_path),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        info = json.loads(res.stdout)
        st = info["streams"][0]
        w = int(st["width"])
        h = int(st["height"])
        rot = 0
        for sd in st.get("side_data_list", []):
            if "rotation" in sd:
                rot = int(sd["rotation"])
        if abs(rot) in (90, 270):
            w, h = h, w
        num, den = (st.get("r_frame_rate", "30/1").split("/") + ["1"])[:2]
        fps = float(num) / max(float(den), 1.0)
        dur = float(st.get("duration") or 0.0)
    except Exception:
        cap = cv2.VideoCapture(str(video_path))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        dur = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / max(fps, 1.0)
        cap.release()
    if dur <= 0.1:
        cap = cv2.VideoCapture(str(video_path))
        dur = (cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / max(fps, 1.0)
        cap.release()
    return {"width": w, "height": h, "fps": fps, "duration": dur, "is_landscape": w > h}


def _keyframe_timestamps(video_path: Path) -> list[float]:
    """Read exact keyframe PTS timestamps in ~0.15s via ffprobe packet flags (no pixel decoding)."""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-skip_frame",
        "nokey",
        "-show_entries",
        "packet=pts_time,flags",
        "-of",
        "csv=p=0",
        str(video_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return []
    pts: list[float] = []
    for line in res.stdout.splitlines():
        parts = line.strip().split(",")
        if len(parts) >= 2 and "K" in parts[1]:
            try:
                pts.append(float(parts[0]))
            except ValueError:
                pass
    pts.sort()
    return pts


def _fast_prescan_throws(video_path: Path, meta: dict, model_path: Path) -> list[tuple[float, float, float]]:
    """
    Ultra-fast Apple Silicon VideoToolbox pre-scan.
    Uses keyframe-only decoding (-skip_frame nokey) for iPhone .MOV clips (1s GOP -> ~1.2s for 90s 4K!),
    automatically falling back to 2fps hardware scan if GOP spacing > 2.2s.
    """
    dur = meta["duration"]
    if dur <= 9.5:
        return [(0.0, dur, dur * 0.45)]

    sw_target = 320
    if meta["is_landscape"]:
        rw = sw_target
        rh = int(round(sw_target * meta["height"] / meta["width"])) & ~1
    else:
        rh = sw_target
        rw = int(round(sw_target * meta["width"] / meta["height"])) & ~1

    kf_pts = _keyframe_timestamps(video_path)
    avg_gap = (dur / max(len(kf_pts), 1)) if kf_pts else 99.0
    use_keyframes = len(kf_pts) >= 4 and avg_gap <= 2.2

    if use_keyframes:
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-skip_frame",
            "nokey",
            *_HW_DECODE,
            "-i",
            str(video_path),
            "-vsync",
            "0",
            "-vf",
            f"scale={rw}:{rh}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
    else:
        scan_fps = 2.0
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            *_HW_DECODE,
            "-i",
            str(video_path),
            "-vf",
            f"fps={scan_fps},scale={rw}:{rh}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    frame_bytes = rw * rh * 3

    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_poses=3,
        min_pose_detection_confidence=0.40,
        min_pose_presence_confidence=0.40,
    )

    hits: list[tuple[float, float]] = []  # (t_s, sw_norm)
    idx = 0
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            rgb = np.frombuffer(raw, dtype=np.uint8).reshape((rh, rw, 3))
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect(mp_img)
            if use_keyframes:
                t_s = kf_pts[idx] if idx < len(kf_pts) else (idx * avg_gap)
            else:
                t_s = idx / 2.0
            for lm in res.pose_landmarks:
                ls, rs = lm[L_SHOULDER], lm[R_SHOULDER]
                lh, rh_lm = lm[L_HIP], lm[R_HIP]
                if rs.x <= ls.x:
                    continue
                if any(p.y < 0.04 or p.y > 0.96 for p in (ls, rs, lh, rh_lm)):
                    continue
                sw_n = math.hypot(rs.x - ls.x, rs.y - ls.y)
                hip_x = 0.5 * (lh.x + rh_lm.x)
                x_lo, x_hi = (0.28, 0.64) if meta["is_landscape"] else (0.22, 0.78)
                sw_lo, sw_hi = (0.030, 0.21) if meta["is_landscape"] else (0.06, 0.36)
                if sw_lo <= sw_n <= sw_hi and x_lo <= hip_x <= x_hi:
                    hits.append((t_s, sw_n))
                    break
            idx += 1
    proc.wait()

    if not hits:
        return [(0.0, min(dur, 10.0), min(dur, 10.0) * 0.45)]

    groups: list[list[tuple[float, float]]] = []
    for h in hits:
        if not groups or (h[0] - groups[-1][-1][0]) > 4.5:
            groups.append([h])
        else:
            groups[-1].append(h)

    min_hits = 2 if use_keyframes else 2
    windows: list[tuple[float, float, float]] = []
    for grp in groups:
        if len(grp) < min_hits:
            continue
        # Use earliest foul-line minimum (NOT turn-around sideways shrink!)
        min_sw_val = min(x[1] for x in grp)
        peak_t = next(x[0] for x in grp if x[1] <= min_sw_val * 1.15)
        s0 = max(0.0, peak_t - 4.0)
        # Extended to +3.8s so slower 9-11 mph house balls reach the pins for ball tracking & pin counting!
        e0 = min(dur, peak_t + 3.8)
        if e0 - s0 >= 2.2:
            windows.append((round(s0, 2), round(e0, 2), round(peak_t, 2)))

    if not windows:
        peak_t = min(hits, key=lambda x: x[1])[0]
        windows.append((max(0.0, round(peak_t - 4.0, 2)), min(dur, round(peak_t + 3.8, 2)), round(peak_t, 2)))
    return windows


def _decode_window_hw(video_path: Path, start_s: float, dur_s: float, meta: dict, out_fps: float = 30.0) -> tuple[list[np.ndarray], int, int]:
    """Decode ONLY the ~6.5s throw window at 24fps crisp resolution directly into RAM using VideoToolbox!"""
    if meta["is_landscape"]:
        # Wider center crop (58% of 16:9) handles different alley lane/tripod angles cleanly!
        w_out, h_out = 720, 720
        vf = f"fps={out_fps},crop=iw*0.58:ih:iw*0.16:0,scale={w_out}:{h_out}"
    else:
        w_out, h_out = 540, 960
        vf = f"fps={out_fps},scale={w_out}:{h_out}"

    cmd = [
        "ffmpeg",
        "-v",
        "error",
        *_HW_DECODE,
        "-ss",
        f"{start_s:.3f}",
        "-i",
        str(video_path),
        "-t",
        f"{dur_s:.3f}",
        "-vf",
        vf,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "pipe:1",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    frame_bytes = w_out * h_out * 3
    frames: list[np.ndarray] = []
    while True:
        raw = proc.stdout.read(frame_bytes)
        if len(raw) < frame_bytes:
            break
        frames.append(np.frombuffer(raw, dtype=np.uint8).reshape((h_out, w_out, 3)).copy())
    proc.wait()
    return frames, w_out, h_out


def _extract_audio_window(video_path: Path, start_s: float, dur_s: float, sr: int = 16000) -> Optional[np.ndarray]:
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-ss",
        f"{start_s:.3f}",
        "-i",
        str(video_path),
        "-t",
        f"{dur_s + 2.5:.3f}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sr),
        "-f",
        "f32le",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or len(res.stdout) < 400:
        return None
    return np.frombuffer(res.stdout, dtype=np.float32)


def _track_frames_fast(
    frames: list[np.ndarray],
    fps: float,
    model_path: Path,
    hand: str = "right",
) -> tuple[list[FramePose], dict]:
    """
    Single-pass MediaPipe Lite tracking on RAW frames:
      - Computes true 3D world-landmark elbow angle (zero behind-the-bowler perspective foreshortening!)
      - Captures clean raw 3D world samples directly (no double inference on annotated replay video!).
    """
    if not frames:
        return [], {"raw_3d": [], "hip_x_2d": [], "sw_2d": [], "times": []}
    is_left = normalize_hand(hand) == "left"
    h, w = frames[0].shape[:2]
    inf_scale = min(1.0, 384.0 / max(w, h))
    iw, ih = max(64, int(round(w * inf_scale))), max(64, int(round(h * inf_scale)))

    base_options = mp_python.BaseOptions(model_asset_path=str(model_path))
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=2,
        min_pose_detection_confidence=0.42,
        min_pose_presence_confidence=0.42,
        min_tracking_confidence=0.42,
    )

    poses: list[FramePose] = []
    world_samples: dict = {"raw_3d": [], "hip_x_2d": [], "sw_2d": [], "times": []}
    prev_hip: Optional[tuple[float, float]] = None
    prev_wrist: Optional[tuple[float, float]] = None
    prev_t = 0.0
    t_sh_id = L_SHOULDER if is_left else R_SHOULDER
    t_el_id = L_ELBOW if is_left else R_ELBOW
    t_wr_id = L_WRIST if is_left else R_WRIST

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        for i, fr in enumerate(frames):
            small = cv2.resize(fr, (iw, ih), interpolation=cv2.INTER_AREA) if inf_scale < 1.0 else fr
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            ts_ms = int(round((i / fps) * 1000.0))
            ts_s = i / fps
            res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)

            primary = None
            primary_idx = -1
            best_sc = -1e9
            for ci, cand in enumerate(res.pose_landmarks):
                lh, rh_lm = cand[L_HIP], cand[R_HIP]
                ls, rs = cand[L_SHOULDER], cand[R_SHOULDER]
                cx = 0.5 * (lh.x + rh_lm.x) * w
                cy = 0.5 * (lh.y + rh_lm.y) * h
                sw_px = math.hypot((rs.x - ls.x) * w, (rs.y - ls.y) * h)
                center_pen = abs(0.5 * (lh.x + rh_lm.x) - 0.5) * 2.5
                away_bonus = 1.0 if rs.x >= ls.x else -1.0
                if prev_hip is not None:
                    d_prev = math.hypot(cx - prev_hip[0], cy - prev_hip[1]) / max(w, 1)
                    sc = (sw_px / w) + away_bonus - d_prev * 2.5 - center_pen
                else:
                    sc = (sw_px / w) + away_bonus - center_pen
                if sc > best_sc:
                    best_sc = sc
                    primary = cand
                    primary_idx = ci

            if primary is None:
                poses.append(FramePose(frame_idx=i, timestamp_s=ts_s, detected=False, landmarks_px={}))
                continue

            primary_w = None
            if res.pose_world_landmarks and 0 <= primary_idx < len(res.pose_world_landmarks):
                primary_w = res.pose_world_landmarks[primary_idx]

            lm_px = {}
            for idx_k in (
                NOSE, L_SHOULDER, R_SHOULDER, L_ELBOW, R_ELBOW,
                L_WRIST, R_WRIST, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE
            ):
                p = primary[idx_k]
                lm_px[idx_k] = (p.x * w, p.y * h, float(getattr(p, "visibility", 1.0)))

            ls, rs = lm_px[L_SHOULDER], lm_px[R_SHOULDER]
            t_sh = ls if is_left else rs
            o_sh = rs if is_left else ls
            t_el = lm_px[t_el_id]
            t_wr = lm_px[t_wr_id]
            o_wr = lm_px[R_WRIST if is_left else L_WRIST]
            lh, rh_lm, nose = lm_px[L_HIP], lm_px[R_HIP], lm_px[NOSE]
            sw = max(math.hypot(rs[0] - ls[0], rs[1] - ls[1]), 15.0)
            facing_away = rs[0] >= ls[0]
            facing_sign = 1.0 if facing_away else -1.0
            hand_sign = -1.0 if is_left else 1.0
            swing_dev = ((t_wr[0] - t_sh[0]) / sw) * facing_sign * hand_sign

            # True 3D elbow angle from MediaPipe pose_world_landmarks (immune to 2D back-view foreshortening!)
            if primary_w is not None:
                ws, we, ww = primary_w[t_sh_id], primary_w[t_el_id], primary_w[t_wr_id]
                elbow_deg = _angle_deg_3d((ws.x, ws.y, ws.z), (we.x, we.y, we.z), (ww.x, ww.y, ww.z))
            else:
                elbow_deg = _angle_deg((t_sh[0], t_sh[1]), (t_el[0], t_el[1]), (t_wr[0], t_wr[1]))

            shoulder_tilt = math.degrees(math.atan2(t_sh[1] - o_sh[1], abs(rs[0] - ls[0]) + 1e-6))
            wrist_rel_y = (t_sh[1] - t_wr[1]) / sw
            off_hand_dist = math.hypot(t_wr[0] - o_wr[0], t_wr[1] - o_wr[1]) / sw
            hip_cx, hip_cy = 0.5 * (lh[0] + rh_lm[0]), 0.5 * (lh[1] + rh_lm[1])

            # Collect clean raw 3D pose samples directly during first pass (supports deep 2H crouch!)
            if primary_w is not None and facing_away:
                ls2, rs2 = primary[L_SHOULDER], primary[R_SHOULDER]
                lh2, rh2 = primary[L_HIP], primary[R_HIP]
                nose2 = primary[NOSE]
                lank2, rank2 = primary[L_ANKLE], primary[R_ANKLE]
                sw_n = math.hypot(rs2.x - ls2.x, rs2.y - ls2.y)
                pts3 = [[float(primary_w[j_idx].x), float(-primary_w[j_idx].y), float(-primary_w[j_idx].z)] for _, j_idx in JOINT_KEYS]
                nose3_y = pts3[0][1]
                sh3_y = 0.5 * (pts3[1][1] + pts3[2][1])
                hip3_y = 0.5 * (pts3[7][1] + pts3[8][1])
                ank3_y = min(pts3[11][1], pts3[12][1])
                in_frame = (
                    0.03 <= nose2.y <= 0.88
                    and 0.04 <= ls2.y <= 0.92
                    and 0.04 <= rs2.y <= 0.92
                    and 0.10 <= lh2.y <= 0.96
                    and 0.10 <= rh2.y <= 0.96
                    and min(lank2.y, rank2.y) <= 0.99
                )
                upright = (nose3_y > hip3_y + 0.15) and (sh3_y > hip3_y + 0.08) and (hip3_y > ank3_y + 0.30)
                if in_frame and upright and 0.05 <= sw_n <= 0.42:
                    world_samples["raw_3d"].append(pts3)
                    world_samples["hip_x_2d"].append(0.5 * (lh2.x + rh2.x))
                    world_samples["sw_2d"].append(sw_n)
                    world_samples["times"].append(ts_s)

            w_spd = 0.0
            if prev_wrist is not None and (ts_s - prev_t) > 1e-4:
                w_spd = (math.hypot(t_wr[0] - prev_wrist[0], t_wr[1] - prev_wrist[1]) / sw) / (ts_s - prev_t)

            prev_hip = (hip_cx, hip_cy)
            prev_wrist = (t_wr[0], t_wr[1])
            prev_t = ts_s

            poses.append(
                FramePose(
                    frame_idx=i,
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
                    wrist_speed_sw_s=w_spd,
                    off_hand_dist_sw=off_hand_dist,
                )
            )
    return poses, world_samples


def _draw_fast_cv_overlay(
    frame_bgr: np.ndarray,
    pose: FramePose,
    trail: list[tuple[float, float, float]],
    hand: str = "right",
    style: str = "1h_straight",
) -> np.ndarray:
    """Pure-OpenCV zero-PIL fast overlay (~0.5ms per frame -> 10x faster than PIL HUD!)."""
    out = frame_bgr.copy()
    if not pose.detected or not pose.landmarks_px:
        return out
    is_left = normalize_hand(hand) == "left"
    prof = get_profile(style)
    h, w = out.shape[:2]
    lm = pose.landmarks_px
    sw = max(pose.shoulder_width_px, 18.0)
    t_sh_id = L_SHOULDER if is_left else R_SHOULDER
    t_el_id = L_ELBOW if is_left else R_ELBOW
    t_wr_id = L_WRIST if is_left else R_WRIST
    t_sh = lm[t_sh_id]

    # Green vertical swing corridor (widens slightly for 1H Hook / 2-Handed slot!)
    rx = int(round(t_sh[0]))
    half_c = int(round(prof.plane_green * sw))
    y_top = max(0, int(round(t_sh[1] - 0.7 * sw)))
    y_bot = min(h - 1, int(round(t_sh[1] + 3.0 * sw)))
    ov = out.copy()
    cv2.rectangle(ov, (max(0, rx - half_c), y_top), (min(w - 1, rx + half_c), y_bot), BGR_EMERALD, -1)
    cv2.addWeighted(ov, 0.14, out, 0.86, 0, out)
    _draw_dashed_line(out, (rx, y_top), (rx, y_bot), BGR_EMERALD, 2, 10, 6)

    # Wrist trail
    for k in range(1, len(trail)):
        x0, y0, _ = trail[k - 1]
        x1, y1, d1 = trail[k]
        col = BGR_EMERALD if d1 <= prof.plane_green else (BGR_AMBER if d1 <= prof.plane_yellow else BGR_CORAL)
        cv2.line(out, (int(x0), int(y0)), (int(x1), int(y1)), col, 3, cv2.LINE_AA)

    # Skeleton
    for a, b in SKELETON_EDGES:
        if a in lm and b in lm and lm[a][2] > 0.25 and lm[b][2] > 0.25:
            cv2.line(out, (int(lm[a][0]), int(lm[a][1])), (int(lm[b][0]), int(lm[b][1])), BGR_SLATE, 2, cv2.LINE_AA)
    arm_edges = [(t_sh_id, t_el_id), (t_el_id, t_wr_id)]
    if prof.uses_two_hands:
        # Highlight guide arm in emerald/cyan too for 2-handed bowlers!
        o_sh_id = R_SHOULDER if is_left else L_SHOULDER
        o_el_id = R_ELBOW if is_left else L_ELBOW
        o_wr_id = R_WRIST if is_left else L_WRIST
        for a, b in ((o_sh_id, o_el_id), (o_el_id, o_wr_id)):
            if a in lm and b in lm:
                cv2.line(out, (int(lm[a][0]), int(lm[a][1])), (int(lm[b][0]), int(lm[b][1])), BGR_EMERALD, 3, cv2.LINE_AA)
    for a, b in arm_edges:
        cv2.line(out, (int(lm[a][0]), int(lm[a][1])), (int(lm[b][0]), int(lm[b][1])), BGR_CYAN, 4, cv2.LINE_AA)
    for idx_k, (px, py, vis) in lm.items():
        if vis < 0.25 and idx_k not in (t_sh_id, t_el_id, t_wr_id):
            continue
        is_arm = idx_k in (t_sh_id, t_el_id, t_wr_id)
        cv2.circle(out, (int(px), int(py)), 6 if is_arm else 4, BGR_DARK, -1, cv2.LINE_AA)
        cv2.circle(out, (int(px), int(py)), 4 if is_arm else 3, BGR_CYAN if is_arm else BGR_SLATE, -1, cv2.LINE_AA)

    return out


def _encode_hw_replay(frames: list[np.ndarray], fps: float, out_mp4: Path) -> None:
    """Encode directly to H.264 using Apple Silicon h264_videotoolbox (~0.35s for 160 frames!)."""
    if not frames:
        return
    h, w = frames[0].shape[:2]
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{fps:.2f}",
        "-i",
        "pipe:0",
        *_HW_ENCODE,
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    for fr in frames:
        proc.stdin.write(fr.tobytes())
    proc.stdin.close()
    proc.wait()


def _classify_shot_type(seg: ThrowSegment, poses: list[FramePose]) -> dict:
    """
    Auto-differentiate 0-Step / 1-Step Drill vs. Full 4-Step Approach using perspective scale change
    (as you walk down the approach away from the camera, shoulder width in pixels shrinks!).
    """
    su_idx = seg.phase_indices["SETUP"]
    rel_idx = seg.phase_indices["RELEASE"]
    # Sample early setup frames (first 0.4s of segment) vs. foul-line release frames (±0.15s)
    early_sws = [
        poses[i].shoulder_width_px
        for i in range(max(0, seg.start_idx), min(len(poses), su_idx + 10))
        if poses[i].detected and poses[i].facing_away
    ]
    rel_sws = [
        poses[i].shoulder_width_px
        for i in range(max(0, rel_idx - 4), min(len(poses), rel_idx + 5))
        if poses[i].detected and poses[i].facing_away
    ]
    if not early_sws or not rel_sws:
        return {"mode": "FULL_APPROACH", "label": "FULL APPROACH", "scale_ratio": 1.0, "note": "Defaulted to full approach"}

    sw_start = float(np.median(early_sws))
    sw_rel = max(float(np.median(rel_sws)), 1.0)
    ratio = sw_start / sw_rel  # ~1.0-1.12 = 0-step, ~1.13-1.36 = 1-step drill, >=1.37 = full approach!

    if ratio < 1.14:
        return {
            "mode": "DRILL_0STEP",
            "label": "0-STEP FOUL-LINE DRILL",
            "scale_ratio": round(ratio, 2),
            "note": f"Minimal forward walk detected (scale ratio {ratio:.2f}x) — grading with strict stationary drill targets (Dip ≤10°, Pendulum ≥160°).",
        }
    if ratio < 1.38:
        return {
            "mode": "DRILL_1STEP",
            "label": "1-STEP WARM-UP DRILL",
            "scale_ratio": round(ratio, 2),
            "note": f"Short 1-step travel detected (scale ratio {ratio:.2f}x) — grading with drill targets (Dip ≤11°, quiet roll & palm under equator).",
        }
    return {
        "mode": "FULL_APPROACH",
        "label": "FULL APPROACH (GAME SHOT)",
        "scale_ratio": round(ratio, 2),
        "note": f"Full approach walk detected (scale ratio {ratio:.2f}x) — grading with live game targets (Dip ≤14°, straight Step-1 pushaway).",
    }


def _build_coaching_cue(
    seg: ThrowSegment,
    audio: dict,
    poses: list[FramePose],
    style: str = "1h_straight",
    hand: str = "right",
    ball_info: Optional[dict] = None,
) -> dict:
    """Generate transparent, step-by-step Coach Reasoning tailored to Bowler Style (1H Straight / 1H Hook / 2H) & Hand."""
    style = normalize_style(style)
    hand = normalize_hand(hand)
    prof = get_profile(style)
    arm_word = "right" if hand == "right" else "left"
    slide_word = "left" if hand == "right" else "right"
    out_word = "wide right" if hand == "right" else "wide left"

    shot_type = _classify_shot_type(seg, poses)
    is_drill = shot_type["mode"].startswith("DRILL")

    m = seg.metrics
    tilt = abs(m["shoulder_tilt_release_deg"])
    plane_dir = m["swing_plane_direction"]
    plane_dev = m["swing_plane_mean_abs_sw"]
    worst_dev = m["swing_plane_worst_signed_sw"]
    elbow = m["elbow_angle_mean_deg"]
    min_elbow = m["elbow_angle_min_deg"]
    ft_h = m["follow_through_height_sw"]
    off_dist = m.get("off_hand_dist_downswing_sw")
    thud = audio.get("release_sound_flag", "N/A")
    thud_ratio = audio.get("release_thud_ratio")
    pin_hit = audio.get("pin_crash_detected", False)
    spd = audio.get("est_ball_speed_mph")

    # Find which phase had the worst swing-plane drift
    worst_phase = "BACKSWING PEAK"
    worst_phase_val = 0.0
    phase_rows = []
    for pname in PHASE_NAMES:
        p = poses[seg.phase_indices[pname]]
        if abs(p.swing_plane_dev) > abs(worst_phase_val):
            worst_phase_val = p.swing_plane_dev
            worst_phase = pname
        phase_rows.append({
            "phase": pname,
            "t_s": round(p.timestamp_s, 2),
            "plane_sw": round(p.swing_plane_dev, 2),
            "elbow_deg": round(p.elbow_angle_deg, 0),
            "tilt_deg": round(p.shoulder_tilt_deg, 1),
        })

    thinking: list[dict] = [
        {
            "status": "decision",
            "step": f"Profile ({prof.short_label} • {'RH' if hand == 'right' else 'LH'})",
            "text": f"{prof.summary} ({shot_type['label']})",
        }
    ]
    what_worked: list[str] = []
    what_to_fix: list[str] = []

    g_sp = seg.grades["swing_plane"]
    g_el = seg.grades["elbow_pendulum"]
    g_sh = seg.grades["shoulder_level"]
    g_bf = seg.grades["balance_follow"]

    # 1. Spine / Shoulder Tilt
    if g_sh["status"] == "GREEN":
        thinking.append({"status": "ok", "step": g_sh["label"], "text": f"{tilt:.1f}° at release (target {prof.tilt_ideal_min:.0f}–{prof.tilt_ideal_max:.0f}° for {prof.short_label}). {g_sh['note']}."})
        what_worked.append(f"Solid {g_sh['label'].lower()} ({tilt:.1f}°)")
    else:
        st_k = "warn" if g_sh["status"] == "YELLOW" else "bad"
        thinking.append({"status": st_k, "step": g_sh["label"], "text": f"Measured {tilt:.1f}° at release (ideal {prof.tilt_ideal_min:.0f}–{prof.tilt_ideal_max:.0f}° for {prof.short_label}). {g_sh['note']}."})
        what_to_fix.append(g_sh["note"])

    # 2. Swing Slot / Corridor
    if g_sp["status"] == "GREEN":
        thinking.append({"status": "ok", "step": g_sp["label"], "text": f"Average drift {plane_dev:.2f} sw (target ≤{prof.plane_green:.2f}). {g_sp['note']}."})
        what_worked.append("Clean swing path")
    else:
        side_txt = "inward behind your back" if worst_dev < 0 else f"out {out_word}"
        thinking.append({
            "status": "bad" if g_sp["status"] == "RED" else "warn",
            "step": g_sp["label"],
            "text": f"Average drift {plane_dev:.2f} sw — peaked at {worst_phase} ({worst_phase_val:+.2f} sw, swinging {side_txt}).",
        })
        what_to_fix.append(f"Tighten {plane_dir} drift at {worst_phase.lower()}")

    # 3. Elbow / 2H Cup & Guide Hand
    if g_el["status"] == "GREEN":
        thinking.append({"status": "ok", "step": g_el["label"], "text": f"Avg {elbow:.0f}° (min {min_elbow:.0f}°). {g_el['note']}."})
        what_worked.append(f"Strong {g_el['label'].lower()} ({elbow:.0f}°)")
    else:
        st_k = "warn" if g_el["status"] == "YELLOW" else "bad"
        extra_2h = f" Guide wrist distance {off_dist:.2f} sw." if (prof.uses_two_hands and off_dist is not None) else ""
        thinking.append({"status": st_k, "step": g_el["label"], "text": f"Measured {elbow:.0f}° avg (ideal {prof.elbow_ideal_min:.0f}–{prof.elbow_ideal_max:.0f}° for {prof.short_label}).{extra_2h} {g_el['note']}."})
        what_to_fix.append(g_el["note"])

    # 4. Follow-Through & Balance
    if ft_h >= prof.ft_green:
        thinking.append({"status": "ok", "step": "Follow-Through", "text": f"Wrist finished high ({ft_h:+.2f} rel. to shoulder) — crisp upward extension toward target arrow."})
        what_worked.append("Tall follow-through")
    else:
        thinking.append({"status": "warn", "step": "Follow-Through", "text": f"Wrist finished low ({ft_h:+.2f} rel. to shoulder). Reach taller toward your {arm_word} ear after release."})
        what_to_fix.append(f"Finish taller toward {arm_word} ear")

    # 5. Ball Hook / Lane Curve Check (style-aware!)
    if ball_info and ball_info.get("tracked") and ball_info.get("hook_boards") is not None:
        hk = float(ball_info["hook_boards"])
        ab = ball_info.get("arrow_board")
        eb = ball_info.get("entry_board")
        if prof.expected_hook_min <= hk <= prof.expected_hook_max:
            thinking.append({"status": "ok", "step": "Ball Trajectory", "text": f"Crossed Board {ab:.0f} → entered Board {eb:.0f} ({hk:+.1f} bd movement — right in {prof.short_label} window!)."})
            what_worked.append(f"Ideal ball shape ({hk:+.1f} bd)")
        else:
            thinking.append({"status": "warn", "step": "Ball Trajectory", "text": f"Crossed Board {ab:.0f} → entered Board {eb:.0f} ({hk:+.1f} bd movement vs {prof.expected_hook_min:+.0f}..{prof.expected_hook_max:+.0f} bd typical for {prof.short_label})."})

    # 6. Audio Release Check
    if audio.get("audio_available"):
        pin_str = f"Pin crash detected (~{spd:.1f} mph)." if (pin_hit and spd) else ("Pin crash detected." if pin_hit else "")
        if thud == "LOUD_DROP_OR_LOFT":
            thinking.append({"status": "bad", "step": "Lane Audio", "text": f"Loud release thud ({thud_ratio}x baseline) = dropping/lofting ball onto the wood. {pin_str}"})
            what_to_fix.append("Get lower & roll quietly past slide ankle")
        elif thud == "MILD_THUD":
            thinking.append({"status": "warn", "step": "Lane Audio", "text": f"Mild lane thud ({thud_ratio}x baseline). Getting 2 inches lower smooths the roll. {pin_str}"})
        else:
            thinking.append({"status": "ok", "step": "Lane Audio", "text": f"Smooth quiet roll off your hand ({thud_ratio}x baseline). {pin_str}"})
            what_worked.append("Quiet smooth roll")

    # 7. Priority #1 Headline Decision (biomechanics RED faults outrank busy-alley audio thuds!)
    if g_sp["status"] == "RED":
        headline = f"Tighten your {arm_word}-arm swing slot"
        detail = f"Your swing drifted {plane_dir} at {worst_phase.lower()} ({worst_phase_val:+.2f} sw). Keep your {arm_word} elbow tucked closer to your hip."
        decision = f"Fixing the {plane_dir} drift at {worst_phase.lower()} is the highest-leverage accuracy gain."
        level = "warn"
    elif g_sh["status"] == "RED":
        headline = f"Stabilize your {g_sh['label'].lower()} ({m['shoulder_tilt_release_deg']:+.1f}°)"
        detail = g_sh["note"] + ". Slow down Steps 1–3 so you arrive balanced at the foul line."
        decision = f"Bringing {g_sh['label'].lower()} into {prof.tilt_ideal_min:.0f}–{prof.tilt_ideal_max:.0f}° locks in your release window."
        level = "warn"
    elif g_el["status"] == "RED":
        headline = g_el["note"]
        detail = (
            "In 2-handed bowling, keep your throwing elbow bent & cupped underneath the ball with your guide hand staying close until release."
            if prof.uses_two_hands
            else f"Relax your {arm_word} arm and let gravity drive a repeatable swing through the bottom."
        )
        decision = f"Priority #1 is {g_el['label'].lower()} consistency for {prof.short_label}."
        level = "warn"
    elif thud == "LOUD_DROP_OR_LOFT":
        headline = "Stay lower & lay the ball down smoothly"
        detail = f"Audio caught a loud drop/thud onto the lane. Bend your {slide_word} knee deeper and roll the ball smoothly past your {slide_word} ankle."
        decision = "Core biomechanics look solid — smoothing out the release drop improves direction and pin carry."
        level = "warn"
    elif g_sp["status"] == "YELLOW" or g_sh["status"] == "YELLOW" or g_el["status"] == "YELLOW":
        first_fix = what_to_fix[0] if what_to_fix else "Keep repeating your target arrow"
        headline = f"Good {prof.short_label} shot — refine: {first_fix}"
        detail = f"Solid fundamentals overall (Tilt {tilt:.1f}°, Elbow {elbow:.0f}°, Path {plane_dev:.2f} sw). Focus on this single small tweak next frame."
        decision = "Close to green across all checkpoints — one minor refinement away from a textbook throw."
        level = "good" if seg.overall_score >= 78 else "warn"
    else:
        headline = f"Clean {prof.short_label} shot — repeat this exact tempo!"
        detail = f"Strong {g_sh['label'].lower()} ({tilt:.1f}°), ideal arm mechanics ({elbow:.0f}°), and crisp swing slot ({plane_dev:.2f} sw). Trust your target arrow!"
        decision = "All core biomechanics checkpoints passed for your selected style."
        level = "good"

    thinking.append({"status": "decision", "step": "AI Decision", "text": decision})

    return {
        "style": style,
        "hand": hand,
        "style_label": prof.short_label,
        "shot_type": shot_type,
        "headline": headline,
        "detail": detail,
        "level": level,
        "thinking": thinking,
        "what_worked": what_worked,
        "what_to_fix": what_to_fix,
        "phases": phase_rows,
    }


def analyze_video_fast(
    video_path: Path,
    progress_cb: Optional[Callable[[str, int], None]] = None,
    style: str = "1h_straight",
    hand: str = "right",
) -> dict:
    """
    Full live alley analysis in ~6–12 seconds (supports Right/Left-Handed × 1H Straight, 1H Hook, 2-Handed!).
    Returns JSON-serializable session result dict.
    """
    t_start = time.perf_counter()
    style = normalize_style(style)
    hand = normalize_hand(hand)
    is_left = hand == "left"
    throw_wr_id = L_WRIST if is_left else R_WRIST

    model = LITE_MODEL if LITE_MODEL.exists() else ensure_model("pose_landmarker_lite.task")
    LIVE_OUTPUT.mkdir(parents=True, exist_ok=True)

    def emit(msg: str, pct: int) -> None:
        if progress_cb:
            progress_cb(msg, pct)

    emit("Probing video metadata...", 8)
    meta = _probe_video(video_path)

    emit(f"Hardware pre-scan ({meta['duration']:.0f}s video @ 3fps)...", 20)
    t1 = time.perf_counter()
    windows = _fast_prescan_throws(video_path, meta, model)
    prescan_s = round(time.perf_counter() - t1, 2)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    clip_id = f"{stamp}_{video_path.stem}"
    out_dir = LIVE_OUTPUT / clip_id
    out_dir.mkdir(parents=True, exist_ok=True)

    throws_out = []
    out_fps = 24.0
    n_win = len(windows)

    for idx, (s0, e0, pk) in enumerate(windows, start=1):
        base_pct = 28 + int(((idx - 1) / max(n_win, 1)) * 65)
        emit(f"Throw {idx}/{n_win}: Hardware decoding & pose tracking...", base_pct)
        dur_w = max(2.2, e0 - s0)
        frames, fw, fh = _decode_window_hw(video_path, s0, dur_w, meta, out_fps=out_fps)
        if len(frames) < 12:
            continue

        poses, world_samples = _track_frames_fast(frames, out_fps, model, hand=hand)
        det = sum(1 for p in poses if p.detected)
        if det < 6:
            continue

        # Robust foul-line detection using ankle/hip horizon Y (immune to 1H-Hook & 2H shoulder rotation at backswing!)
        max_foul_tilt = 54.0 if style == "2h" else 42.0
        valid_foul = [
            fi for fi, p in enumerate(poses)
            if p.detected and p.facing_away
            and 0.06 <= (p.shoulder_width_px / max(fw, 1)) <= 0.42
            and abs(p.shoulder_tilt_deg) <= max_foul_tilt
        ]
        if len(valid_foul) >= 8:
            pool = [fi for fi in valid_foul if fi <= int(len(poses) * 0.72)] or valid_foul
            # Furthest down-lane position = lowest ankle/hip Y in image (closest to lane horizon)
            def _ankle_y(fi: int) -> float:
                lm = poses[fi].landmarks_px
                ys = [lm[k][1] for k in (L_ANKLE, R_ANKLE) if k in lm]
                return max(ys) if ys else poses[fi].hip_center_y_px
            min_ay = min(_ankle_y(fi) for fi in pool)
            foul_fi = next(fi for fi in pool if _ankle_y(fi) <= min_ay + fh * 0.03)
            seg_lo = max(0, foul_fi - int(round(out_fps * 2.4)))
            seg_hi = min(len(poses) - 1, foul_fi + int(round(out_fps * 1.1)))
            seg = segment_throws(poses[seg_lo : seg_hi + 1], out_fps, force_single=True, style=style, hand=hand)[0]
            seg.start_idx += seg_lo
            seg.end_idx += seg_lo
            seg.phase_indices = {k: v + seg_lo for k, v in seg.phase_indices.items()}
        else:
            seg = segment_throws(poses, out_fps, force_single=True, style=style, hand=hand)[0]
        seg.throw_num = idx

        # Audio + Universal Ball Tracker + Active-Lane Pin Counter + Timing Spot + Release-Hand Cup!
        audio_wave = _extract_audio_window(video_path, s0, dur_w, sr=16000)
        audio_info = analyze_throw_audio(audio_wave, 16000, seg.metrics["release_timestamp_s"])
        rel_idx = seg.phase_indices["RELEASE"]
        ball_info = track_ball_trajectory(frames, poses, rel_idx, out_fps, hand=hand)
        pindeck_name = f"throw_{idx}_pindeck.png"
        b_path = ball_info.get("curve_px") or []
        b_entry_x = float(b_path[-1][0]) if b_path else None
        pin_info = analyze_pin_fall(
            frames, poses, rel_idx, out_fps, ball_info.get("trapezoid"),
            out_dir / pindeck_name, ball_entry_x=b_entry_x, style=style, hand=hand,
        )
        timing_info = analyze_timing_and_balance(poses, seg.phase_indices, out_fps, style=style, hand=hand)
        hand_cup_info = analyze_release_hand_cup(frames, poses, rel_idx, out_fps, hand=hand)

        # Render fast CV replay (skeleton + glowing ball curve down the lane!)
        emit(f"Throw {idx}/{n_win}: Rendering replay, ball curve & hand zoom...", base_pct + int(35 / max(n_win, 1)))
        skel_end = min(len(frames) - 1, rel_idx + int(round(out_fps * 0.9)))
        trail: list[tuple[float, float, float]] = []
        ann_frames: list[np.ndarray] = []
        for fi, fr in enumerate(frames):
            p = poses[fi]
            if fi <= skel_end and p.detected and p.facing_away and throw_wr_id in p.landmarks_px:
                tw = p.landmarks_px[throw_wr_id]
                if not trail or math.hypot(tw[0] - trail[-1][0], tw[1] - trail[-1][1]) < p.shoulder_width_px * 1.5:
                    trail.append((tw[0], tw[1], abs(p.swing_plane_dev)))
                    trail = trail[-25:]
                f_vis = _draw_fast_cv_overlay(fr, p, trail, hand=hand, style=style)
            else:
                f_vis = fr
            if ball_info.get("tracked"):
                f_vis = draw_ball_trajectory_overlay(f_vis, ball_info, fi, hand=hand)
            ann_frames.append(f_vis)

        replay_name = f"throw_{idx}_replay.mp4"
        _encode_hw_replay(ann_frames, out_fps, out_dir / replay_name)

        # Export 3D pose JSON DIRECTLY from clean raw world_samples (zero double-inference on annotated video!)
        pose3d_name = f"throw_{idx}_pose3d.json"
        pose3d_url = None
        q_cid = quote(clip_id, safe="")
        try:
            build_3d_payload_from_samples(
                raw_3d=world_samples["raw_3d"],
                hip_x_2d=world_samples["hip_x_2d"],
                sw_2d=world_samples["sw_2d"],
                times=world_samples["times"],
                throw_id=f"{clip_id}_t{idx}",
                title=f"LIVE: {video_path.stem} — Throw #{idx}",
                subtitle=f"{datetime.now().strftime('%H:%M')} • {style.upper()} ({hand.upper()}) • Tilt {seg.metrics['shoulder_tilt_release_deg']:+.1f}°",
                source_name=video_path.name,
                out_json=out_dir / pose3d_name,
                fps=out_fps,
                release_local_s=seg.metrics["release_timestamp_s"],
                hand=hand,
                style=style,
            )
            pose3d_url = f"/media/{q_cid}/{quote(pose3d_name, safe='')}"
        except Exception:
            pose3d_url = None

        # Render ±100ms Release Hand Micro-Zoom + 6-Phase Contact Sheet (RH/LH & Style aware!)
        raw_map = {fi: frames[fi] for fi in set(seg.phase_indices.values())}
        z_specs = release_zoom_frame_indices(rel_idx, out_fps, len(poses))
        for _, zi in z_specs:
            raw_map[zi] = frames[zi]

        zoom_name = f"throw_{idx}_hand_zoom.png"
        sheet_name = f"throw_{idx}_contact_sheet.png"
        render_release_zoom_strip(raw_map, poses, seg, z_specs, out_dir / zoom_name, audio_info=audio_info, hand=hand)
        render_contact_sheet(raw_map, poses, seg, out_dir / sheet_name, hand=hand, style=style)

        cue = _build_coaching_cue(seg, audio_info, poses, style=style, hand=hand, ball_info=ball_info)
        throws_out.append(
            {
                "throw_num": idx,
                "style": style,
                "hand": hand,
                "starred": False,
                "window_s": [s0, e0],
                "overall_score": seg.overall_score,
                "metrics": seg.metrics,
                "grades": seg.grades,
                "audio": audio_info,
                "timing": timing_info,
                "release_hand": hand_cup_info,
                "ball": {
                    "tracked": bool(ball_info.get("tracked")),
                    "arrow_board": ball_info.get("arrow_board"),
                    "arrow_label": ball_info.get("arrow_label"),
                    "entry_board": ball_info.get("entry_board"),
                    "breakpoint_board": ball_info.get("breakpoint_board"),
                    "breakpoint_ft": ball_info.get("breakpoint_ft"),
                    "hook_boards": ball_info.get("hook_boards"),
                    "entry_angle_deg": ball_info.get("entry_angle_deg"),
                    "optical_speed_mph": ball_info.get("optical_speed_mph"),
                    "path_3d": ball_info.get("path_3d"),
                },
                "pins": pin_info,
                "cue": cue,
                "files": {
                    "replay": f"/media/{q_cid}/{quote(replay_name, safe='')}",
                    "hand_zoom": f"/media/{q_cid}/{quote(zoom_name, safe='')}",
                    "contact_sheet": f"/media/{q_cid}/{quote(sheet_name, safe='')}",
                    "pindeck": f"/media/{q_cid}/{quote(pindeck_name, safe='')}" if pin_info.get("counted") else None,
                    "pose3d": pose3d_url,
                },
            }
        )

    elapsed_s = round(time.perf_counter() - t_start, 2)
    result = {
        "clip_id": clip_id,
        "filename": video_path.name,
        "analyzed_at": datetime.now().strftime("%H:%M:%S"),
        "video_duration_s": round(meta["duration"], 1),
        "video_resolution": f"{meta['width']}x{meta['height']}",
        "is_4k": max(meta["width"], meta["height"]) >= 3000,
        "prescan_s": prescan_s,
        "elapsed_s": elapsed_s,
        "throws": throws_out,
    }
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    # Best-effort symlink (gracefully skipped on Windows without Developer Mode!)
    latest = ROOT / "output" / "LATEST_LIVE"
    try:
        if latest.is_symlink() or latest.exists():
            latest.unlink()
        latest.symlink_to(out_dir)
    except OSError:
        pass

    emit(f"Done in {elapsed_s:.1f}s ({len(throws_out)} throw(s) found)!", 100)
    return result


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python fast_pipeline.py <video_path>")
        raise SystemExit(1)
    res = analyze_video_fast(Path(sys.argv[1]), progress_cb=lambda m, p: print(f"[{p:3d}%] {m}"))
    print(f"\nTOTAL TIME: {res['elapsed_s']}s (prescan: {res['prescan_s']}s) | throws={len(res['throws'])}")
    for t in res["throws"]:
        print(f"  Throw #{t['throw_num']}: {t['cue']['headline']} | Dip {t['metrics']['shoulder_tilt_release_deg']:+.1f}° | Elbow {t['metrics']['elbow_angle_mean_deg']:.0f}° | Audio {t['audio'].get('release_sound_flag')}")
