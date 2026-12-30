"""Extract smoothed 3D world-space pose trajectories (MediaPipe pose_world_landmarks) for Three.js replay."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from pose_engine import (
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
)

ROOT = Path(__file__).resolve().parent
FULL_MODEL = ROOT / "models" / "pose_landmarker_full.task"
LITE_MODEL = ROOT / "models" / "pose_landmarker_lite.task"
SIM_DATA_DIR = ROOT / "3d-sim" / "real_throws"

# 13 core joints + feet/hands for crisp 3D skeletal rendering
JOINT_KEYS = [
    ("nose", NOSE),
    ("l_sh", L_SHOULDER),
    ("r_sh", R_SHOULDER),
    ("l_elb", L_ELBOW),
    ("r_elb", R_ELBOW),
    ("l_wri", L_WRIST),
    ("r_wri", R_WRIST),
    ("l_hip", L_HIP),
    ("r_hip", R_HIP),
    ("l_knee", L_KNEE),
    ("r_knee", R_KNEE),
    ("l_ank", L_ANKLE),
    ("r_ank", R_ANKLE),
    ("l_foot", 31),  # LEFT_FOOT_INDEX
    ("r_foot", 32),  # RIGHT_FOOT_INDEX
]


def _smooth_series(arr: np.ndarray, win: int = 5) -> np.ndarray:
    """Zero-phase 5-point Savitzky-Golay cubic smoother (preserves sharp release wrist snap without Gaussian lag/smear!)."""
    if len(arr) < 5 or win <= 1:
        return arr
    # Analytic 5-point quadratic/cubic Savitzky-Golay weights: [-3, 12, 17, 12, -3] / 35
    weights = np.array([-3.0, 12.0, 17.0, 12.0, -3.0], dtype=np.float64) / 35.0
    pad = 2
    padded = np.pad(arr, ((pad, pad), (0, 0), (0, 0)), mode="edge")
    out = np.empty_like(arr)
    for i in range(len(arr)):
        out[i] = np.tensordot(weights, padded[i : i + 5], axes=(0, 0))
    return out


def _ghost_wrist_curve(u_grid: np.ndarray) -> np.ndarray:
    """Ideal Ghost normalized right-wrist vertical height relative to shoulder across u in [0.04..0.85]."""
    # Keypoints matching KF_GOOD in 3d-sim/index.html:
    # u=0.04 (setup, mid), u=0.24 (pushaway, mid-low), u=0.37 (drop, low),
    # u=0.50 (backswing peak, high), u=0.645 (release bottom, lowest), u=0.76 (tall right-ear finish, highest!)
    ku = np.array([0.04, 0.14, 0.24, 0.37, 0.50, 0.58, 0.645, 0.75, 0.85])
    ky = np.array([-0.35, -0.35, -0.45, -0.78, -0.22, -0.58, -0.88, +0.42, +0.42])
    return np.interp(u_grid, ku, ky)


def _dtw_align_to_ghost(
    real_wy: np.ndarray,
    times_np: np.ndarray,
    rel_i: int,
) -> np.ndarray:
    """
    Anchored Dynamic Time Warping (DTW):
    Aligns real approach & swing phases smoothly to the Ideal Ghost timeline u while anchoring release at u=0.645.
    """
    n = len(real_wy)
    u_out = np.zeros(n, dtype=np.float64)
    rel_t = float(times_np[rel_i])

    def _warp_segment(seq_real: np.ndarray, u_lo: float, u_hi: float) -> np.ndarray:
        m = len(seq_real)
        if m <= 2:
            return np.linspace(u_lo, u_hi, m)
        k_steps = max(m, 32)
        u_grid = np.linspace(u_lo, u_hi, k_steps)
        seq_ghost = _ghost_wrist_curve(u_grid)

        # Normalize both signals to [0..1] for tempo-invariant shape matching
        r_span = max(float(seq_real.max() - seq_real.min()), 0.15)
        g_span = max(float(seq_ghost.max() - seq_ghost.min()), 0.15)
        r_n = (seq_real - seq_real.min()) / r_span
        g_n = (seq_ghost - seq_ghost.min()) / g_span

        # Classic DP DTW with gentle diagonal preference (prevents extreme warping stalls)
        dp = np.full((m, k_steps), 1e9, dtype=np.float64)
        ptr = np.zeros((m, k_steps), dtype=np.int32)
        dp[0, 0] = abs(r_n[0] - g_n[0])
        for i in range(m):
            for j in range(k_steps):
                if i == 0 and j == 0:
                    continue
                # Slight linear-progress regularizer keeps tempo smooth & realistic
                lin_pen = 0.28 * abs((i / max(m - 1, 1)) - (j / max(k_steps - 1, 1)))
                cost = abs(r_n[i] - g_n[j]) + lin_pen
                best_prev = 1e9
                best_dir = 0
                if i > 0 and j > 0 and dp[i - 1, j - 1] < best_prev:
                    best_prev, best_dir = dp[i - 1, j - 1], 1
                if i > 0 and dp[i - 1, j] < best_prev:
                    best_prev, best_dir = dp[i - 1, j], 2
                if j > 0 and dp[i, j - 1] < best_prev:
                    best_prev, best_dir = dp[i, j - 1], 3
                dp[i, j] = cost + best_prev
                ptr[i, j] = best_dir

        # Backtrack optimal warp path -> average matched j for each i
        matched_j = [[] for _ in range(m)]
        ci, cj = m - 1, k_steps - 1
        while True:
            matched_j[ci].append(cj)
            if ci == 0 and cj == 0:
                break
            d = ptr[ci, cj]
            if d == 1:
                ci -= 1; cj -= 1
            elif d == 2:
                ci -= 1
            else:
                cj -= 1
        warped = np.array([u_grid[int(round(np.mean(js)))] for js in matched_j], dtype=np.float64)
        # Enforce strict monotonic non-decreasing u
        return np.maximum.accumulate(warped)

    # Pre-release segment [0 .. rel_i] -> [u_start .. 0.645]
    dt_pre = float(rel_t - times_np[0])
    u_start = float(np.clip(0.645 - (dt_pre / 2.15) * (0.645 - 0.04), 0.04, 0.56))
    u_out[: rel_i + 1] = _warp_segment(real_wy[: rel_i + 1], u_start, 0.645)

    # Post-release segment [rel_i .. n-1] -> [0.645 .. u_end]
    if rel_i < n - 1:
        dt_post = float(times_np[-1] - rel_t)
        u_end = float(np.clip(0.645 + (dt_post / 0.85) * (0.82 - 0.645), 0.68, 0.85))
        u_out[rel_i:] = _warp_segment(real_wy[rel_i:], 0.645, u_end)

    u_out[rel_i] = 0.645
    return u_out


def build_3d_payload_from_samples(
    raw_3d: list[list[list[float]]],
    hip_x_2d: list[float],
    sw_2d: list[float],
    times: list[float],
    throw_id: str,
    title: str,
    subtitle: str,
    source_name: str,
    out_json: Path,
    fps: float = 24.0,
    release_local_s: Optional[float] = None,
    hand: str = "right",
    style: str = "1h_straight",
) -> dict:
    """Build DTW-aligned, Savitzky-Golay smoothed 3D JSON directly from raw MediaPipe world samples (RH & LH aware!)."""
    if len(raw_3d) < 8:
        raise RuntimeError(f"Not enough clean 3D pose frames ({len(raw_3d)})")

    is_left = str(hand).lower() == "left"
    arr = _smooth_series(np.array(raw_3d, dtype=np.float64), win=5)
    times_np = np.array(times, dtype=np.float64)
    sw_np = np.array(sw_2d, dtype=np.float64)
    hx_np = np.array(hip_x_2d, dtype=np.float64)

    j_names = [k for k, _ in JOINT_KEYS]
    idx_tw = j_names.index("l_wri" if is_left else "r_wri")
    idx_te = j_names.index("l_elb" if is_left else "r_elb")
    idx_ts = j_names.index("l_sh" if is_left else "r_sh")
    idx_rsh = j_names.index("r_sh")
    idx_lsh = j_names.index("l_sh")
    idx_lank = j_names.index("l_ank")
    idx_rank = j_names.index("r_ank")
    idx_lfoot = j_names.index("l_foot")
    idx_rfoot = j_names.index("r_foot")

    if release_local_s is not None:
        rel_i = int(np.argmin(np.abs(times_np - max(0.0, release_local_s))))
    else:
        pool = np.arange(max(4, int(len(arr) * 0.78)))
        min_sw = float(sw_np[pool].min())
        foul_i = int(pool[np.where(sw_np[pool] <= min_sw * 1.15)[0][0]])
        lo = max(0, foul_i - int(fps * 0.8))
        hi = min(len(arr) - 1, foul_i + int(fps * 0.5))
        rel_i = lo + int(np.argmin(arr[lo : hi + 1, idx_tw, 1]))

    # Keep ~3.2s window around release using ACTUAL timestamps (robust even if frames were filtered!)
    t_rel = float(times_np[rel_i])
    keep_mask = (times_np >= t_rel - 2.2) & (times_np <= t_rel + 1.1)
    if keep_mask.sum() >= 6:
        arr = arr[keep_mask]
        times_np = times_np[keep_mask]
        sw_np = sw_np[keep_mask]
        hx_np = hx_np[keep_mask]
        rel_i = int(np.argmin(np.abs(times_np - t_rel)))

    n = len(arr)
    rel_hx = float(hx_np[rel_i])

    # Scale gently to match 1.72m Ideal Ghost height
    head_y_rel = float(arr[rel_i, 0, 1])
    foot_y_rel = float(min(arr[rel_i, idx_lank, 1], arr[rel_i, idx_rank, 1]))
    raw_h = max(head_y_rel - foot_y_rel, 0.75)
    setup_h = max(float(arr[0, 0, 1] - min(arr[0, idx_lank, 1], arr[0, idx_rank, 1])), raw_h)
    height_scale = float(np.clip(1.56 / max(setup_h, 0.85), 0.85, 1.25))

    # DTW Temporal Alignment on the THROWING wrist (L_WRIST for LH, R_WRIST for RH!)
    real_wy = arr[:, idx_tw, 1] - arr[:, idx_ts, 1]
    u_warped = _dtw_align_to_ghost(real_wy, times_np, rel_i)

    # Mirror release anchor X cleanly to match Three.js Ghost (+0.045 for LH, -0.045 for RH!)
    x_anchor = +0.045 if is_left else -0.045

    frames_out = []
    for i in range(n):
        u = float(u_warped[i])
        if u <= 0.12:
            z_world = 3.10
        elif u <= 0.645:
            prog = (u - 0.12) / (0.645 - 0.12)
            z_world = 3.10 + (0.34 - 3.10) * prog
        else:
            z_world = 0.34 - 0.04 * min(1.0, (u - 0.645) / 0.10)

        x_world = x_anchor + float(np.clip((hx_np[i] - rel_hx) * 1.15, -0.35, 0.35))
        pts_scaled = arr[i] * height_scale
        min_y = float(min(
            pts_scaled[idx_lank, 1],
            pts_scaled[idx_rank, 1],
            pts_scaled[idx_lfoot, 1],
            pts_scaled[idx_rfoot, 1],
        ))
        y_shift = 0.035 - min_y

        joints_dict = {}
        for ji, (jname, _) in enumerate(JOINT_KEYS):
            joints_dict[jname] = [
                round(float(pts_scaled[ji, 0] + x_world), 4),
                round(float(pts_scaled[ji, 1] + y_shift), 4),
                round(float(pts_scaled[ji, 2] + z_world), 4),
            ]

        # Signed 3D throwing-side shoulder tilt (+ = tilting toward throwing arm!) & true 3D throwing elbow angle
        ls3, rs3 = pts_scaled[idx_lsh], pts_scaled[idx_rsh]
        dy_tilt = (rs3[1] - ls3[1]) if is_left else (ls3[1] - rs3[1])
        sh_dip = math.degrees(math.atan2(dy_tilt, max(abs(rs3[0] - ls3[0]), 0.05)))
        v1 = pts_scaled[idx_ts] - pts_scaled[idx_te]
        v2 = pts_scaled[idx_tw] - pts_scaled[idx_te]
        cos_e = np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6), -1.0, 1.0)
        el_deg = math.degrees(math.acos(float(cos_e)))

        frames_out.append({
            "u": round(float(u), 4),
            "t": round(float(times_np[i] - times_np[0]), 3),
            "dip_deg": round(float(sh_dip), 1),
            "elbow_deg": round(float(el_deg), 1),
            "j": joints_dict,
        })

    payload = {
        "id": throw_id,
        "title": title,
        "subtitle": subtitle,
        "source_video": source_name,
        "hand": "left" if is_left else "right",
        "style": style,
        "release_u": 0.645,
        "num_frames": len(frames_out),
        "frames": frames_out,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def extract_3d_throw(
    video_path: Path,
    throw_id: str,
    title: str,
    subtitle: str,
    out_json: Path,
    start_s: float = 0.0,
    end_s: Optional[float] = None,
    release_s_override: Optional[float] = None,
    use_lite: bool = False,
    hand: str = "right",
    style: str = "1h_straight",
) -> dict:
    """Extract real 3D MediaPipe pose_world_landmarks from a raw video clip into Three.js coordinates."""
    from setup_models import ensure_model

    if use_lite:
        model_path = LITE_MODEL if LITE_MODEL.exists() else ensure_model("pose_landmarker_lite.task")
    else:
        model_path = FULL_MODEL if FULL_MODEL.exists() else ensure_model("pose_landmarker_full.task")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps < 1.0 or fps > 240.0:
        fps = 30.0
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dur_s = total_f / max(fps, 1.0)
    t_lo = max(0.0, start_s)
    t_hi = min(dur_s, end_s) if end_s is not None else dur_s

    base_opts = mp_python.BaseOptions(model_asset_path=str(model_path))
    opts = vision.PoseLandmarkerOptions(
        base_options=base_opts,
        running_mode=vision.RunningMode.VIDEO,
        num_poses=2,
        min_pose_detection_confidence=0.42,
        min_pose_presence_confidence=0.42,
        min_tracking_confidence=0.42,
    )

    inf_scale = min(1.0, 512.0 / max(w, h))
    iw, ih = max(64, int(round(w * inf_scale))), max(64, int(round(h * inf_scale)))

    raw_3d = []
    hip_x_2d = []
    sw_2d = []
    times = []
    last_ts_ms = -1

    with vision.PoseLandmarker.create_from_options(opts) as landmarker:
        f_idx = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            t = f_idx / fps
            if t < t_lo:
                f_idx += 1
                continue
            if t > t_hi:
                break

            small = cv2.resize(fr, (iw, ih), interpolation=cv2.INTER_AREA) if inf_scale < 1.0 else fr
            rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
            ts_ms = max(last_ts_ms + 1, int(round(t * 1000.0)))
            last_ts_ms = ts_ms
            res = landmarker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)

            best_i = -1
            best_sc = -1e9
            for ci, lm2 in enumerate(res.pose_landmarks):
                ls, rs = lm2[L_SHOULDER], lm2[R_SHOULDER]
                lh, rh_l = lm2[L_HIP], lm2[R_HIP]
                cx = 0.5 * (lh.x + rh_l.x)
                sw_n = math.hypot(rs.x - ls.x, rs.y - ls.y)
                away = 1.5 if rs.x >= ls.x else -1.5
                sc = away + sw_n - abs(cx - 0.5) * 2.0
                if sc > best_sc and ci < len(res.pose_world_landmarks):
                    best_sc = sc
                    best_i = ci

            if best_i >= 0:
                lm2 = res.pose_landmarks[best_i]
                lm3 = res.pose_world_landmarks[best_i]
                ls2, rs2 = lm2[L_SHOULDER], lm2[R_SHOULDER]
                lh2, rh2 = lm2[L_HIP], lm2[R_HIP]
                nose2 = lm2[NOSE]
                lank2, rank2 = lm2[L_ANKLE], lm2[R_ANKLE]
                facing_away = rs2.x >= ls2.x
                sw_n = math.hypot(rs2.x - ls2.x, rs2.y - ls2.y)
                pts = [[float(lm3[j_idx].x), float(-lm3[j_idx].y), float(-lm3[j_idx].z)] for _, j_idx in JOINT_KEYS]

                nose3_y = pts[0][1]
                sh3_y = 0.5 * (pts[1][1] + pts[2][1])
                hip3_y = 0.5 * (pts[7][1] + pts[8][1])
                ank3_y = min(pts[11][1], pts[12][1])
                in_frame = (
                    0.03 <= nose2.y <= 0.88
                    and 0.04 <= ls2.y <= 0.92
                    and 0.04 <= rs2.y <= 0.92
                    and 0.10 <= lh2.y <= 0.96
                    and 0.10 <= rh2.y <= 0.96
                    and min(lank2.y, rank2.y) <= 0.99
                )
                # Relaxed vertical crouch threshold (+0.08m) so deep 2-Handed release stances are never dropped!
                anatomically_upright = (
                    nose3_y > hip3_y + 0.15
                    and sh3_y > hip3_y + 0.08
                    and hip3_y > ank3_y + 0.30
                )
                if facing_away and in_frame and anatomically_upright and 0.05 <= sw_n <= 0.42:
                    raw_3d.append(pts)
                    hip_x_2d.append(0.5 * (lh2.x + rh2.x))
                    sw_2d.append(sw_n)
                    times.append(t - t_lo)
            f_idx += 1
    cap.release()

    rel_local = max(0.0, release_s_override - t_lo) if release_s_override is not None else None
    return build_3d_payload_from_samples(
        raw_3d=raw_3d,
        hip_x_2d=hip_x_2d,
        sw_2d=sw_2d,
        times=times,
        throw_id=throw_id,
        title=title,
        subtitle=subtitle,
        source_name=video_path.name,
        out_json=out_json,
        fps=fps,
        release_local_s=rel_local,
        hand=hand,
        style=style,
    )


def main() -> None:
    """CLI: extract a DTW-aligned 3D skeleton JSON from any bowling video clip."""
    import argparse

    parser = argparse.ArgumentParser(description="Extract smoothed DTW-aligned 3D pose JSON for Three.js simulator.")
    parser.add_argument("video", type=Path, help="Input bowling clip (.mp4 / .mov)")
    parser.add_argument("-o", "--out", type=Path, default=None, help="Output JSON path")
    parser.add_argument("--title", default="Real Throw", help="Display title in 3D viewer")
    parser.add_argument("--start", type=float, default=0.0, help="Start timestamp (seconds)")
    parser.add_argument("--end", type=float, default=None, help="End timestamp (seconds)")
    args = parser.parse_args()

    out_p = args.out or (SIM_DATA_DIR / f"{args.video.stem}.json")
    data = extract_3d_throw(
        args.video,
        throw_id=args.video.stem,
        title=args.title,
        subtitle=f"Extracted from {args.video.name}",
        out_json=out_p,
        start_s=args.start,
        end_s=args.end,
    )
    print(f"Saved {out_p} ({data['num_frames']} 3D frames)")


if __name__ == "__main__":
    main()
