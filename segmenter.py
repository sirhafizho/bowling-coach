"""Auto-split multi-throw clips, detect 6 bowling phases, and grade anti-gutter checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from pose_engine import FramePose
from styles import grade_throw_for_style, normalize_hand, normalize_style


PHASE_NAMES = [
    "SETUP",
    "PUSHAWAY",
    "BACKSWING PEAK",
    "DOWNSWING",
    "RELEASE",
    "FOLLOW-THROUGH",
]


@dataclass
class ThrowSegment:
    throw_num: int
    start_idx: int
    end_idx: int
    phase_indices: dict[str, int]  # phase name -> global frame_idx
    metrics: dict
    grades: dict  # checkpoint -> {"status": "GREEN"|"YELLOW"|"RED", "value": str, "note": str}
    coaching_cues: list[str]
    overall_score: int  # 0-100 anti-gutter form score


def _smooth(arr: np.ndarray, win: int) -> np.ndarray:
    if len(arr) < 3 or win <= 1:
        return arr.copy()
    win = min(win, len(arr))
    if win % 2 == 0:
        win = max(1, win - 1)
    kernel = np.ones(win, dtype=np.float64) / win
    return np.convolve(arr, kernel, mode="same")


def _find_throw_windows(poses: list[FramePose], fps: float, force_single: bool = False) -> list[tuple[int, int]]:
    n = len(poses)
    if n == 0:
        return []

    detected_idxs = [i for i, p in enumerate(poses) if p.detected]
    if not detected_idxs:
        return []

    if force_single or (n / fps) < 8.0:
        return [(detected_idxs[0], detected_idxs[-1])]

    # Build activity signal from wrist speed + wrist vertical swing excursion
    speed = np.array([p.wrist_speed_sw_s if p.detected else 0.0 for p in poses], dtype=np.float64)
    w_y = np.array([p.wrist_rel_y if p.detected else 0.0 for p in poses], dtype=np.float64)
    det = np.array([1.0 if p.detected else 0.0 for p in poses], dtype=np.float64)

    win_short = max(3, int(round(fps * 0.25)))
    speed_sm = _smooth(speed, win_short)
    # Local vertical swing range in a 1-second window
    half_w = max(3, int(round(fps * 0.5)))
    swing_amp = np.zeros(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - half_w)
        hi = min(n, i + half_w + 1)
        if det[lo:hi].sum() > 2:
            vals = w_y[lo:hi][det[lo:hi] > 0.5]
            swing_amp[i] = float(vals.max() - vals.min())

    energy = _smooth(speed_sm * 0.6 + swing_amp * 2.5, max(5, int(round(fps * 0.4))))
    if energy.max() < 0.5:
        return [(detected_idxs[0], detected_idxs[-1])]

    # Peak detection with minimum separation of 3.5 seconds (time to wait for ball return)
    min_sep = int(round(fps * 3.5))
    thresh = max(float(np.percentile(energy, 75)) * 0.75, float(energy.max()) * 0.38)
    peaks: list[int] = []
    order = np.argsort(energy)[::-1]
    for idx in order:
        if energy[idx] < thresh:
            break
        if all(abs(int(idx) - p) >= min_sep for p in peaks):
            peaks.append(int(idx))
    peaks.sort()

    if not peaks:
        return [(detected_idxs[0], detected_idxs[-1])]

    # Pad each peak: 2.4s before peak to 1.4s after peak
    pre_pad = int(round(fps * 2.4))
    post_pad = int(round(fps * 1.4))
    windows: list[tuple[int, int]] = []
    for p in peaks:
        s = max(detected_idxs[0], p - pre_pad)
        e = min(detected_idxs[-1], p + post_pad)
        if windows and s < windows[-1][1]:
            mid = (windows[-1][1] + s) // 2
            windows[-1] = (windows[-1][0], mid)
            s = mid + 1
        if e - s >= max(10, int(round(fps * 0.6))):
            windows.append((s, e))

    return windows or [(detected_idxs[0], detected_idxs[-1])]


def _detect_phases(poses: list[FramePose], start: int, end: int, fps: float) -> dict[str, int]:
    """Identify the 6 key bowling moments inside [start, end]."""
    seg = poses[start : end + 1]
    m = len(seg)
    if m < 6:
        idxs = np.linspace(start, end, 6).astype(int)
        return dict(zip(PHASE_NAMES, [int(x) for x in idxs]))

    w_y = np.array([p.wrist_rel_y if p.detected else np.nan for p in seg], dtype=np.float64)
    w_spd = np.array([p.wrist_speed_sw_s if p.detected else 0.0 for p in seg], dtype=np.float64)

    # Fill missing values via linear interpolation
    valid = ~np.isnan(w_y)
    if valid.sum() < 4:
        idxs = np.linspace(start, end, 6).astype(int)
        return dict(zip(PHASE_NAMES, [int(x) for x in idxs]))
    x_all = np.arange(m)
    w_y = np.interp(x_all, x_all[valid], w_y[valid])
    w_y_sm = _smooth(w_y, max(3, int(round(fps * 0.12))))
    w_spd_sm = _smooth(w_spd, max(3, int(round(fps * 0.12))))

    # Upward velocity after bottom of swing indicates release -> follow-through
    dy = np.gradient(w_y_sm) * fps

    # Anchor RELEASE first (prevents post-shot fist-pumps / towel wipes from hijacking FOLLOW-THROUGH!):
    # Release occurs in the active throw region [20% .. 82%] as low wrist + fast upward inflection + high speed
    rel_lo = max(2, int(m * 0.20))
    rel_hi = min(m - 2, max(rel_lo + 1, int(m * 0.85)))
    rel_window = np.arange(rel_lo, rel_hi + 1)
    rel_score = (-w_y_sm[rel_window]) * 1.3 + np.clip(dy[rel_window], 0, 12) * 0.45 + w_spd_sm[rel_window] * 0.30
    rel_local = int(rel_window[int(np.argmax(rel_score))])

    # Follow-through peak strictly within [rel + 0.10s .. rel + 0.85s] (immune to post-shot celebrations!)
    ft_lo = min(m - 1, rel_local + max(2, int(round(fps * 0.10))))
    ft_hi = min(m - 1, rel_local + max(3, int(round(fps * 0.85))))
    ft_local = ft_lo + int(np.argmax(w_y_sm[ft_lo : ft_hi + 1])) if ft_hi > ft_lo else min(m - 1, rel_local + 2)

    # Backswing peak: local maximum of wrist_rel_y before release (0.25s - 1.3s before release)
    bs_lo = max(1, rel_local - int(round(fps * 1.35)))
    bs_hi = max(bs_lo + 1, rel_local - int(round(fps * 0.22)))
    if bs_hi > bs_lo and bs_hi <= m:
        bs_local = bs_lo + int(np.argmax(w_y_sm[bs_lo:bs_hi]))
    else:
        bs_local = max(1, int(rel_local * 0.55))

    # Downswing: midpoint between backswing peak and release
    ds_local = int(round(0.5 * (bs_local + rel_local)))

    # Pushaway: before backswing peak
    pa_local = max(1, bs_local - int(round(fps * 0.55)))
    if pa_local >= bs_local:
        pa_local = max(1, bs_local - 1)

    # Setup: calm moment before pushaway
    su_local = max(0, pa_local - int(round(fps * 0.65)))

    # Enforce strict monotonic ordering inside [0, m-1]
    raw = [su_local, pa_local, bs_local, ds_local, rel_local, ft_local]
    fixed = [int(np.clip(raw[0], 0, m - 6))]
    for k in range(1, 6):
        lo_k = fixed[-1] + 1
        hi_k = m - (6 - k)
        fixed.append(int(np.clip(raw[k], lo_k, hi_k)))

    return {name: start + idx for name, idx in zip(PHASE_NAMES, fixed)}


def _grade_throw(
    poses: list[FramePose],
    start: int,
    end: int,
    phases: dict[str, int],
    style: str = "1h_straight",
    hand: str = "right",
) -> tuple[dict, dict, list[str], int]:
    """Compute multi-style biomechanics metrics & Green/Yellow/Red grades."""
    style = normalize_style(style)
    hand = normalize_hand(hand)
    arm_word = "right" if hand == "right" else "left"
    out_word = "wide right" if hand == "right" else "wide left"

    swing_start = phases["BACKSWING PEAK"]
    swing_end = phases["FOLLOW-THROUGH"]
    rel_idx = phases["RELEASE"]
    ft_idx = phases["FOLLOW-THROUGH"]

    valid_all = [p for p in poses[start : end + 1] if p.detected]
    valid_swing = [p for p in poses[swing_start : swing_end + 1] if p.detected]
    if not valid_swing:
        valid_swing = valid_all

    # 1. Swing Plane Deviation (during backswing -> follow-through)
    devs = [p.swing_plane_dev for p in valid_swing]
    abs_devs = [abs(d) for d in devs]
    mean_abs_dev = float(np.mean(abs_devs)) if abs_devs else 0.0
    worst_dev = float(devs[int(np.argmax(abs_devs))]) if devs else 0.0
    dev_dir = "behind back" if worst_dev < -0.18 else (f"flared {out_word}" if worst_dev > 0.18 else "on-plane")

    # 2. Elbow angle & 2H off-hand support (backswing peak -> release)
    rel_slice = [p for p in poses[swing_start : rel_idx + 1] if p.detected] or valid_swing
    elbow_angles = [p.elbow_angle_deg for p in rel_slice]
    min_elbow = float(min(elbow_angles)) if elbow_angles else 180.0
    mean_elbow = float(np.mean(elbow_angles)) if elbow_angles else 180.0
    off_dists = [p.off_hand_dist_sw for p in rel_slice if getattr(p, "off_hand_dist_sw", None) is not None]
    off_hand_med = float(np.median(off_dists)) if off_dists else None

    # 3. Shoulder / Spine Tilt at Release
    rel_pose = poses[rel_idx] if poses[rel_idx].detected else valid_swing[-1]

    # 4. Head Stability (detrended linear slope across delivery glide so athletic knee bend != "head bobbing"!)
    sw_med = float(np.median([p.shoulder_width_px for p in valid_swing])) if valid_swing else 100.0
    head_ys = np.array([p.head_y_px for p in valid_swing], dtype=np.float64)
    if len(head_ys) >= 4:
        xs_h = np.arange(len(head_ys), dtype=np.float64)
        lin = np.poly1d(np.polyfit(xs_h, head_ys, 1))(xs_h)
        resid_h = head_ys - lin
        head_bounce_sw = float((resid_h.max() - resid_h.min()) / max(sw_med, 1.0))
    else:
        head_bounce_sw = 0.0
    hip_xs = [p.hip_center_x_px for p in valid_all]
    hip_drift_sw = float((max(hip_xs) - min(hip_xs)) / max(sw_med, 1.0)) if hip_xs else 0.0
    ft_pose = poses[ft_idx] if poses[ft_idx].detected else valid_swing[-1]
    ft_height_sw = float(ft_pose.wrist_rel_y)

    metrics = {
        "swing_plane_mean_abs_sw": round(mean_abs_dev, 3),
        "swing_plane_worst_signed_sw": round(worst_dev, 3),
        "swing_plane_direction": dev_dir,
        "elbow_angle_mean_deg": round(mean_elbow, 1),
        "elbow_angle_min_deg": round(min_elbow, 1),
        "shoulder_tilt_release_deg": round(float(rel_pose.shoulder_tilt_deg), 1),
        "head_bounce_sw": round(head_bounce_sw, 3),
        "hip_drift_sw": round(hip_drift_sw, 3),
        "follow_through_height_sw": round(ft_height_sw, 3),
        "off_hand_dist_downswing_sw": round(off_hand_med, 3) if off_hand_med is not None else None,
        "release_timestamp_s": round(poses[rel_idx].timestamp_s, 3),
    }

    grades, score = grade_throw_for_style(metrics, style=style, hand=hand)

    # Top 2 style-aware concrete cues
    cues: list[str] = []
    if grades["swing_plane"]["status"] != "GREEN":
        if worst_dev < 0:
            cues.append(f"Keep your {arm_word} arm tracking in a clean slot — avoid wrapping behind your back.")
        else:
            cues.append(f"Tuck your {arm_word} elbow closer to your hip so the swing doesn't flare {out_word}.")
    if grades["elbow_pendulum"]["status"] != "GREEN":
        cues.append(grades["elbow_pendulum"]["note"])
    if grades["shoulder_level"]["status"] != "GREEN":
        cues.append(grades["shoulder_level"]["note"])
    if grades["balance_follow"]["status"] != "GREEN":
        cues.append("Finish with a tall follow-through toward your target arrow and hold your balance for 2 seconds.")
    if not cues:
        cues.append("Clean mechanics across the board! Lock in your target arrow and repeat this exact tempo.")
    return metrics, grades, cues[:2], score


def segment_throws(
    poses: list[FramePose],
    fps: float,
    force_single: bool = False,
    style: str = "1h_straight",
    hand: str = "right",
) -> list[ThrowSegment]:
    windows = _find_throw_windows(poses, fps, force_single=force_single)
    segments: list[ThrowSegment] = []
    for idx, (s, e) in enumerate(windows, start=1):
        phases = _detect_phases(poses, s, e, fps)
        metrics, grades, cues, score = _grade_throw(poses, s, e, phases, style=style, hand=hand)
        segments.append(
            ThrowSegment(
                throw_num=idx,
                start_idx=s,
                end_idx=e,
                phase_indices=phases,
                metrics=metrics,
                grades=grades,
                coaching_cues=cues,
                overall_score=score,
            )
        )
    return segments
