"""Open-source style bowling ball trajectory & arrow-board (1-39) tracker using background subtraction + lane homography."""

from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from pose_engine import FramePose, L_ANKLE, R_WRIST


def _detect_lane_trapezoid(
    bg_bgr: np.ndarray,
    release_pose: FramePose,
    hand: str = "right",
) -> dict:
    """
    Estimate lane foul-line -> pin-deck trapezoid from dark gutter rails in the static median frame,
    anchored cleanly around the bowler's release foot/wrist position.
    Returns normalized/pixel edges: y_foul, y_pins, left_foul, right_foul, left_pins, right_pins.
    """
    h, w = bg_bgr.shape[:2]
    gray = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2GRAY)
    is_left = str(hand).lower() == "left"
    throw_wr_id = 15 if is_left else R_WRIST

    # Anchor y_foul strictly on the LOWER shoe touching the floor (max y of L_ANKLE / R_ANKLE!)
    if release_pose.detected and L_ANKLE in release_pose.landmarks_px:
        lax, lay = float(release_pose.landmarks_px[L_ANKLE][0]), float(release_pose.landmarks_px[L_ANKLE][1])
        ray = float(release_pose.landmarks_px[28][1]) if 28 in release_pose.landmarks_px else lay
        twx = float(release_pose.landmarks_px[throw_wr_id][0]) if throw_wr_id in release_pose.landmarks_px else (lax + (w * -0.14 if is_left else w * 0.14))
        cx = 0.5 * (twx + w * 0.50)
        y_foul = float(np.clip(max(lay, ray) * 1.01, h * 0.48, h * 0.90))
        sw = max(float(release_pose.shoulder_width_px), w * 0.08)
    else:
        cx = w * 0.50
        y_foul = h * 0.68
        sw = w * 0.14

    # Behind-the-bowler perspective: bottom of white pins sits ~7-9% of frame height above the grounded shoe!
    y_pins = float(np.clip(y_foul - min(sw * 0.48, h * 0.085), h * 0.42, y_foul - h * 0.05))

    # Scan for dark gutter troughs to left & right of cx right between foul line & pins
    y_mid = int(round(0.60 * y_foul + 0.40 * y_pins))
    band = gray[max(0, y_mid - 8) : min(h, y_mid + 8), :].mean(axis=0)
    kernel = np.ones(9) / 9.0
    prof = np.convolve(band, kernel, mode="same")

    # Search for dark gutter minima left & right of lane center cx
    l_lo = max(0, int(cx - sw * 2.2))
    l_hi = max(l_lo + 10, int(cx - sw * 0.65))
    r_lo = min(w - 11, int(cx + sw * 0.65))
    r_hi = min(w - 1, int(cx + sw * 2.2))

    if l_hi > l_lo + 6 and r_hi > r_lo + 6:
        gx_l = l_lo + int(np.argmin(prof[l_lo:l_hi]))
        gx_r = r_lo + int(np.argmin(prof[r_lo:r_hi]))
        mid_w = max(gx_r - gx_l, sw * 1.6)
    else:
        mid_w = sw * 2.2
        gx_l = int(cx - mid_w / 2)
        gx_r = int(cx + mid_w / 2)

    mid_cx = 0.5 * (gx_l + gx_r)
    w_foul = mid_w * 1.45
    w_pins = mid_w * 0.58

    return {
        "y_foul": y_foul,
        "y_pins": y_pins,
        "y_arrows": y_foul - 0.36 * (y_foul - y_pins),
        "left_foul": mid_cx - w_foul / 2.0,
        "right_foul": mid_cx + w_foul / 2.0,
        "left_pins": mid_cx - w_pins / 2.0,
        "right_pins": mid_cx + w_pins / 2.0,
    }


def _pixel_to_board(x: float, y: float, trap: dict, hand: str = "right") -> float:
    """
    Map (x, y) inside lane trapezoid to official bowling board 1..39:
    - Right-handed: Board 1 = right gutter, Board 15 = 3rd arrow, Board 20 = center, Board 39 = left gutter.
    - Left-handed:  Board 1 = left gutter,  Board 15 = 3rd arrow, Board 20 = center, Board 39 = right gutter.
    """
    denom = max(trap["y_foul"] - trap["y_pins"], 1.0)
    t = float(np.clip((trap["y_foul"] - y) / denom, 0.0, 1.0))
    lx = trap["left_foul"] + t * (trap["left_pins"] - trap["left_foul"])
    rx = trap["right_foul"] + t * (trap["right_pins"] - trap["right_foul"])
    lane_w = max(rx - lx, 10.0)
    if str(hand).lower() == "left":
        frac = (x - lx) / lane_w
    else:
        frac = (rx - x) / lane_w
    board = 1.0 + frac * 38.0
    return float(np.clip(board, 1.0, 39.0))


def _describe_arrow(board: float, hand: str = "right") -> str:
    """Human-friendly description of which arrow (1..7 from bowler's dominant gutter) the ball crossed."""
    is_left = str(hand).lower() == "left"
    outside_lbl = "left" if is_left else "right"
    inside_lbl = "right" if is_left else "left"
    arrows = [
        (5, f"1st arrow (far {outside_lbl})"),
        (10, "2nd arrow"),
        (15, "3rd arrow (pocket line)"),
        (20, "4th arrow (dead center)"),
        (25, f"5th arrow ({inside_lbl} of center)"),
        (30, "6th arrow"),
        (35, f"7th arrow (far {inside_lbl})"),
    ]
    best_b, best_name = min(arrows, key=lambda kv: abs(kv[0] - board))
    diff = board - best_b
    if abs(diff) <= 1.2:
        return f"Board {board:.0f} — right over {best_name}"
    side = inside_lbl if diff > 0 else outside_lbl
    return f"Board {board:.0f} ({abs(diff):.0f} bd {side} of {best_name.split(' (')[0]})"


def track_ball_trajectory(
    frames: list[np.ndarray],
    poses: list[FramePose],
    release_idx: int,
    fps: float,
    hand: str = "right",
) -> dict:
    """
    Track the bowling ball rolling down the lane after release using static median-frame differencing
    + perspective-aware nearest-neighbor gating, then fit a smooth lane curve & arrow board!
    """
    n = len(frames)
    if n < 10 or release_idx >= n - 4:
        return {"tracked": False}

    h, w = frames[0].shape[:2]
    is_left = str(hand).lower() == "left"
    throw_wr_id = 15 if is_left else R_WRIST
    slide_ank_id = 28 if is_left else L_ANKLE

    rel_pose = poses[release_idx]
    trap = _detect_lane_trapezoid(frames[0], rel_pose, hand=hand)

    # Build static background median from 12 evenly spaced frames across the clip
    bg_idxs = np.linspace(0, n - 1, min(12, n)).astype(int)
    bg_stack = np.stack([frames[i] for i in bg_idxs], axis=0)
    bg_med = np.median(bg_stack, axis=0).astype(np.uint8)

    # Always seed at the foul line beside the throwing wrist so we catch the ball touching the wood!
    if rel_pose.detected and throw_wr_id in rel_pose.landmarks_px:
        seed_x = float(rel_pose.landmarks_px[throw_wr_id][0])
        sw = max(float(rel_pose.shoulder_width_px), 35.0)
    else:
        seed_x = 0.5 * (trap["left_foul"] + trap["right_foul"])
        sw = w * 0.14
    seed_y = float(trap["y_foul"])

    start_search = max(0, release_idx - int(round(fps * 0.25)))
    max_frames_post = min(n - 1, release_idx + int(round(fps * 3.4)))
    raw_pts: list[tuple[int, float, float, float]] = []  # (frame_idx, x, y, radius)
    cur_x, cur_y = seed_x, seed_y

    for fi in range(start_search, max_frames_post + 1):
        fr = frames[fi]
        diff = cv2.absdiff(fr, bg_med)
        diff_g = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(fr, cv2.COLOR_BGR2HSV)
        hsv_h, hsv_s, hsv_v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
        # Exclude maple-wood tan hues (H 10..30) & dark black pants (V <= 65) -> isolates green/blue/red/purple bowling balls!
        not_wood = (hsv_h < 10) | (hsv_h > 30)
        mask = np.where((hsv_v > 65) & not_wood & (hsv_s > 55) & (diff_g > 15), 255, 0).astype(np.uint8)

        # Restrict strictly to lane region [y_pins - 4 .. y_foul + 14]
        y_lo = max(0, int(trap["y_pins"] - 4))
        y_hi = min(h, int(trap["y_foul"] + 16))
        lane_mask = np.zeros_like(mask)
        poly = np.array([
            [int(trap["left_pins"] - 10), y_lo],
            [int(trap["right_pins"] + 10), y_lo],
            [int(trap["right_foul"] + 18), y_hi],
            [int(trap["left_foul"] - 18), y_hi],
        ], dtype=np.int32)
        cv2.fillPoly(lane_mask, [poly], 255)
        mask = cv2.bitwise_and(mask, lane_mask)

        # Zero out bowler's slide-leg/body column near foul line so shoes/pants never hijack ball track
        p = poses[fi]
        if p.detected and slide_ank_id in p.landmarks_px:
            sax = int(p.landmarks_px[slide_ank_id][0])
            if (fi - release_idx) <= int(fps * 0.65):
                if is_left:
                    mask[:, min(w, sax - 4) :] = 0
                else:
                    mask[:, : max(0, sax + 4)] = 0

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_cand = None
        best_score = -1e9
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            # Ignore tiny pin/banner specks early; allow smaller ball near pin deck
            min_area = 60.0 if len(raw_pts) < 4 else 22.0
            if area < min_area or area > (sw * sw * 0.85):
                continue
            perim = cv2.arcLength(cnt, True) + 1e-5
            circ = 4.0 * math.pi * area / (perim * perim)
            if circ < 0.32:
                continue
            (cx_b, cy_b), rad = cv2.minEnclosingCircle(cnt)
            if len(raw_pts) >= 2 and cy_b > cur_y + 20:
                continue
            dist = math.hypot(cx_b - cur_x, cy_b - cur_y)
            max_step = max(sw * 1.6, 120.0) if len(raw_pts) == 0 else max(sw * 1.1, 80.0)
            if dist > max_step:
                continue
            # Prefer vivid, compact, real ball-sized blobs (prevents tiny pin specks from hijacking track!)
            sat_val = float(hsv_s[int(np.clip(cy_b, 0, h - 1)), int(np.clip(cx_b, 0, w - 1))]) / 255.0
            size_bonus = min(2.0, math.log10(max(area, 10.0)) * 0.55)
            score = circ * 1.6 + sat_val * 2.2 + size_bonus - (dist / max_step) * 1.8
            if score > best_score:
                best_score = score
                best_cand = (float(cx_b), float(cy_b), float(rad))

        if best_cand is not None:
            cur_x, cur_y, rad = best_cand
            raw_pts.append((fi, cur_x, cur_y, rad))
            if len(raw_pts) >= 6 and cur_y <= trap["y_pins"] + 4:
                break

    if len(raw_pts) < 4:
        return {"tracked": False, "trapezoid": trap}

    # Fit smooth polynomial curve x(y) across tracked points for clean glowing curve!
    ys_np = np.array([p[2] for p in raw_pts], dtype=np.float64)
    xs_np = np.array([p[1] for p in raw_pts], dtype=np.float64)
    deg = 2 if len(raw_pts) >= 7 else 1
    try:
        coeffs = np.polyfit(ys_np, xs_np, deg)
        poly_fn = np.poly1d(coeffs)
    except Exception:
        poly_fn = lambda y_v: float(np.interp(y_v, ys_np[::-1], xs_np[::-1]))

    # Smooth curve samples from start of track to pin deck
    y_start = float(min(trap["y_foul"], ys_np.max()))
    y_end = float(max(trap["y_pins"], ys_np.min()))
    curve_ys = np.linspace(y_start, y_end, 28)
    curve_pts = [[round(float(poly_fn(yv)), 1), round(float(yv), 1)] for yv in curve_ys]

    # Measure board crossed at the arrows (15 ft) & entry board at the pins!
    x_at_arrows = float(poly_fn(trap["y_arrows"]))
    x_at_pins = float(poly_fn(y_end))
    arrow_board = round(_pixel_to_board(x_at_arrows, trap["y_arrows"], trap, hand=hand), 1)
    entry_board = round(_pixel_to_board(x_at_pins, y_end, trap, hand=hand), 1)
    hook_boards = round(entry_board - arrow_board, 1)

    # Also produce normalized lane-space points (board, dist_frac 0..1) for Three.js 3D ball path!
    path_3d = [
        {
            "board": round(_pixel_to_board(pt[0], pt[1], trap, hand=hand), 2),
            "z_frac": round(float(np.clip((trap["y_foul"] - pt[1]) / max(trap["y_foul"] - trap["y_pins"], 1.0), 0.0, 1.0)), 3),
        }
        for pt in curve_pts
    ]

    return {
        "tracked": True,
        "num_detections": len(raw_pts),
        "arrow_board": arrow_board,
        "arrow_label": _describe_arrow(arrow_board, hand=hand),
        "entry_board": entry_board,
        "hook_boards": hook_boards,
        "curve_px": curve_pts,
        "path_3d": path_3d,
        "trapezoid": {k: round(float(v), 1) for k, v in trap.items()},
        "raw_frames": [[int(p[0]), round(p[1], 1), round(p[2], 1)] for p in raw_pts],
    }


def draw_ball_trajectory_overlay(
    frame_bgr: np.ndarray,
    ball_info: dict,
    current_frame_idx: int,
) -> np.ndarray:
    """Draw lane arrow line + glowing neon ball trajectory curve progressively as the ball rolls!"""
    if not ball_info.get("tracked"):
        return frame_bgr
    out = frame_bgr.copy()
    trap = ball_info["trapezoid"]

    # Subtle target arrow line across the lane
    ya = int(round(trap["y_arrows"]))
    t_a = (trap["y_foul"] - trap["y_arrows"]) / max(trap["y_foul"] - trap["y_pins"], 1.0)
    la = int(round(trap["left_foul"] + t_a * (trap["left_pins"] - trap["left_foul"])))
    ra = int(round(trap["right_foul"] + t_a * (trap["right_pins"] - trap["right_foul"])))
    cv2.line(out, (la, ya), (ra, ya), (180, 220, 120), 1, cv2.LINE_AA)

    # Mark 3rd arrow (board 15) with a small emerald target diamond
    x_3rd = int(round(ra - ((15.0 - 1.0) / 38.0) * (ra - la)))
    cv2.circle(out, (x_3rd, ya), 5, (80, 220, 60), -1, cv2.LINE_AA)

    # Draw progressive glowing ball curve up to current frame's ball Y!
    raw = ball_info.get("raw_frames", [])
    if not raw:
        return out
    first_f = raw[0][0]
    if current_frame_idx < first_f:
        return out
    passed = [r for r in raw if r[0] <= current_frame_idx]
    cur_min_y = min(r[2] for r in passed) if passed else raw[0][2]

    pts = [pt for pt in ball_info["curve_px"] if pt[1] >= cur_min_y - 4]
    if len(pts) >= 2:
        arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
        # Outer glow + crisp bright core
        ov = out.copy()
        cv2.polylines(ov, [arr], False, (34, 211, 238), 7, cv2.LINE_AA)
        cv2.addWeighted(ov, 0.35, out, 0.65, 0, out)
        cv2.polylines(out, [arr], False, (80, 255, 180), 3, cv2.LINE_AA)
        # Current ball ring
        bx, by = int(pts[-1][0]), int(pts[-1][1])
        cv2.circle(out, (bx, by), 7, (34, 211, 238), 2, cv2.LINE_AA)

    return out
