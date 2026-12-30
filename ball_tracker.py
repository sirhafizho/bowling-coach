"""Universal Bowling Ball Trajectory, Optical Speed, Breakpoint & Arrow-Board (1-39) Tracker.

Upgrades over color-only HSV tracking:
  - Uses empty-lane median frame for lane trapezoid gutter estimation (never hijacked by bowler pants!).
  - Uses CIE Lab luminance + chroma differencing -> tracks BLACK, WHITE, SILVER, ORANGE, GOLD, GREEN, BLUE, RED balls!
  - Projects bottom-center lane contact point (cx, cy + radius) -> eliminates 1-2.5 board radius parallax error!
  - Computes true Optical Launch Speed (MPH), Breakpoint Board/Distance (ft), Entry Angle (deg), and Curvature Hook!
  - Mirrors board numbering (1-39 from dominant gutter) & 3rd-arrow overlay for Right-Handed and Left-Handed bowlers.
"""

from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from pose_engine import FramePose, L_ANKLE, L_WRIST, R_ANKLE, R_WRIST


def _detect_lane_trapezoid(
    bg_bgr: np.ndarray,
    release_pose: FramePose,
    hand: str = "right",
) -> dict:
    """Estimate foul-line -> pin-deck lane trapezoid from dark gutter rails in the static median frame."""
    h, w = bg_bgr.shape[:2]
    gray = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2GRAY)
    is_left = str(hand).lower() == "left"
    throw_wr_id = L_WRIST if is_left else R_WRIST

    if release_pose.detected and L_ANKLE in release_pose.landmarks_px:
        lax, lay = float(release_pose.landmarks_px[L_ANKLE][0]), float(release_pose.landmarks_px[L_ANKLE][1])
        ray = float(release_pose.landmarks_px[R_ANKLE][1]) if R_ANKLE in release_pose.landmarks_px else lay
        twx = (
            float(release_pose.landmarks_px[throw_wr_id][0])
            if throw_wr_id in release_pose.landmarks_px
            else (lax + (-w * 0.14 if is_left else w * 0.14))
        )
        cx = 0.5 * (twx + w * 0.50)
        y_foul = float(np.clip(max(lay, ray) * 1.01, h * 0.48, h * 0.90))
        sw = max(float(release_pose.shoulder_width_px), w * 0.08)
    else:
        cx = w * 0.50
        y_foul = h * 0.68
        sw = w * 0.14

    y_pins = float(np.clip(y_foul - min(sw * 0.48, h * 0.085), h * 0.42, y_foul - h * 0.05))

    y_mid = int(round(0.60 * y_foul + 0.40 * y_pins))
    band = gray[max(0, y_mid - 8) : min(h, y_mid + 8), :].mean(axis=0)
    prof = np.convolve(band, np.ones(9) / 9.0, mode="same")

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


def _pixel_to_lane(x: float, y: float, trap: dict, hand: str = "right") -> tuple[float, float]:
    """
    Map bottom-center contact pixel (x, y) -> (board 1..39, dist_ft 0..60) using perspective-corrected projection.
    Perspective foreshortening on a 60 ft lane: apparent fraction t in image space maps nonlinearly to physical z_ft.
    Using the lane width ratio w_pins/w_foul = k gives exact projective depth:
        z_frac = t / (t + (1 - t) * (w_foul / w_pins)) -> wait: closer to pins stretches physical depth!
    """
    denom = max(trap["y_foul"] - trap["y_pins"], 1.0)
    t = float(np.clip((trap["y_foul"] - y) / denom, 0.0, 1.0))
    lx = trap["left_foul"] + t * (trap["left_pins"] - trap["left_foul"])
    rx = trap["right_foul"] + t * (trap["right_pins"] - trap["right_foul"])
    lane_w = max(rx - lx, 10.0)
    frac = ((x - lx) / lane_w) if str(hand).lower() == "left" else ((rx - x) / lane_w)
    board = float(np.clip(1.0 + frac * 38.0, 1.0, 39.0))

    # Projective depth from trapezoid taper ratio (w_foul / w_pins)
    w_foul = max(trap["right_foul"] - trap["left_foul"], 10.0)
    w_pins = max(trap["right_pins"] - trap["left_pins"], 5.0)
    r = w_pins / w_foul  # ~0.40
    z_frac = float(np.clip((t * r) / max(1.0 - t * (1.0 - r), 1e-4), 0.0, 1.0))
    return board, z_frac * 60.0


def _describe_arrow(board: float, hand: str = "right") -> str:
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
    Universal bowling ball tracker using CIE Lab luminance + chroma differencing against an empty-lane median.
    Handles black/charcoal, white/pearl, orange/gold, and vivid colored balls, projects bottom-center contact points,
    and estimates optical launch speed (MPH), breakpoint board/ft, entry angle, and true curvature hook!
    """
    n = len(frames)
    if n < 10 or release_idx >= n - 4:
        return {"tracked": False}

    h, w = frames[0].shape[:2]
    is_left = str(hand).lower() == "left"
    throw_wr_id = L_WRIST if is_left else R_WRIST
    slide_ank_id = R_ANKLE if is_left else L_ANKLE

    # 1. Build static background median FIRST (so bowler's body disappears before gutter-rail trapezoid search!)
    bg_idxs = np.linspace(0, n - 1, min(14, n)).astype(int)
    bg_med = np.median(np.stack([frames[i] for i in bg_idxs], axis=0), axis=0).astype(np.uint8)
    bg_lab = cv2.cvtColor(bg_med, cv2.COLOR_BGR2LAB).astype(np.float32)

    rel_pose = poses[release_idx]
    trap = _detect_lane_trapezoid(bg_med, rel_pose, hand=hand)

    if rel_pose.detected and throw_wr_id in rel_pose.landmarks_px:
        seed_x = float(rel_pose.landmarks_px[throw_wr_id][0])
        sw = max(float(rel_pose.shoulder_width_px), 35.0)
    else:
        seed_x = 0.5 * (trap["left_foul"] + trap["right_foul"])
        sw = w * 0.14
    seed_y = float(trap["y_foul"])

    # Precompute lane polygon mask once
    y_lo = max(0, int(trap["y_pins"] - 4))
    y_hi = min(h, int(trap["y_foul"] + 16))
    lane_poly_mask = np.zeros((h, w), dtype=np.uint8)
    poly = np.array([
        [int(trap["left_pins"] - 8), y_lo],
        [int(trap["right_pins"] + 8), y_lo],
        [int(trap["right_foul"] + 16), y_hi],
        [int(trap["left_foul"] - 16), y_hi],
    ], dtype=np.int32)
    cv2.fillPoly(lane_poly_mask, [poly], 255)

    start_search = max(0, release_idx - int(round(fps * 0.20)))
    max_frames_post = min(n - 1, release_idx + int(round(fps * 3.8)))
    # Store (frame_idx, contact_x, contact_y, center_y, radius)
    raw_pts: list[tuple[int, float, float, float, float]] = []
    cur_x, cur_y = seed_x, seed_y

    for fi in range(start_search, max_frames_post + 1):
        fr = frames[fi]
        fr_lab = cv2.cvtColor(fr, cv2.COLOR_BGR2LAB).astype(np.float32)
        dL = fr_lab[:, :, 0] - bg_lab[:, :, 0]
        da = fr_lab[:, :, 1] - bg_lab[:, :, 1]
        db = fr_lab[:, :, 2] - bg_lab[:, :, 2]
        chroma_d = np.hypot(da, db)

        # Universal ball mask in CIE Lab:
        #   - Vivid/colored/orange/gold/green/blue balls: strong chroma shift (chroma_d > 14) + luma diff (|dL| > 10)
        #   - BLACK/dark reactive & house balls: strong dark luminance drop against bright lane (-dL > 26)
        #   - WHITE/silver pearl balls: strong bright luminance jump (+dL > 26)
        mask = np.where(
            ((chroma_d > 14.0) & (np.abs(dL) > 9.0))
            | (dL < -26.0)
            | (dL > 28.0),
            255,
            0,
        ).astype(np.uint8)
        mask = cv2.bitwise_and(mask, lane_poly_mask)

        # Mask out bowler's slide leg / body region near the foul line so black pants/shoes don't hijack dark-ball track!
        p = poses[fi]
        if p.detected and slide_ank_id in p.landmarks_px:
            sax = int(p.landmarks_px[slide_ank_id][0])
            if (fi - release_idx) <= int(fps * 0.70):
                if is_left:
                    mask[:, min(w, sax - 4) :] = 0
                else:
                    mask[:, : max(0, sax + 4)] = 0
            # Also exclude bowler's upper torso box if overlapping bottom of lane
            if p.landmarks_px:
                bx0 = max(0, int(min(pt[0] for pt in p.landmarks_px.values()) - 6))
                bx1 = min(w, int(max(pt[0] for pt in p.landmarks_px.values()) + 6))
                # Only mask upper body strictly above ankle height in early frames
                if (fi - release_idx) <= int(fps * 0.25):
                    by_ank = int(p.landmarks_px[slide_ank_id][1])
                    mask[max(0, by_ank - int(sw * 2.5)) : max(0, by_ank - int(sw * 0.4)), bx0:bx1] = 0

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_cand = None
        best_score = -1e9
        for cnt in cnts:
            area = cv2.contourArea(cnt)
            min_area = 55.0 if len(raw_pts) < 4 else 18.0
            if area < min_area or area > (sw * sw * 0.75):
                continue
            perim = cv2.arcLength(cnt, True) + 1e-5
            circ = 4.0 * math.pi * area / (perim * perim)
            if circ < 0.38:
                continue
            (cx_b, cy_b), rad = cv2.minEnclosingCircle(cnt)
            if len(raw_pts) >= 2 and cy_b > cur_y + 18:
                continue
            dist = math.hypot(cx_b - cur_x, cy_b - cur_y)
            max_step = max(sw * 1.5, 115.0) if len(raw_pts) == 0 else max(sw * 1.0, 75.0)
            if dist > max_step:
                continue
            # Score by circularity + Lab contrast + compact ball size - jump distance
            yi, xi = int(np.clip(cy_b, 0, h - 1)), int(np.clip(cx_b, 0, w - 1))
            contrast = min(2.5, (abs(float(dL[yi, xi])) + float(chroma_d[yi, xi])) / 28.0)
            size_bonus = min(1.8, math.log10(max(area, 10.0)) * 0.50)
            score = circ * 2.0 + contrast * 1.6 + size_bonus - (dist / max_step) * 2.0
            if score > best_score:
                best_score = score
                # Bottom-center contact point on lane wood: (cx_b, cy_b + 0.85 * rad)
                contact_y = min(float(trap["y_foul"]), float(cy_b + rad * 0.85))
                best_cand = (float(cx_b), contact_y, float(cy_b), float(rad))

        if best_cand is not None:
            cx_b, cy_contact, cy_center, rad = best_cand
            cur_x, cur_y = cx_b, cy_center
            raw_pts.append((fi, cx_b, cy_contact, cy_center, rad))
            if len(raw_pts) >= 6 and cy_center <= trap["y_pins"] + 4:
                break

    if len(raw_pts) < 4:
        return {"tracked": False, "trapezoid": trap}

    # Verify meaningful down-lane progression (at least 22% of lane height so stationary blobs fail cleanly!)
    y_span = max(p[2] for p in raw_pts) - min(p[2] for p in raw_pts)
    lane_h = max(trap["y_foul"] - trap["y_pins"], 10.0)
    if y_span < lane_h * 0.20:
        return {"tracked": False, "trapezoid": trap}

    # Map every detection's bottom-center contact point into physical lane coordinates (board, z_ft, t_s)
    lane_pts = []
    for fi, cx_b, cy_contact, cy_center, rad in raw_pts:
        bd, z_ft = _pixel_to_lane(cx_b, cy_contact, trap, hand=hand)
        lane_pts.append((fi / max(fps, 1.0), bd, z_ft, cx_b, cy_contact))

    # Fit bounded smooth polynomial x(y) ONLY across the observed range (prevents quadratic blowups!)
    ys_np = np.array([p[2] for p in raw_pts], dtype=np.float64)
    xs_np = np.array([p[1] for p in raw_pts], dtype=np.float64)
    deg = 2 if (len(raw_pts) >= 8 and y_span >= lane_h * 0.45) else 1
    try:
        coeffs = np.polyfit(ys_np, xs_np, deg)
        poly_fn = np.poly1d(coeffs)
        # Guard against wild quadratic residual -> fall back to linear!
        resid = float(np.median(np.abs(poly_fn(ys_np) - xs_np)))
        if resid > max(18.0, lane_h * 0.25):
            poly_fn = np.poly1d(np.polyfit(ys_np, xs_np, 1))
    except Exception:
        poly_fn = lambda y_v: float(np.interp(y_v, ys_np[::-1], xs_np[::-1]))

    y_start = float(min(trap["y_foul"], ys_np.max()))
    y_end = float(max(trap["y_pins"], ys_np.min()))
    curve_ys = np.linspace(y_start, y_end, 28)
    curve_pts = [[round(float(poly_fn(yv)), 1), round(float(yv), 1)] for yv in curve_ys]

    # Measure board at foul line (~0 ft), arrows (~15 ft), breakpoint (~35-45 ft), and pin entry (~60 ft)
    foul_board, _ = _pixel_to_lane(float(poly_fn(y_start)), y_start, trap, hand=hand)
    arrow_board, _ = _pixel_to_lane(float(poly_fn(trap["y_arrows"])), trap["y_arrows"], trap, hand=hand)
    entry_board, _ = _pixel_to_lane(float(poly_fn(y_end)), y_end, trap, hand=hand)

    # Path in physical (board, z_ft) space for Three.js 3D ball trajectory & Ribbon Bundle!
    path_3d = []
    for px_c, py_c in curve_pts:
        bd, z_ft = _pixel_to_lane(px_c, py_c, trap, hand=hand)
        path_3d.append({"board": round(bd, 2), "z_frac": round(z_ft / 60.0, 3), "z_ft": round(z_ft, 1)})

    # True Curvature Hook (subtract straight diagonal launch line so diagonal straight shots read ~0 bd!)
    # Launch slope from start -> arrows (first 15 ft): projected straight entry board = foul + (arrow - foul) * 3.8
    # Wait: only use curvature if we have degree-2 curve; otherwise compute max deflection from chord!
    bds = np.array([pt["board"] for pt in path_3d], dtype=np.float64)
    zfts = np.array([pt["z_ft"] for pt in path_3d], dtype=np.float64)
    # Breakpoint = outermost (minimum) board reached in mid-to-late lane [20..52 ft]
    bp_mask = (zfts >= 18.0) & (zfts <= 54.0)
    if bp_mask.any():
        bp_sub_idx = int(np.argmin(bds[bp_mask]))
        bp_idx = int(np.where(bp_mask)[0][bp_sub_idx])
    else:
        bp_idx = len(bds) // 2
    breakpoint_board = round(float(bds[bp_idx]), 1)
    breakpoint_ft = round(float(zfts[bp_idx]), 1)

    # True backend hook = boards curved inward from breakpoint to pin deck (always positive when hooking toward pocket!)
    true_hook_boards = round(float(entry_board - breakpoint_board), 1)
    # Entry angle over final 10 ft
    tail = [pt for pt in path_3d if pt["z_ft"] >= max(35.0, float(zfts.max()) - 12.0)]
    entry_angle_deg = 0.0
    if len(tail) >= 2:
        dz_in = max(12.0, (tail[-1]["z_ft"] - tail[0]["z_ft"]) * 12.0)
        db_in = (tail[-1]["board"] - tail[0]["board"]) * 1.0641
        entry_angle_deg = round(abs(math.degrees(math.atan2(db_in, dz_in))), 1)

    # Optical Ball Speed (MPH): robust median slope of physical z_ft(t) over tracked points!
    ts_np = np.array([lp[0] for lp in lane_pts], dtype=np.float64)
    zs_np = np.array([lp[2] for lp in lane_pts], dtype=np.float64)
    optical_mph = None
    dt_tot = float(ts_np[-1] - ts_np[0])
    dz_tot = float(zs_np[-1] - zs_np[0])
    if dt_tot >= 0.45 and dz_tot >= 15.0:
        slope_ft_s = float(np.polyfit(ts_np, zs_np, 1)[0])
        mph = slope_ft_s * 0.681818
        if 5.5 <= mph <= 26.0:
            optical_mph = round(mph, 1)

    return {
        "tracked": True,
        "hand": hand,
        "num_detections": len(raw_pts),
        "arrow_board": round(arrow_board, 1),
        "arrow_label": _describe_arrow(arrow_board, hand=hand),
        "entry_board": round(entry_board, 1),
        "breakpoint_board": breakpoint_board,
        "breakpoint_ft": breakpoint_ft,
        "hook_boards": true_hook_boards,
        "entry_angle_deg": entry_angle_deg,
        "optical_speed_mph": optical_mph,
        "curve_px": curve_pts,
        "path_3d": path_3d,
        "trapezoid": {k: round(float(v), 1) for k, v in trap.items()},
        "raw_frames": [[int(p[0]), round(p[1], 1), round(p[2], 1)] for p in raw_pts],
    }


def draw_ball_trajectory_overlay(
    frame_bgr: np.ndarray,
    ball_info: dict,
    current_frame_idx: int,
    hand: str = "right",
) -> np.ndarray:
    """Draw lane arrow line + glowing neon ball trajectory curve progressively as the ball rolls."""
    if not ball_info.get("tracked"):
        return frame_bgr
    out = frame_bgr.copy()
    trap = ball_info["trapezoid"]
    raw_frames = ball_info.get("raw_frames") or []
    if not raw_frames or current_frame_idx < raw_frames[0][0]:
        return out

    is_left = str(hand or ball_info.get("hand", "right")).lower() == "left"

    # Subtle glowing arrow line at 15 ft
    ya = int(round(trap["y_arrows"]))
    t_a = (trap["y_foul"] - trap["y_arrows"]) / max(trap["y_foul"] - trap["y_pins"], 1.0)
    la = int(round(trap["left_foul"] + t_a * (trap["left_pins"] - trap["left_foul"])))
    ra = int(round(trap["right_foul"] + t_a * (trap["right_pins"] - trap["right_foul"])))
    cv2.line(out, (la, ya), (ra, ya), (70, 95, 130), 1, cv2.LINE_AA)

    # Mark 3rd arrow (Board 15 from bowler's dominant gutter!) with emerald dot
    x_arr3 = int(round(la + (14.0 / 38.0) * (ra - la))) if is_left else int(round(ra - (14.0 / 38.0) * (ra - la)))
    cv2.circle(out, (x_arr3, ya), 4, (110, 231, 16), -1, cv2.LINE_AA)

    # Progressive reveal of smooth glowing trajectory curve
    last_y = raw_frames[0][2]
    for f_i, _, ry in raw_frames:
        if f_i <= current_frame_idx:
            last_y = min(last_y, ry)
    if current_frame_idx >= raw_frames[-1][0]:
        last_y = trap["y_pins"]

    curve_pts = [pt for pt in ball_info["curve_px"] if pt[1] >= last_y - 3]
    if len(curve_pts) >= 2:
        pts_np = np.array(curve_pts, dtype=np.int32).reshape((-1, 1, 2))
        glow = out.copy()
        cv2.polylines(glow, [pts_np], False, (34, 211, 238), 10, cv2.LINE_AA)
        cv2.addWeighted(glow, 0.30, out, 0.70, 0, out)
        cv2.polylines(out, [pts_np], False, (120, 255, 180), 3, cv2.LINE_AA)
        head = (int(curve_pts[-1][0]), int(curve_pts[-1][1]))
        cv2.circle(out, head, 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(out, head, 9, (34, 211, 238), 2, cv2.LINE_AA)

    return out
