"""Active-Lane OpenCV Pin-Deck Auto-Locator, Before/After Counter & Spare-Leave Detector."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw

from pose_engine import FramePose
from visualizer import _load_font


def _bowler_mask_for_frame(shape_hw: tuple[int, int], pose: FramePose) -> np.ndarray:
    """Binary mask (255 = unobstructed, 0 = covered by bowler body/legs)."""
    h, w = shape_hw
    free = np.full((h, w), 255, dtype=np.uint8)
    if not pose.detected or not pose.landmarks_px:
        return free
    xs = [pt[0] for pt in pose.landmarks_px.values()]
    ys = [pt[1] for pt in pose.landmarks_px.values()]
    pad = max(12.0, pose.shoulder_width_px * 0.25)
    x0 = max(0, int(min(xs) - pad))
    x1 = min(w, int(max(xs) + pad))
    y0 = max(0, int(min(ys) - pad))
    y1 = min(h, int(max(ys) + pad))
    free[y0:y1, x0:x1] = 0
    return free


def _white_pin_mask(roi_bgr: np.ndarray) -> np.ndarray:
    """Bright white standing pin pixels inside a dark pinsetter pit."""
    if roi_bgr.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    # Pins are bright low-saturation white (V > 175, S < 70)
    m = np.where((hsv[:, :, 2] > 175) & (hsv[:, :, 1] < 70), 255, 0).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def _stripe_transitions(white_bin: np.ndarray) -> int:
    """Count horizontal dark->white->dark vertical pin-stripe transitions (real pin rack >= 3; shoe/wall == 1)."""
    col_has_pin = white_bin.mean(axis=0) > 0.25
    transitions = 0
    in_w = False
    for v in col_has_pin:
        if v and not in_w:
            transitions += 1
            in_w = True
        elif not v:
            in_w = False
    return transitions


def _locate_active_pin_pit(
    before_fr: np.ndarray,
    after_fr: np.ndarray,
    trapezoid: dict,
    free_before: np.ndarray,
    free_after: np.ndarray,
    ball_entry_x: Optional[float] = None,
) -> Optional[tuple[int, int, int, int]]:
    """
    Locate the SINGLE active bowling lane's dark pinsetter pit (x0, y0, x1, y1).
    Strict optical signature that NEVER confuses shoes, pants, or neon signs with pins:
      1) Strictly ABOVE the foul line (never down at ankle/shoe level!)
      2) Unobstructed by bowler pose in BEFORE & AFTER
      3) >= 3 distinct alternating vertical white-pin columns inside a dark pit ceiling (V < 95)
      4) Strong BEFORE->AFTER pin-fall change (picks the bowler's active lane, NOT neighbor lanes!).
    """
    h, w = before_fr.shape[:2]
    yp = float(trapezoid["y_pins"])
    yf = float(trapezoid["y_foul"])
    cx_lane = float(ball_entry_x) if ball_entry_x is not None else 0.5 * (trapezoid["left_pins"] + trapezoid["right_pins"])

    # Strictly above the foul line (horizon band where pin decks live!)
    sy0 = max(int(h * 0.25), int(yp - h * 0.12))
    sy1 = min(int(yf - h * 0.03), int(yp + h * 0.08))
    sx0 = max(0, int(w * 0.12))
    sx1 = min(w, int(w * 0.88))
    if (sy1 - sy0) < 22 or (sx1 - sx0) < 60:
        return None

    b_sub = before_fr[sy0:sy1, sx0:sx1]
    a_sub = after_fr[sy0:sy1, sx0:sx1]
    fb_sub = (free_before[sy0:sy1, sx0:sx1] > 0).astype(np.float32)
    fa_sub = (free_after[sy0:sy1, sx0:sx1] > 0).astype(np.float32)
    hsv_b = cv2.cvtColor(b_sub, cv2.COLOR_BGR2HSV)
    hsv_a = cv2.cvtColor(a_sub, cv2.COLOR_BGR2HSV)

    dark_b = ((hsv_b[:, :, 2] < 95) & (hsv_b[:, :, 1] < 120)).astype(np.float32)
    dark_a = ((hsv_a[:, :, 2] < 95) & (hsv_a[:, :, 1] < 120)).astype(np.float32)
    white_b = ((hsv_b[:, :, 2] > 175) & (hsv_b[:, :, 1] < 70)).astype(np.float32)
    white_a = ((hsv_a[:, :, 2] > 175) & (hsv_a[:, :, 1] < 70)).astype(np.float32)

    pin_fell = np.clip(white_b - white_a, 0.0, 1.0)
    pit_both = np.maximum(dark_b, dark_a)

    # Single-lane pin-deck aspect ratio in behind-the-bowler perspective
    box_w = max(56, min(int(w * 0.24), int((trapezoid["right_pins"] - trapezoid["left_pins"]) * 0.85)))
    box_h = max(18, min(int(h * 0.055), int(box_w * 0.30)))
    sh, sw_b = b_sub.shape[:2]
    if box_h >= sh or box_w >= sw_b:
        return None

    best_score = -1e9
    best_box = None
    for y in range(0, sh - box_h, 3):
        for x in range(0, sw_b - box_w, 4):
            # Must be mostly unobstructed by the bowler's body in BEFORE & AFTER!
            if float(fb_sub[y : y + box_h, x : x + box_w].mean()) < 0.65:
                continue
            if float(fa_sub[y : y + box_h, x : x + box_w].mean()) < 0.65:
                continue
            wb_patch = white_b[y : y + box_h, x : x + box_w]
            w_b = float(wb_patch.mean())
            d_top = float(pit_both[y : y + max(4, box_h // 2), x : x + box_w].mean())
            if d_top < 0.20 or w_b < 0.09 or w_b > 0.65:
                continue
            # Reject single solid white blobs (shoes, banners, signs): require >= 3 distinct vertical pin stripes!
            stripes = _stripe_transitions(wb_patch)
            if stripes < 3:
                continue
            fell = float(pin_fell[y : y + box_h, x : x + box_w].mean())
            bx_c = sx0 + x + box_w * 0.5
            x_pen = abs(bx_c - cx_lane) / max(w * 0.35, 1.0)
            score = fell * 7.5 + min(stripes, 7) * 0.55 + d_top * 2.0 + min(w_b, 0.38) * 1.4 - x_pen * 1.5
            if score > best_score:
                best_score = score
                best_box = (sx0 + x, sy0 + y, sx0 + x + box_w, sy0 + y + box_h)

    return best_box


def _count_standing_pins(roi_bgr: np.ndarray) -> tuple[int, list[float]]:
    """
    Estimate standing white pins (0..10) & normalized horizontal positions inside a SINGLE-lane dark pit ROI.
    Ignores bottom 15% of ROI so shiny maple wood reflections never count as pins.
    """
    h, w = roi_bgr.shape[:2]
    if h < 8 or w < 16:
        return 0, []
    # Crop out bottom reflection strip & extreme left/right lane-wall pillars
    crop = roi_bgr[int(h * 0.08) : int(h * 0.86), int(w * 0.06) : int(w * 0.94)]
    if crop.size == 0:
        return 0, []
    ch, cw = crop.shape[:2]
    wm = _white_pin_mask(crop)
    white_frac = float((wm > 0).mean())

    # Vertical column projection: standing pins are tall white vertical stripes (>30% of pit height)
    col_proj = (wm > 0).mean(axis=0)
    active = col_proj > 0.28

    xs_norm: list[float] = []
    in_seg = False
    seg_s = 0
    for x in range(cw):
        if active[x] and not in_seg:
            in_seg = True
            seg_s = x
        elif (not active[x] or x == cw - 1) and in_seg:
            seg_e = x if not active[x] else x + 1
            if (seg_e - seg_s) >= max(2, int(cw * 0.025)):
                xs_norm.append(((seg_s + seg_e) * 0.5) / cw)
            in_seg = False

    if white_frac < 0.025 or not xs_norm:
        return 0, []

    # Full 10-pin rack fills ~32-46% of single-lane pit crop with white pixels
    est = int(round(np.clip(white_frac / 0.038, 1, 10)))
    est = max(est, min(10, len(xs_norm)))
    return int(np.clip(est, 0, 10)), xs_norm


def _unobstructed_composite(
    frames: list[np.ndarray],
    poses: list[FramePose],
    indices: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """
    Build a bowler-removed composite frame by taking per-pixel median ONLY over frames
    where the bowler's pose box does not cover that pixel!
    Returns (composite_bgr, ever_unobstructed_mask_255).
    """
    h, w = frames[0].shape[:2]
    stack = np.stack([frames[i] for i in indices], axis=0).astype(np.float32)  # (K, H, W, 3)
    masks = np.stack([_bowler_mask_for_frame((h, w), poses[i]) > 0 for i in indices], axis=0)  # (K, H, W)
    ever_free = masks.any(axis=0)

    # Mask out bowler pixels as NaN, take median across unobstructed frames
    masked = np.where(masks[:, :, :, None], stack, np.nan)
    with np.errstate(all="ignore"):
        comp = np.nanmedian(masked, axis=0)
    fallback = np.median(stack, axis=0)
    comp = np.where(np.isnan(comp), fallback, comp).astype(np.uint8)
    return comp, (ever_free.astype(np.uint8) * 255)


def analyze_pin_fall(
    frames: list[np.ndarray],
    poses: list[FramePose],
    release_idx: int,
    fps: float,
    trapezoid: Optional[dict],
    out_png: Optional[Path] = None,
    ball_entry_x: Optional[float] = None,
) -> dict:
    """
    Auto-locate the single active lane's pinsetter pit, build bowler-removed BEFORE & settled AFTER views,
    count pins knocked down, classify remaining leave side, and generate a crisp zoomed PNG.
    """
    n = len(frames)
    if n < 15 or not trapezoid:
        return {"counted": False, "reason": "Insufficient frames or lane trapezoid"}

    h, w = frames[0].shape[:2]
    after_lo = min(n - 1, release_idx + int(round(fps * 2.0)))
    if after_lo >= n - 2:
        return {"counted": False, "reason": "Clip ends before ball reaches pins"}

    # Sample up to 10 BEFORE frames (from start through release + 0.3s) & 10 AFTER frames
    b_end = min(n, max(8, release_idx + int(fps * 0.3)))
    b_indices = sorted(set(np.linspace(0, b_end - 1, min(10, b_end)).astype(int).tolist()))
    a_indices = sorted(set(np.linspace(after_lo, n - 1, min(10, n - after_lo)).astype(int).tolist()))

    before_med, free_b = _unobstructed_composite(frames, poses, b_indices)
    after_med, free_a = _unobstructed_composite(frames, poses, a_indices)

    box = _locate_active_pin_pit(before_med, after_med, trapezoid, free_b, free_a, ball_entry_x=ball_entry_x)
    if box is None:
        return {
            "counted": False,
            "reason": "Pin deck blocked by bowler or out of view — shift tripod slightly right next session!",
        }

    x0, y0, x1, y1 = box
    box_area = max(1, (x1 - x0) * (y1 - y0))

    def _free_frac(fi: int) -> float:
        m = _bowler_mask_for_frame((h, w), poses[fi])
        return float((m[y0:y1, x0:x1] > 0).sum()) / box_area

    # Pick clearest unobstructed BEFORE frame (fallback to bowler-removed composite!)
    pre_free = [fi for fi in range(0, b_end) if _free_frac(fi) > 0.85]
    if pre_free:
        best_b_fi = max(pre_free, key=lambda fi: _count_standing_pins(frames[fi][y0:y1, x0:x1])[0])
        roi_b = frames[best_b_fi][y0:y1, x0:x1]
    else:
        roi_b = before_med[y0:y1, x0:x1]

    # Pick clearest settled AFTER frame (unobstructed post-impact frame, rejecting close-up dark pants!)
    def _is_dark_pants(roi: np.ndarray) -> bool:
        if roi.size == 0:
            return True
        v = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)[:, :, 2]
        return float((v < 45).mean()) > 0.72

    post_free = [fi for fi in range(after_lo, n) if _free_frac(fi) > 0.85 and not _is_dark_pants(frames[fi][y0:y1, x0:x1])]
    if post_free:
        mid_post = post_free[len(post_free) // 3 :] if len(post_free) >= 3 else post_free
        best_a_fi = min(mid_post, key=lambda fi: _count_standing_pins(frames[fi][y0:y1, x0:x1])[0])
        roi_a = frames[best_a_fi][y0:y1, x0:x1]
    elif not _is_dark_pants(after_med[y0:y1, x0:x1]):
        roi_a = after_med[y0:y1, x0:x1]
    else:
        return {
            "counted": False,
            "reason": "Bowler walked in front of pin deck right after release — shift tripod slightly right next session!",
        }

    pins_before, _ = _count_standing_pins(roi_b)
    pins_after, xs_a = _count_standing_pins(roi_a)

    # Also compute pixel-level white-pin survival ratio inside the pit (catches strikes cleanly!)
    ch0, ch1 = int((y1 - y0) * 0.08), int((y1 - y0) * 0.86)
    cw0, cw1 = int((x1 - x0) * 0.06), int((x1 - x0) * 0.94)
    wb = _white_pin_mask(roi_b[ch0:ch1, cw0:cw1]) > 0
    wa = _white_pin_mask(roi_a[ch0:ch1, cw0:cw1]) > 0
    if wb.sum() > 20:
        survived = float((wb & wa).sum()) / float(wb.sum())
        if survived < 0.14:
            pins_after = 0
            xs_a = []
        else:
            pins_after = min(pins_after, int(round(pins_before * survived)))

    if pins_before == 0:
        pins_before = 10
    pins_after = int(np.clip(pins_after, 0, pins_before))
    knocked = max(0, pins_before - pins_after)

    if pins_before >= 8 and pins_after == 0:
        result_label = "STRIKE! (X)"
        spare_tip = "Clean strike — lock in this exact tempo & target arrow!"
        leave_side = "NONE"
    elif pins_before < 8 and pins_after == 0:
        result_label = "SPARE! (/)"
        spare_tip = "Clutch spare pickup!"
        leave_side = "NONE"
    else:
        result_label = f"{knocked} DOWN ({pins_after} left)"
        if xs_a:
            mean_x = float(np.mean(xs_a))
            if mean_x < 0.38:
                leave_side = "LEFT SIDE"
                spare_tip = "Pin(s) left on LEFT → move feet 4–5 boards RIGHT, roll across middle arrow!"
            elif mean_x > 0.62:
                leave_side = "RIGHT SIDE"
                spare_tip = "Pin(s) left on RIGHT → move feet 4–5 boards LEFT, roll across middle arrow!"
            else:
                leave_side = "CENTER"
                spare_tip = "Pin(s) left in CENTER → stay on middle dot and roll straight over 4th arrow!"
        else:
            leave_side = "UNKNOWN"
            spare_tip = "Aim straight across the middle arrow for the spare."

    # Render crisp side-by-side BEFORE vs AFTER Single-Lane Pin-Deck Zoom PNG
    if out_png is not None:
        tw, th = 320, 128
        pad = 12
        img_b = Image.fromarray(cv2.cvtColor(cv2.resize(roi_b, (tw, th), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB))
        img_a = Image.fromarray(cv2.cvtColor(cv2.resize(roi_a, (tw, th), interpolation=cv2.INTER_CUBIC), cv2.COLOR_BGR2RGB))
        canvas = Image.new("RGB", (tw * 2 + pad * 3, th + 64), (13, 18, 28))
        dr = ImageDraw.Draw(canvas)
        f_h = _load_font(15, True)
        f_s = _load_font(12, True)
        dr.text((pad, 10), f"ACTIVE LANE PIN DECK  •  {result_label}", fill=(34, 211, 238), font=f_h)
        dr.text((pad, 34), f"BEFORE (~{pins_before} pins)", fill=(148, 163, 184), font=f_s)
        after_col = (34, 197, 94) if pins_after == 0 else (245, 158, 11)
        dr.text((tw + pad * 2, 34), f"AFTER (~{pins_after} left • {leave_side})", fill=after_col, font=f_s)
        canvas.paste(img_b, (pad, 52))
        canvas.paste(img_a, (tw + pad * 2, 52))
        dr.rectangle([(pad, 52), (pad + tw, 52 + th)], outline=(48, 58, 74), width=1)
        dr.rectangle([(tw + pad * 2, 52), (tw * 2 + pad * 2, 52 + th)], outline=after_col, width=2)
        canvas.save(str(out_png), quality=92)

    return {
        "counted": True,
        "pins_before": pins_before,
        "pins_after": pins_after,
        "pins_knocked": knocked,
        "result_label": result_label,
        "leave_side": leave_side,
        "spare_tip": spare_tip,
        "pit_box": [x0, y0, x1, y1],
    }
