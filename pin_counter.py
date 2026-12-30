"""Active-Lane OpenCV Pin-Deck Auto-Locator, Sweep-Bar-Safe Counter & Style-Aware Spare-Leave Detector."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw

from coaching_analytics import compute_spare_plan
from pose_engine import FramePose
from visualizer import _load_font


def _bowler_mask_for_frame(shape_hw: tuple[int, int], pose: FramePose, frame_bgr: Optional[np.ndarray] = None) -> np.ndarray:
    """Binary mask (255 = unobstructed, 0 = covered by bowler body/legs or close-up dark lens block)."""
    h, w = shape_hw
    free = np.full((h, w), 255, dtype=np.uint8)
    if not pose.detected or not pose.landmarks_px:
        # Guard against undetected bowler standing right in front of the lens (huge dark pants blob!)
        if frame_bgr is not None:
            v = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)[:, :, 2]
            if float((v < 45).mean()) > 0.45:
                return np.zeros((h, w), dtype=np.uint8)
        return free
    xs = [pt[0] for pt in pose.landmarks_px.values()]
    ys = [pt[1] for pt in pose.landmarks_px.values()]
    pad = max(14.0, pose.shoulder_width_px * 0.28)
    x0 = max(0, int(min(xs) - pad))
    x1 = min(w, int(max(xs) + pad))
    y0 = max(0, int(min(ys) - pad))
    y1 = min(h, int(max(ys) + pad))
    free[y0:y1, x0:x1] = 0
    return free


def _white_pin_mask(roi_bgr: np.ndarray) -> np.ndarray:
    """Bright white standing pin pixels inside a dark pinsetter pit (adapts to warm/dim alley lighting!)."""
    if roi_bgr.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    s = hsv[:, :, 1]
    # Adaptive brightness threshold handles both bright alleys and warm/cosmic lighting
    v_thr = max(140.0, min(180.0, float(np.percentile(v, 78))))
    m = np.where((v > v_thr) & (s < 85), 255, 0).astype(np.uint8)
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def _stripe_transitions(white_bin: np.ndarray) -> int:
    col_has_pin = white_bin.mean(axis=0) > 0.22
    transitions = 0
    in_w = False
    for v in col_has_pin:
        if v and not in_w:
            transitions += 1
            in_w = True
        elif not v:
            in_w = False
    return transitions


def _is_sweep_bar_or_dark_pants(roi_bgr: np.ndarray) -> bool:
    """Detect when dark bowler pants OR the black/grey pinsetter sweep rake covers the pin deck."""
    if roi_bgr.size == 0:
        return True
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2]
    # Close-up black pants fill >70% of ROI with very dark pixels
    if float((v < 45).mean()) > 0.68:
        return True
    # Pinsetter sweep bar drops as a uniform horizontal dark/grey bar across the middle/bottom of the pit
    h = v.shape[0]
    bot_band = v[int(h * 0.45) : int(h * 0.88), :]
    if bot_band.size > 0 and float(bot_band.std()) < 16.0 and float(bot_band.mean()) < 95.0:
        return True
    return False


def _locate_active_pin_pit(
    before_fr: np.ndarray,
    after_fr: np.ndarray,
    trapezoid: dict,
    free_before: np.ndarray,
    free_after: np.ndarray,
    ball_entry_x: Optional[float] = None,
) -> Optional[tuple[int, int, int, int]]:
    """
    Locate ONLY the bowler's active single-lane dark pinsetter pit (x0, y0, x1, y1).
    Tightly constrained horizontally around the active lane trapezoid / ball entry so neighbor-lane strikes
    NEVER hijack a gutter ball, while still supporting 1-2 pin spare setups!
    """
    h, w = before_fr.shape[:2]
    yp = float(trapezoid["y_pins"])
    yf = float(trapezoid["y_foul"])
    lane_w = max(48.0, float(trapezoid["right_pins"] - trapezoid["left_pins"]))
    cx_trap = 0.5 * (trapezoid["left_pins"] + trapezoid["right_pins"])
    cx_lane = cx_trap if ball_entry_x is None else (0.75 * cx_trap + 0.25 * float(ball_entry_x))

    sy0 = max(int(h * 0.25), int(yp - h * 0.12))
    sy1 = min(int(yf - h * 0.03), int(yp + h * 0.07))
    sx0 = max(0, int(cx_lane - lane_w * 1.25))
    sx1 = min(w, int(cx_lane + lane_w * 1.25))
    if (sy1 - sy0) < 22 or (sx1 - sx0) < 50:
        return None

    b_sub = before_fr[sy0:sy1, sx0:sx1]
    a_sub = after_fr[sy0:sy1, sx0:sx1]
    fb_sub = (free_before[sy0:sy1, sx0:sx1] > 0).astype(np.float32)
    fa_sub = (free_after[sy0:sy1, sx0:sx1] > 0).astype(np.float32)
    hsv_b = cv2.cvtColor(b_sub, cv2.COLOR_BGR2HSV)
    hsv_a = cv2.cvtColor(a_sub, cv2.COLOR_BGR2HSV)

    dark_b = ((hsv_b[:, :, 2] < 95) & (hsv_b[:, :, 1] < 120)).astype(np.float32)
    dark_a = ((hsv_a[:, :, 2] < 95) & (hsv_a[:, :, 1] < 120)).astype(np.float32)
    white_b = ((hsv_b[:, :, 2] > 160) & (hsv_b[:, :, 1] < 80)).astype(np.float32)
    white_a = ((hsv_a[:, :, 2] > 160) & (hsv_a[:, :, 1] < 80)).astype(np.float32)

    pin_fell = np.clip(white_b - white_a, 0.0, 1.0)
    pit_both = np.maximum(dark_b, dark_a)

    box_w = max(52, min(int(w * 0.24), int(lane_w * 0.90)))
    box_h = max(18, min(int(h * 0.055), int(box_w * 0.30)))
    sh, sw_b = b_sub.shape[:2]
    if box_h >= sh or box_w >= sw_b:
        return None

    best_score = -1e9
    best_box = None
    for y in range(0, sh - box_h, 3):
        for x in range(0, sw_b - box_w, 4):
            if float(fb_sub[y : y + box_h, x : x + box_w].mean()) < 0.65:
                continue
            if float(fa_sub[y : y + box_h, x : x + box_w].mean()) < 0.65:
                continue
            wb_patch = white_b[y : y + box_h, x : x + box_w]
            w_b = float(wb_patch.mean())
            d_top = float(pit_both[y : y + max(4, box_h // 2), x : x + box_w].mean())
            # Real pinsetter pits are monochrome (dark pit + white pins -> low saturation); reject neon wall murals!
            if float(hsv_b[y : y + box_h, x : x + box_w, 1].mean()) > 72.0:
                continue
            if d_top < 0.22 or w_b < 0.025 or w_b > 0.65:
                continue
            stripes = _stripe_transitions(wb_patch)
            # Reject solid white walls (stripes <= 1 with huge white area w_b > 0.18!);
            # Allow true 1-pin spare (stripes == 1 & thin white pin w_b <= 0.14 & dark pit d_top >= 0.45)!
            if stripes < 1:
                continue
            if stripes == 1 and (w_b > 0.14 or d_top < 0.45):
                continue
            if stripes == 2 and (w_b > 0.28 or d_top < 0.35):
                continue
            fell = float(pin_fell[y : y + box_h, x : x + box_w].mean())
            bx_c = sx0 + x + box_w * 0.5
            x_pen = abs(bx_c - cx_lane) / max(lane_w, 30.0)
            score = fell * 6.0 + min(stripes, 7) * 0.50 + d_top * 2.4 + min(w_b, 0.38) * 1.4 - x_pen * 3.0
            if score > best_score:
                best_score = score
                best_box = (sx0 + x, sy0 + y, sx0 + x + box_w, sy0 + y + box_h)

    return best_box


def _count_standing_pins(roi_bgr: np.ndarray) -> tuple[int, list[float]]:
    h, w = roi_bgr.shape[:2]
    if h < 8 or w < 16:
        return 0, []
    crop = roi_bgr[int(h * 0.08) : int(h * 0.86), int(w * 0.06) : int(w * 0.94)]
    if crop.size == 0:
        return 0, []
    ch, cw = crop.shape[:2]
    wm = _white_pin_mask(crop)
    white_frac = float((wm > 0).mean())

    col_proj = (wm > 0).mean(axis=0)
    active = col_proj > 0.26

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

    if white_frac < 0.022 or not xs_norm:
        return 0, []

    est = int(round(np.clip(white_frac / 0.038, 1, 10)))
    est = max(est, min(10, len(xs_norm)))
    return int(np.clip(est, 0, 10)), xs_norm


def _unobstructed_composite(
    frames: list[np.ndarray],
    poses: list[FramePose],
    indices: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    h, w = frames[0].shape[:2]
    stack = np.stack([frames[i] for i in indices], axis=0).astype(np.float32)
    masks = np.stack([_bowler_mask_for_frame((h, w), poses[i], frames[i]) > 0 for i in indices], axis=0)
    ever_free = masks.any(axis=0)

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
    style: str = "1h_straight",
    hand: str = "right",
) -> dict:
    """
    Auto-locate the single active lane's pinsetter pit, guard against sweep-bar false strikes,
    count pins knocked down, estimate remaining pin leave side/IDs, and generate a style-aware spare tip!
    """
    n = len(frames)
    if n < 15 or not trapezoid:
        return {"counted": False, "reason": "Insufficient frames or lane trapezoid"}

    h, w = frames[0].shape[:2]
    after_lo = min(n - 1, release_idx + int(round(fps * 2.0)))
    # Cap after_hi at +3.6s post-release so we inspect BEFORE the pinsetter sweep bar drops!
    after_hi = min(n, release_idx + int(round(fps * 3.7)))
    if after_lo >= n - 2:
        return {"counted": False, "reason": "Clip ends before ball reaches pins"}

    b_end = min(n, max(8, release_idx + int(fps * 0.3)))
    b_indices = sorted(set(np.linspace(0, b_end - 1, min(10, b_end)).astype(int).tolist()))
    a_indices = sorted(set(np.linspace(after_lo, max(after_lo, after_hi - 1), min(10, max(1, after_hi - after_lo))).astype(int).tolist()))

    before_med, free_b = _unobstructed_composite(frames, poses, b_indices)
    after_med, free_a = _unobstructed_composite(frames, poses, a_indices)

    box = _locate_active_pin_pit(before_med, after_med, trapezoid, free_b, free_a, ball_entry_x=ball_entry_x)
    if box is None:
        return {
            "counted": False,
            "reason": "Pin deck blocked by bowler or out of view — shift tripod slightly to throwing-arm side & chest height!",
        }

    x0, y0, x1, y1 = box
    box_area = max(1, (x1 - x0) * (y1 - y0))

    def _free_frac(fi: int) -> float:
        m = _bowler_mask_for_frame((h, w), poses[fi], frames[fi])
        return float((m[y0:y1, x0:x1] > 0).sum()) / box_area

    pre_free = [fi for fi in range(0, b_end) if _free_frac(fi) > 0.85 and not _is_sweep_bar_or_dark_pants(frames[fi][y0:y1, x0:x1])]
    if pre_free:
        best_b_fi = max(pre_free, key=lambda fi: _count_standing_pins(frames[fi][y0:y1, x0:x1])[0])
        roi_b = frames[best_b_fi][y0:y1, x0:x1]
    else:
        roi_b = before_med[y0:y1, x0:x1]

    # Pick settled AFTER frame strictly BEFORE sweep bar drops & avoiding dark pants!
    # Use median-count frame (NOT min!) so a single transient dark occlusion never creates a fake STRIKE!
    post_free = [
        fi for fi in range(after_lo, after_hi)
        if _free_frac(fi) > 0.85 and not _is_sweep_bar_or_dark_pants(frames[fi][y0:y1, x0:x1])
    ]
    if post_free:
        mid_post = post_free[len(post_free) // 3 :] if len(post_free) >= 3 else post_free
        scored = sorted((_count_standing_pins(frames[fi][y0:y1, x0:x1])[0], fi) for fi in mid_post)
        best_a_fi = scored[len(scored) // 2][1]
        roi_a = frames[best_a_fi][y0:y1, x0:x1]
    elif not _is_sweep_bar_or_dark_pants(after_med[y0:y1, x0:x1]):
        roi_a = after_med[y0:y1, x0:x1]
    else:
        return {
            "counted": False,
            "reason": "Pin deck occluded by bowler or pinsetter sweep bar after impact.",
        }

    pins_before, _ = _count_standing_pins(roi_b)
    pins_after, xs_a = _count_standing_pins(roi_a)

    # Shifted-tolerant white-pin survival ratio (dilate by 3px so minor handheld phone shake doesn't lose pins!)
    ch0, ch1 = int((y1 - y0) * 0.08), int((y1 - y0) * 0.86)
    cw0, cw1 = int((x1 - x0) * 0.06), int((x1 - x0) * 0.94)
    wb = _white_pin_mask(roi_b[ch0:ch1, cw0:cw1])
    wa = _white_pin_mask(roi_a[ch0:ch1, cw0:cw1])
    wb_dil = cv2.dilate(wb, np.ones((3, 5), np.uint8)) > 0
    wa_b = wa > 0
    if (wb > 0).sum() > 16:
        survived = float((wb_dil & wa_b).sum()) / float((wb > 0).sum())
        if survived < 0.14:
            pins_after = 0
            xs_a = []
        else:
            pins_after = min(pins_after, max(1, int(round(pins_before * min(1.0, survived)))))

    if pins_before == 0:
        pins_before = 10
    pins_after = int(np.clip(pins_after, 0, pins_before))
    knocked = max(0, pins_before - pins_after)

    # Map remaining horizontal clusters -> approximate USBC pin IDs for the Style-Aware 3D Spare System!
    est_pin_ids: list[int] = []
    if pins_after > 0 and xs_a:
        for xn in xs_a:
            if xn < 0.24:
                est_pin_ids.append(7)
            elif xn < 0.40:
                est_pin_ids.append(4)
            elif xn < 0.60:
                est_pin_ids.append(5 if pins_after <= 2 else 1)
            elif xn < 0.76:
                est_pin_ids.append(6)
            else:
                est_pin_ids.append(10)
        est_pin_ids = sorted(set(est_pin_ids))

    if pins_before >= 8 and pins_after == 0:
        result_label = "STRIKE! (X)"
        spare_tip = "Clean strike — lock in this exact tempo & target arrow!"
        leave_side = "NONE"
        spare_plan = None
    elif pins_before < 8 and pins_after == 0:
        result_label = "SPARE! (/)"
        spare_tip = "Clutch spare conversion!"
        leave_side = "NONE"
        spare_plan = None
    else:
        result_label = f"{knocked} DOWN ({pins_after} left)"
        if xs_a:
            mean_x = float(np.mean(xs_a))
            leave_side = "LEFT SIDE" if mean_x < 0.38 else ("RIGHT SIDE" if mean_x > 0.62 else "CENTER")
            spare_plan = compute_spare_plan(est_pin_ids or [5], style=style, hand=hand)
            spare_tip = spare_plan["cue"]
        else:
            leave_side = "UNKNOWN"
            spare_plan = None
            spare_tip = "Aim smoothly across your spare target arrow."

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
        "est_pins_left": est_pin_ids,
        "result_label": result_label,
        "leave_side": leave_side,
        "spare_tip": spare_tip,
        "spare_plan": spare_plan,
        "pit_box": [x0, y0, x1, y1],
    }
