"""Computer vision overlays, 6-frame contact sheets, and biomechanics telemetry charts."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from pose_engine import (
    BOWLING_ARM_EDGES,
    FramePose,
    L_ELBOW,
    L_HIP,
    L_SHOULDER,
    L_WRIST,
    NOSE,
    R_ELBOW,
    R_HIP,
    R_SHOULDER,
    R_WRIST,
    SKELETON_EDGES,
)
from segmenter import PHASE_NAMES, ThrowSegment

# Color palette (BGR for OpenCV, RGB for PIL/Matplotlib)
BGR_EMERALD = (129, 185, 16)    # #10B981
BGR_CYAN = (238, 211, 34)       # #22D3EE
BGR_AMBER = (11, 158, 245)      # #F59E0B
BGR_CORAL = (68, 68, 239)       # #EF4444
BGR_SLATE = (220, 213, 203)     # #CBD5DC
BGR_DARK = (23, 18, 15)         # #0F1217

RGB_BG = (13, 17, 23)           # #0D1117
RGB_CARD = (22, 27, 34)         # #161B22
RGB_BORDER = (48, 54, 61)       # #30363D
RGB_TEXT = (240, 246, 252)      # #F0F6FC
RGB_MUTED = (139, 148, 158)     # #8B949E
RGB_EMERALD = (16, 185, 129)
RGB_CYAN = (34, 211, 238)
RGB_AMBER = (245, 158, 11)
RGB_CORAL = (239, 68, 68)

STATUS_RGB = {
    "GREEN": RGB_EMERALD,
    "YELLOW": RGB_AMBER,
    "RED": RGB_CORAL,
}
STATUS_BGR = {
    "GREEN": BGR_EMERALD,
    "YELLOW": BGR_AMBER,
    "RED": BGR_CORAL,
}


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "C:/Windows/Fonts/arial.ttf",
        ]
    )
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def _draw_dashed_line(
    img: np.ndarray,
    pt1: tuple[int, int],
    pt2: tuple[int, int],
    color: tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 12,
    gap_len: int = 8,
) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    dist = math.hypot(x2 - x1, y2 - y1)
    if dist < 1:
        return
    dx = (x2 - x1) / dist
    dy = (y2 - y1) / dist
    pos = 0.0
    while pos < dist:
        end_pos = min(pos + dash_len, dist)
        p_a = (int(round(x1 + dx * pos)), int(round(y1 + dy * pos)))
        p_b = (int(round(x1 + dx * end_pos)), int(round(y1 + dy * end_pos)))
        cv2.line(img, p_a, p_b, color, thickness, cv2.LINE_AA)
        pos += dash_len + gap_len


def _active_phase_label(frame_idx: int, phase_indices: dict[str, int]) -> str:
    items = sorted(phase_indices.items(), key=lambda kv: kv[1])
    best = items[0][0]
    for name, idx in items:
        if frame_idx >= idx:
            best = name
    return best


def render_annotated_frame(
    frame_bgr: np.ndarray,
    pose: FramePose,
    trail_pts: list[tuple[float, float, float]],  # (x, y, abs_dev)
    segment: ThrowSegment,
    phase_override: Optional[str] = None,
    draw_hud: bool = True,
    hand: str = "right",
    style: str = "1h_straight",
) -> np.ndarray:
    """Render skeleton, style-aware swing corridor, glowing wrist trail, and telemetry HUD."""
    from styles import get_profile, normalize_hand
    is_left = normalize_hand(hand) == "left"
    prof = get_profile(style)
    t_sh_id = L_SHOULDER if is_left else R_SHOULDER
    t_el_id = L_ELBOW if is_left else R_ELBOW
    t_wr_id = L_WRIST if is_left else R_WRIST
    o_sh_id = R_SHOULDER if is_left else L_SHOULDER
    o_el_id = R_ELBOW if is_left else L_ELBOW
    o_wr_id = R_WRIST if is_left else L_WRIST

    out = frame_bgr.copy()
    h, w = out.shape[:2]
    ui_scale = max(0.65, min(1.35, min(w, h) / 720.0))

    if pose.detected and pose.landmarks_px:
        lm = pose.landmarks_px
        sw = max(pose.shoulder_width_px, 20.0)
        rs = lm[R_SHOULDER]
        ls = lm[L_SHOULDER]
        t_sh = lm[t_sh_id]
        t_wr = lm[t_wr_id]

        # 1. Style-aware swing-plane corridor around throwing shoulder plumb line
        corridor_half = int(round(prof.plane_green * sw))
        rx = int(round(t_sh[0]))
        y_top = max(0, int(round(t_sh[1] - 0.8 * sw)))
        y_bot = min(h - 1, int(round(t_sh[1] + 3.2 * sw)))

        overlay = out.copy()
        cv2.rectangle(
            overlay,
            (max(0, rx - corridor_half), y_top),
            (min(w - 1, rx + corridor_half), y_bot),
            BGR_EMERALD,
            -1,
        )
        cv2.addWeighted(overlay, 0.12, out, 0.88, 0, out)
        _draw_dashed_line(out, (rx, y_top), (rx, y_bot), BGR_EMERALD, max(1, int(2 * ui_scale)), 10, 7)

        # Horizontal shoulder reference line
        sh_y = int(round(0.5 * (ls[1] + rs[1])))
        _draw_dashed_line(
            out,
            (int(round(min(ls[0], rs[0]) - 0.35 * sw)), sh_y),
            (int(round(max(ls[0], rs[0]) + 0.35 * sw)), sh_y),
            (160, 160, 160),
            max(1, int(1.5 * ui_scale)),
            6,
            6,
        )

        # 2. Glowing wrist swing trail (color-coded by style thresholds!)
        if len(trail_pts) >= 2:
            for k in range(1, len(trail_pts)):
                x0, y0, _ = trail_pts[k - 1]
                x1, y1, dev1 = trail_pts[k]
                col = BGR_EMERALD if dev1 <= prof.plane_green else (BGR_AMBER if dev1 <= prof.plane_yellow else BGR_CORAL)
                alpha_t = (k / len(trail_pts))
                thick = max(2, int(round((2 + 4 * alpha_t) * ui_scale)))
                cv2.line(out, (int(x0), int(y0)), (int(x1), int(y1)), col, thick, cv2.LINE_AA)

        # 3. Body skeleton
        line_t = max(2, int(round(2.5 * ui_scale)))
        for a, b in SKELETON_EDGES:
            if a in lm and b in lm and lm[a][2] > 0.25 and lm[b][2] > 0.25:
                cv2.line(out, (int(lm[a][0]), int(lm[a][1])), (int(lm[b][0]), int(lm[b][1])), BGR_SLATE, line_t, cv2.LINE_AA)

        arm_t = max(3, int(round(4.5 * ui_scale)))
        if prof.uses_two_hands:
            for a, b in ((o_sh_id, o_el_id), (o_el_id, o_wr_id)):
                if a in lm and b in lm:
                    cv2.line(out, (int(lm[a][0]), int(lm[a][1])), (int(lm[b][0]), int(lm[b][1])), BGR_EMERALD, max(2, arm_t - 1), cv2.LINE_AA)
        for a, b in ((t_sh_id, t_el_id), (t_el_id, t_wr_id)):
            if a in lm and b in lm:
                cv2.line(out, (int(lm[a][0]), int(lm[a][1])), (int(lm[b][0]), int(lm[b][1])), BGR_CYAN, arm_t, cv2.LINE_AA)

        r_dot = max(4, int(round(5 * ui_scale)))
        for idx, (px, py, vis) in lm.items():
            if vis < 0.25 and idx not in (t_sh_id, t_el_id, t_wr_id):
                continue
            is_arm = idx in (t_sh_id, t_el_id, t_wr_id)
            col = BGR_CYAN if is_arm else BGR_SLATE
            rad = r_dot + (2 if is_arm else 0)
            cv2.circle(out, (int(px), int(py)), rad + 2, BGR_DARK, -1, cv2.LINE_AA)
            cv2.circle(out, (int(px), int(py)), rad, col, -1, cv2.LINE_AA)

        abs_dev = abs(pose.swing_plane_dev)
        w_col = BGR_EMERALD if abs_dev <= prof.plane_green else (BGR_AMBER if abs_dev <= prof.plane_yellow else BGR_CORAL)
        cv2.circle(out, (int(t_wr[0]), int(t_wr[1])), r_dot + 8, w_col, max(2, int(2.5 * ui_scale)), cv2.LINE_AA)

    if not draw_hud:
        return out

    pil = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB)).convert("RGBA")
    hud = Image.new("RGBA", pil.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(hud)

    font_title = _load_font(int(round(18 * ui_scale)), bold=True)
    font_med = _load_font(int(round(15 * ui_scale)), bold=True)
    font_small = _load_font(int(round(13 * ui_scale)), bold=False)

    bar_h = int(round(46 * ui_scale))
    draw.rectangle([(0, 0), (w, bar_h)], fill=(13, 17, 23, 205))
    draw.line([(0, bar_h), (w, bar_h)], fill=(48, 54, 61, 220), width=1)
    pad = int(round(14 * ui_scale))
    hd_tag = "LH" if is_left else "RH"
    draw.text((pad, int(bar_h * 0.26)), f"BOWLING COACH CV  //  THROW #{segment.throw_num}  ({hd_tag} • {prof.short_label})", fill=(240, 246, 252, 255), font=font_title)

    phase_txt = phase_override or _active_phase_label(pose.frame_idx, segment.phase_indices)
    pill_text = f"● {phase_txt}   {pose.timestamp_s:.2f}s"
    bbox = draw.textbbox((0, 0), pill_text, font=font_med)
    pw = (bbox[2] - bbox[0]) + int(22 * ui_scale)
    ph = int(28 * ui_scale)
    px0 = w - pw - pad
    py0 = (bar_h - ph) // 2
    draw.rounded_rectangle([(px0, py0), (px0 + pw, py0 + ph)], radius=int(12 * ui_scale), fill=(34, 211, 238, 45), outline=(34, 211, 238, 220), width=1)
    draw.text((px0 + int(11 * ui_scale), py0 + int(5 * ui_scale)), pill_text, fill=(34, 211, 238, 255), font=font_med)

    # Live elbow badge near right elbow
    if pose.detected and R_ELBOW in pose.landmarks_px:
        ex, ey, _ = pose.landmarks_px[R_ELBOW]
        badge = f"{pose.elbow_angle_deg:.0f}°"
        bb = draw.textbbox((0, 0), badge, font=font_small)
        bw = (bb[2] - bb[0]) + 14
        bh = (bb[3] - bb[1]) + 8
        bx = int(np.clip(ex + 12, 8, w - bw - 8))
        by = int(np.clip(ey - bh // 2, bar_h + 8, h - bh - 8))
        draw.rounded_rectangle([(bx, by), (bx + bw, by + bh)], radius=6, fill=(13, 17, 23, 210), outline=(34, 211, 238, 200), width=1)
        draw.text((bx + 7, by + 3), badge, fill=(240, 246, 252, 255), font=font_small)

    # Bottom-left compact live telemetry card
    card_w = min(int(round(310 * ui_scale)), w - 2 * pad)
    card_h = int(round(124 * ui_scale))
    cx0 = pad
    cy0 = h - card_h - pad
    draw.rounded_rectangle([(cx0, cy0), (cx0 + card_w, cy0 + card_h)], radius=int(10 * ui_scale), fill=(13, 17, 23, 205), outline=(48, 54, 61, 230), width=1)

    draw.text((cx0 + 12, cy0 + 8), "LIVE ANTI-GUTTER TELEMETRY", fill=(139, 148, 158, 255), font=font_small)

    rows = [
        ("Swing Plane", f"{pose.swing_plane_dev:+.2f} sw", "GREEN" if abs(pose.swing_plane_dev) <= 0.24 else ("YELLOW" if abs(pose.swing_plane_dev) <= 0.42 else "RED")),
        ("Elbow Angle", f"{pose.elbow_angle_deg:.0f}°", "GREEN" if pose.elbow_angle_deg >= 150 else ("YELLOW" if pose.elbow_angle_deg >= 135 else "RED")),
        ("Shoulder Tilt", f"{pose.shoulder_tilt_deg:+.1f}°", "GREEN" if abs(pose.shoulder_tilt_deg) <= 13 else ("YELLOW" if abs(pose.shoulder_tilt_deg) <= 22 else "RED")),
        ("Form Score", f"{segment.overall_score}/100", "GREEN" if segment.overall_score >= 80 else ("YELLOW" if segment.overall_score >= 60 else "RED")),
    ]
    row_h = int(round(23 * ui_scale))
    for i, (k_txt, v_txt, st) in enumerate(rows):
        ry = cy0 + int(round(28 * ui_scale)) + i * row_h
        col = STATUS_RGB[st]
        r_c = int(round(4.5 * ui_scale))
        draw.ellipse([(cx0 + 14, ry + 5), (cx0 + 14 + 2 * r_c, ry + 5 + 2 * r_c)], fill=(*col, 255))
        draw.text((cx0 + 14 + 2 * r_c + 8, ry + 1), k_txt, fill=(215, 222, 230, 255), font=font_small)
        vb = draw.textbbox((0, 0), v_txt, font=font_med)
        draw.text((cx0 + card_w - 12 - (vb[2] - vb[0]), ry), v_txt, fill=(*col, 255), font=font_med)

    composed = Image.alpha_composite(pil, hud).convert("RGB")
    return cv2.cvtColor(np.array(composed), cv2.COLOR_RGB2BGR)


def _smart_crop_bowler(frame_bgr: np.ndarray, pose: FramePose, target_w: int, target_h: int) -> np.ndarray:
    """Crop smoothly around the bowler so they fill each contact-sheet panel cleanly."""
    h, w = frame_bgr.shape[:2]
    target_ar = target_w / target_h
    src_ar = w / h

    if pose.detected and pose.landmarks_px:
        xs = [pt[0] for pt in pose.landmarks_px.values()]
        ys = [pt[1] for pt in pose.landmarks_px.values()]
        cx = 0.5 * (min(xs) + max(xs))
        cy = 0.5 * (min(ys) + max(ys))
        span_y = max(max(ys) - min(ys), pose.shoulder_width_px * 3.5)
        crop_h = min(h, max(int(span_y * 1.55), int(h * 0.55)))
        crop_w = int(round(crop_h * target_ar))
        if crop_w > w:
            crop_w = w
            crop_h = min(h, int(round(crop_w / target_ar)))
        x0 = int(np.clip(cx - crop_w / 2, 0, w - crop_w))
        y0 = int(np.clip(cy - crop_h / 2, 0, h - crop_h))
        cropped = frame_bgr[y0 : y0 + crop_h, x0 : x0 + crop_w]
    else:
        if src_ar > target_ar:
            crop_w = int(round(h * target_ar))
            x0 = (w - crop_w) // 2
            cropped = frame_bgr[:, x0 : x0 + crop_w]
        else:
            crop_h = int(round(w / target_ar))
            y0 = (h - crop_h) // 2
            cropped = frame_bgr[y0 : y0 + crop_h, :]

    return cv2.resize(cropped, (target_w, target_h), interpolation=cv2.INTER_AREA)


def render_contact_sheet(
    raw_frames: dict[int, np.ndarray],
    poses: list[FramePose],
    segment: ThrowSegment,
    out_path: Path,
    hand: str = "right",
    style: str = "1h_straight",
) -> None:
    """Create a sleek 2x3 key-frame contact sheet + biomechanics scorecard."""
    from styles import get_profile, normalize_hand
    is_left = normalize_hand(hand) == "left"
    prof = get_profile(style)
    t_wr_id = L_WRIST if is_left else R_WRIST

    panel_w, panel_h = 560, 420
    cols, rows = 3, 2
    gap = 18
    margin = 28
    header_h = 88
    footer_h = 195

    canvas_w = margin * 2 + cols * panel_w + (cols - 1) * gap
    canvas_h = header_h + rows * panel_h + (rows - 1) * gap + footer_h + margin

    canvas = Image.new("RGB", (canvas_w, canvas_h), RGB_BG)
    draw = ImageDraw.Draw(canvas)

    f_h1 = _load_font(28, bold=True)
    f_h2 = _load_font(17, bold=True)
    f_body = _load_font(15, bold=False)
    f_small = _load_font(13, bold=True)

    # Header
    draw.text((margin, 20), f"BOWLING BIOMECHANICS ANALYSIS  —  THROW #{segment.throw_num}", fill=RGB_TEXT, font=f_h1)
    draw.text(
        (margin, 54),
        f"{'Left-Handed' if is_left else 'Right-Handed'}  •  {prof.name}  |  MediaPipe Pose + OpenCV",
        fill=RGB_MUTED,
        font=f_body,
    )

    score_col = RGB_EMERALD if segment.overall_score >= 80 else (RGB_AMBER if segment.overall_score >= 60 else RGB_CORAL)
    score_txt = f"FORM SCORE  {segment.overall_score}/100"
    sb = draw.textbbox((0, 0), score_txt, font=f_h2)
    sw = (sb[2] - sb[0]) + 32
    sx0 = canvas_w - margin - sw
    draw.rounded_rectangle([(sx0, 22), (sx0 + sw, 64)], radius=10, fill=RGB_CARD, outline=score_col, width=2)
    draw.text((sx0 + 16, 33), score_txt, fill=score_col, font=f_h2)

    # Build cumulative throwing-wrist trail up to each phase
    trail_all: dict[int, list[tuple[float, float, float]]] = {}
    running: list[tuple[float, float, float]] = []
    for idx in range(segment.start_idx, segment.end_idx + 1):
        p = poses[idx]
        if p.detected and t_wr_id in p.landmarks_px:
            tw = p.landmarks_px[t_wr_id]
            running.append((tw[0], tw[1], abs(p.swing_plane_dev)))
        trail_all[idx] = list(running[-35:])

    # 6 panels
    for i, phase_name in enumerate(PHASE_NAMES):
        f_idx = segment.phase_indices[phase_name]
        p = poses[f_idx]
        raw = raw_frames[f_idx]
        ann = render_annotated_frame(raw, p, trail_all.get(f_idx, []), segment, phase_override=phase_name, draw_hud=False, hand=hand, style=style)
        cropped = _smart_crop_bowler(ann, p, panel_w, panel_h)
        panel_img = Image.fromarray(cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB))

        r_i = i // cols
        c_i = i % cols
        x0 = margin + c_i * (panel_w + gap)
        y0 = header_h + r_i * (panel_h + gap)
        canvas.paste(panel_img, (x0, y0))

        # Panel border + sleek top/bottom overlay strips
        draw.rectangle([(x0, y0), (x0 + panel_w, y0 + panel_h)], outline=RGB_BORDER, width=2)
        # Top phase pill
        badge = f"0{i + 1}  {phase_name}"
        bb = draw.textbbox((0, 0), badge, font=f_small)
        bw = (bb[2] - bb[0]) + 20
        draw.rounded_rectangle([(x0 + 10, y0 + 10), (x0 + 10 + bw, y0 + 36)], radius=6, fill=(13, 17, 23))
        draw.text((x0 + 20, y0 + 15), badge, fill=RGB_CYAN, font=f_small)

        # Top-right timestamp
        ts_txt = f"{p.timestamp_s:.2f}s"
        tb = draw.textbbox((0, 0), ts_txt, font=f_small)
        tw = (tb[2] - tb[0]) + 16
        draw.rounded_rectangle([(x0 + panel_w - tw - 10, y0 + 10), (x0 + panel_w - 10, y0 + 36)], radius=6, fill=(13, 17, 23))
        draw.text((x0 + panel_w - tw - 2, y0 + 15), ts_txt, fill=RGB_TEXT, font=f_small)

        # Bottom metric strip
        strip_h = 34
        draw.rectangle([(x0 + 1, y0 + panel_h - strip_h), (x0 + panel_w - 1, y0 + panel_h - 1)], fill=(13, 17, 23))
        m_txt = f"Plane: {p.swing_plane_dev:+.2f} sw   |   Elbow: {p.elbow_angle_deg:.0f}°   |   Shoulder: {p.shoulder_tilt_deg:+.1f}°"
        draw.text((x0 + 12, y0 + panel_h - strip_h + 9), m_txt, fill=(210, 218, 226), font=f_small)

    # Footer: 4 checkpoint cards + top coaching cues
    fy0 = header_h + rows * panel_h + rows * gap
    grade_keys = ["swing_plane", "elbow_pendulum", "shoulder_level", "balance_follow"]
    card_w = (canvas_w - 2 * margin - 3 * gap) // 4
    card_h = 92
    for j, key in enumerate(grade_keys):
        g = segment.grades[key]
        col = STATUS_RGB[g["status"]]
        cx0 = margin + j * (card_w + gap)
        draw.rounded_rectangle([(cx0, fy0), (cx0 + card_w, fy0 + card_h)], radius=10, fill=RGB_CARD, outline=RGB_BORDER, width=1)
        draw.rectangle([(cx0, fy0 + 12), (cx0 + 5, fy0 + card_h - 12)], fill=col)
        draw.text((cx0 + 16, fy0 + 10), g["label"], fill=RGB_MUTED, font=f_small)
        st_bb = draw.textbbox((0, 0), g["status"], font=f_small)
        draw.text((cx0 + card_w - 16 - (st_bb[2] - st_bb[0]), fy0 + 10), g["status"], fill=col, font=f_small)
        draw.text((cx0 + 16, fy0 + 34), g["value"], fill=RGB_TEXT, font=f_h2)
        note_short = g["note"][:54] + ("…" if len(g["note"]) > 54 else "")
        draw.text((cx0 + 16, fy0 + 62), note_short, fill=RGB_MUTED, font=_load_font(12))

    # Coaching cues banner
    cue_y = fy0 + card_h + 14
    cue_h = 74
    draw.rounded_rectangle([(margin, cue_y), (canvas_w - margin, cue_y + cue_h)], radius=10, fill=RGB_CARD, outline=RGB_CYAN, width=1)
    draw.text((margin + 16, cue_y + 10), "NEXT-FRAME COACHING FOCUS", fill=RGB_CYAN, font=f_small)
    for k, cue in enumerate(segment.coaching_cues[:2]):
        draw.text((margin + 16, cue_y + 30 + k * 20), f"•  {cue}", fill=RGB_TEXT, font=f_body)

    canvas.save(str(out_path), quality=95)


def render_telemetry_chart(
    poses: list[FramePose],
    segment: ThrowSegment,
    out_path: Path,
) -> None:
    """Create a sleek dark-mode biomechanics telemetry plot for progress tracking."""
    seg = [p for p in poses[segment.start_idx : segment.end_idx + 1] if p.detected]
    if len(seg) < 3:
        return

    t0 = seg[0].timestamp_s
    ts = np.array([p.timestamp_s - t0 for p in seg])
    devs = np.array([p.swing_plane_dev for p in seg])
    elbows = np.array([p.elbow_angle_deg for p in seg])
    wys = np.array([p.wrist_rel_y for p in seg])

    plt.style.use("dark_background")
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.2), sharex=True, facecolor="#0D1117")
    fig.subplots_adjust(hspace=0.28, top=0.89, bottom=0.09, left=0.09, right=0.96)

    fig.suptitle(
        f"Bowling Biomechanics Telemetry  —  Throw #{segment.throw_num}  (Form Score: {segment.overall_score}/100)",
        fontsize=15,
        fontweight="bold",
        color="#F0F6FC",
        x=0.09,
        ha="left",
    )

    phase_times = {
        name: poses[idx].timestamp_s - t0
        for name, idx in segment.phase_indices.items()
    }

    # 1. Swing Plane Corridor
    ax0 = axes[0]
    ax0.set_facecolor("#161B22")
    ax0.axhspan(-0.24, 0.24, color="#10B981", alpha=0.16, label="Anti-Gutter Corridor (±0.24 sw)")
    ax0.axhline(0.0, color="#10B981", linestyle="--", linewidth=1.0, alpha=0.7)
    ax0.plot(ts, devs, color="#22D3EE", linewidth=2.4, label="Right Wrist Deviation")
    ax0.set_ylabel("Swing Plane\n(shoulder-widths)", color="#CBD5E1", fontsize=10)
    ax0.set_title("1. Right-Arm Swing Plane  (<0 = Behind Back, >0 = Wide Right)", loc="left", fontsize=11, color="#E2E8F0", pad=6)
    ax0.grid(color="#30363D", linestyle=":", linewidth=0.8)
    ax0.legend(loc="lower left", frameon=True, facecolor="#0D1117", edgecolor="#30363D", fontsize=9)

    # 2. Elbow Pendulum Angle
    ax1 = axes[1]
    ax1.set_facecolor("#161B22")
    ax1.axhspan(150, 180, color="#10B981", alpha=0.15, label="Relaxed Pendulum Zone (150°–180°)")
    ax1.plot(ts, elbows, color="#F59E0B", linewidth=2.4, label="Right Elbow Angle")
    ax1.set_ylim(85, 188)
    ax1.set_ylabel("Elbow Angle\n(degrees)", color="#CBD5E1", fontsize=10)
    ax1.set_title("2. Arm Swing Pendulum Straightness", loc="left", fontsize=11, color="#E2E8F0", pad=6)
    ax1.grid(color="#30363D", linestyle=":", linewidth=0.8)
    ax1.legend(loc="lower right", frameon=True, facecolor="#0D1117", edgecolor="#30363D", fontsize=9)

    # 3. Wrist Height Trajectory
    ax2 = axes[2]
    ax2.set_facecolor("#161B22")
    ax2.axhline(0.0, color="#8B949E", linestyle="--", linewidth=0.9, alpha=0.7, label="Shoulder Height")
    ax2.plot(ts, wys, color="#A78BFA", linewidth=2.4, label="Right Wrist Height")
    ax2.set_ylabel("Wrist Height\n(rel. to shoulder)", color="#CBD5E1", fontsize=10)
    ax2.set_xlabel("Time in Throw (seconds)", color="#CBD5E1", fontsize=11)
    ax2.set_title("3. Swing Arc & Follow-Through Trajectory", loc="left", fontsize=11, color="#E2E8F0", pad=6)
    ax2.grid(color="#30363D", linestyle=":", linewidth=0.8)
    ax2.legend(loc="lower right", frameon=True, facecolor="#0D1117", edgecolor="#30363D", fontsize=9)

    # Phase markers across all subplots
    short_labels = {
        "SETUP": "Setup",
        "PUSHAWAY": "Push",
        "BACKSWING PEAK": "Backswing",
        "DOWNSWING": "Down",
        "RELEASE": "Release",
        "FOLLOW-THROUGH": "Follow",
    }
    for ax_i, ax in enumerate(axes):
        for spine in ax.spines.values():
            spine.set_color("#30363D")
        for pname, pt in phase_times.items():
            col = "#EF4444" if pname == "RELEASE" else "#64748B"
            ls = "-" if pname == "RELEASE" else "--"
            ax.axvline(pt, color=col, linestyle=ls, linewidth=1.2, alpha=0.85)
            if ax_i == 0:
                ylim = ax.get_ylim()
                ax.text(
                    pt,
                    ylim[1] - (ylim[1] - ylim[0]) * 0.04,
                    f" {short_labels[pname]}",
                    color="#F87171" if pname == "RELEASE" else "#94A3B8",
                    fontsize=8.5,
                    fontweight="bold" if pname == "RELEASE" else "normal",
                    va="top",
                    rotation=90,
                )

    fig.savefig(str(out_path), dpi=160, facecolor="#0D1117")
    plt.close(fig)


def release_zoom_frame_indices(release_idx: int, fps: float, total_frames: int) -> list[tuple[str, int]]:
    """Return 5 frame indices tightly spaced around release (-100ms to +100ms)."""
    offsets_ms = [-100, -50, 0, 50, 100]
    out: list[tuple[str, int]] = []
    for ms in offsets_ms:
        delta = int(round((ms / 1000.0) * fps))
        idx = int(np.clip(release_idx + delta, 0, max(0, total_frames - 1)))
        lbl = "0ms  RELEASE" if ms == 0 else (f"{ms:+d}ms")
        out.append((lbl, idx))
    return out


def render_release_zoom_strip(
    raw_frames: dict[int, np.ndarray],
    poses: list[FramePose],
    segment: ThrowSegment,
    zoom_specs: list[tuple[str, int]],
    out_path: Path,
    audio_info: Optional[dict] = None,
    hand: str = "right",
) -> None:
    """Render a 5-panel tight throwing-hand/wrist/ball micro-zoom strip around release (RH & LH aware!)."""
    from styles import normalize_hand
    is_left = normalize_hand(hand) == "left"
    t_wr_id = L_WRIST if is_left else R_WRIST
    t_sh_id = L_SHOULDER if is_left else R_SHOULDER

    panel_s = 340
    n_panels = len(zoom_specs)
    gap = 14
    margin = 24
    header_h = 78
    footer_h = 26

    canvas_w = margin * 2 + n_panels * panel_s + (n_panels - 1) * gap
    canvas_h = header_h + panel_s + footer_h + margin

    canvas = Image.new("RGB", (canvas_w, canvas_h), RGB_BG)
    draw = ImageDraw.Draw(canvas)

    f_h1 = _load_font(23, bold=True)
    f_sub = _load_font(14, bold=False)
    f_badge = _load_font(13, bold=True)

    draw.text((margin, 16), f"RELEASE MICRO-ZOOM  (HAND / WRIST / BALL)  —  THROW #{segment.throw_num}", fill=RGB_TEXT, font=f_h1)
    draw.text(
        (margin, 46),
        "5-Frame Burst Around Release (±100ms)  |  Minimal Overlay for Exact Wrist, Thumb & Loft Inspection",
        fill=RGB_MUTED,
        font=f_sub,
    )

    # Optional audio pill on top-right
    if audio_info and audio_info.get("audio_available"):
        flag = audio_info.get("release_sound_flag", "SMOOTH").replace("_", " ")
        spd = audio_info.get("est_ball_speed_mph")
        a_txt = f"AUDIO: {flag}" + (f"  |  ~{spd:.1f} MPH" if spd else f"  |  {audio_info.get('audio_outcome_hint', '')}")
        a_col = RGB_CORAL if "LOUD" in flag else (RGB_EMERALD if spd else RGB_AMBER)
        ab = draw.textbbox((0, 0), a_txt, font=f_badge)
        aw = (ab[2] - ab[0]) + 24
        ax0 = canvas_w - margin - aw
        draw.rounded_rectangle([(ax0, 20), (ax0 + aw, 54)], radius=8, fill=RGB_CARD, outline=a_col, width=1)
        draw.text((ax0 + 12, 29), a_txt, fill=a_col, font=f_badge)

    # Anchor zoom box around the release pose's throwing wrist (L_WRIST for LH, R_WRIST for RH!)
    rel_idx = segment.phase_indices["RELEASE"]
    rel_pose = poses[rel_idx]
    anchor_sw = max(rel_pose.shoulder_width_px if rel_pose.detected else 100.0, 55.0)
    anchor_cx = None
    anchor_cy = None
    if rel_pose.detected and t_wr_id in rel_pose.landmarks_px:
        anchor_cx = rel_pose.landmarks_px[t_wr_id][0]
        anchor_cy = rel_pose.landmarks_px[t_wr_id][1] + 0.15 * anchor_sw

    for i, (lbl, f_idx) in enumerate(zoom_specs):
        frame = raw_frames[f_idx].copy()
        p = poses[f_idx]
        fh, fw = frame.shape[:2]

        # Center on current throwing wrist if detected, gently stabilized toward anchor
        if p.detected and t_wr_id in p.landmarks_px:
            wx, wy, _ = p.landmarks_px[t_wr_id]
            sw = max(p.shoulder_width_px, 55.0)
            cx = 0.7 * wx + 0.3 * (anchor_cx if anchor_cx is not None else wx)
            cy = 0.7 * (wy + 0.15 * sw) + 0.3 * (anchor_cy if anchor_cy is not None else (wy + 0.15 * sw))
        else:
            sw = anchor_sw
            cx = anchor_cx if anchor_cx is not None else fw * 0.5
            cy = anchor_cy if anchor_cy is not None else fh * 0.6

        box = int(min(fw, fh, max(160, round(sw * 2.25))))
        x0 = int(np.clip(round(cx - box / 2), 0, max(0, fw - box)))
        y0 = int(np.clip(round(cy - box / 2), 0, max(0, fh - box)))
        crop = frame[y0 : y0 + box, x0 : x0 + box].copy()

        scale_c = panel_s / max(crop.shape[1], 1)
        crop = cv2.resize(crop, (panel_s, panel_s), interpolation=cv2.INTER_CUBIC)
        if p.detected and t_sh_id in p.landmarks_px and t_wr_id in p.landmarks_px:
            ts_x = int(round((p.landmarks_px[t_sh_id][0] - x0) * scale_c))
            if 0 <= ts_x < panel_s:
                _draw_dashed_line(crop, (ts_x, 0), (ts_x, panel_s - 1), BGR_EMERALD, 1, 8, 6)
            tw_x = int(round((p.landmarks_px[t_wr_id][0] - x0) * scale_c))
            tw_y = int(round((p.landmarks_px[t_wr_id][1] - y0) * scale_c))
            if 0 <= tw_x < panel_s and 0 <= tw_y < panel_s:
                cv2.circle(crop, (tw_x, tw_y), 9, BGR_CYAN, 2, cv2.LINE_AA)

        panel_img = Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        px0 = margin + i * (panel_s + gap)
        py0 = header_h
        canvas.paste(panel_img, (px0, py0))

        is_rel = "RELEASE" in lbl
        border_col = RGB_CYAN if is_rel else RGB_BORDER
        draw.rectangle([(px0, py0), (px0 + panel_s, py0 + panel_s)], outline=border_col, width=3 if is_rel else 1)

        # Top pill
        bb = draw.textbbox((0, 0), lbl, font=f_badge)
        bw = (bb[2] - bb[0]) + 18
        draw.rounded_rectangle([(px0 + 8, py0 + 8), (px0 + 8 + bw, py0 + 32)], radius=6, fill=(13, 17, 23))
        draw.text((px0 + 17, py0 + 13), lbl, fill=RGB_CYAN if is_rel else RGB_TEXT, font=f_badge)

        # Bottom mini metric strip
        strip_h = 28
        draw.rectangle([(px0 + 1, py0 + panel_s - strip_h), (px0 + panel_s - 1, py0 + panel_s - 1)], fill=(13, 17, 23))
        m_txt = f"Plane {p.swing_plane_dev:+.2f} sw  |  Elbow {p.elbow_angle_deg:.0f}°"
        draw.text((px0 + 10, py0 + panel_s - strip_h + 7), m_txt, fill=(210, 218, 226), font=_load_font(12, bold=True))

    canvas.save(str(out_path), quality=95)

