"""High-ROI Bowling Coaching Analytics: Repeatability Engine, Style-Aware 3D Spare System, Timing Spot & Balance Hold."""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from pose_engine import FramePose, L_ANKLE, R_ANKLE, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP
from styles import get_profile, normalize_hand, normalize_style


# Official USBC 39-board pin deck center boards (Right-Handed: 1 = right gutter, 20 = center, 39 = left gutter).
# Left-Handed automatically mirrors board -> 40 - board (so Board 1 is ALWAYS bowler's dominant gutter!).
PIN_BOARDS_RH: dict[int, float] = {
    1: 20.0,
    2: 25.0,
    3: 15.0,
    4: 30.0,
    5: 20.0,
    6: 10.0,
    7: 35.0,
    8: 25.0,
    9: 15.0,
    10: 5.0,
}

# Pin distance from foul line (feet): equilateral 12-inch triangle
PIN_DIST_FT: dict[int, float] = {
    1: 60.00,
    2: 60.87,
    3: 60.87,
    4: 61.73,
    5: 61.73,
    6: 61.73,
    7: 62.60,
    8: 62.60,
    9: 62.60,
    10: 62.60,
}


def pin_board_for_hand(pin_id: int, hand: str = "right") -> float:
    b = PIN_BOARDS_RH.get(pin_id, 20.0)
    return (40.0 - b) if normalize_hand(hand) == "left" else b


def compute_spare_plan(
    pins_left: list[int],
    style: str = "1h_straight",
    hand: str = "right",
    strike_stand_board: float = 20.0,
    strike_arrow_board: float = 15.0,
    personal_drift_boards: float = 0.0,
) -> dict[str, Any]:
    """
    Style-Aware 3D Spare Shooting System (3-6-9 / Diagonal / Cross-Lane 2H) with Personal Drift Compensation.
    - 1H Straight: Diagonal / Center-Arrow System (pure straight-line ray through board 20 or 17/20/23).
    - 1H Hook: USBC 3-6-9 System from bowler's strike line + Cross-Lane Straight for corner pins (10 RH / 7 LH).
    - 2-Handed: Cross-Lane Flat-Hand/Plastic diagonal for opposite-side corners + controlled hook for inside spares.
    """
    style = normalize_style(style)
    hand = normalize_hand(hand)
    is_left = hand == "left"
    clean_pins = sorted({int(p) for p in pins_left if 1 <= int(p) <= 10})

    if not clean_pins:
        return {
            "pins_left": [],
            "key_pin": None,
            "system": "STRIKE / CLEAN",
            "stand_board": round(strike_stand_board, 1),
            "slide_board": round(strike_stand_board + personal_drift_boards, 1),
            "target_arrow_board": round(strike_arrow_board, 1),
            "key_pin_board": 20.0,
            "cue": "No pins standing — clean frame!",
            "warning": None,
        }

    # Pick the front-most key pin (lowest pin number = closest to foul line!)
    key_pin = clean_pins[0]
    kp_board = pin_board_for_hand(key_pin, hand)
    outside_corner_pin = 7 if is_left else 10
    inside_corner_pin = 10 if is_left else 7
    warning = None

    # Straight-line ray math:
    # From slide_board at z=0 through target_arrow at z=15ft to kp_board at z=60ft:
    #   kp_board = slide_board + 4 * (target_arrow - slide_board)  =>  slide_board = (4*target_arrow - kp_board) / 3
    if style == "1h_straight":
        system = "Diagonal Center-Arrow System (1H Straight)"
        # Keep arrow anchored at dead center (Board 20) for easy visual repeatability!
        arrow_b = 20.0
        slide_b = (4.0 * arrow_b - kp_board) / 3.0
        if slide_b < 5.0 or slide_b > 35.0:
            arrow_b = 15.0 if kp_board < 15.0 else 25.0
            slide_b = (4.0 * arrow_b - kp_board) / 3.0
        cue = f"Stand on Board {slide_b - personal_drift_boards:.0f}, roll straight across Board {arrow_b:.0f} (center arrow) into Pin {key_pin}."
    elif style == "2h":
        if kp_board <= 11.0:
            # Outside corner (10-pin / 6-pin for RH, 7-pin / 4-pin for LH): #1 weakness of 2H bowlers!
            system = "2-Handed Cross-Lane Flat-Hand / Plastic Corner System"
            arrow_b = 20.0
            slide_b = float(np.clip((4.0 * arrow_b - kp_board) / 3.0 + 7.5, 28.0, 36.0))
            warning = (
                f"High-rev 2H warning on Pin {key_pin}: use a plastic spare ball or flatten your wrist (up the back) "
                "so the ball doesn't hook past the inside edge!"
            )
            cue = f"Move deep inside to Board {slide_b - personal_drift_boards:.0f}, flatten wrist, roll across center arrow (Board 20) straight at Pin {key_pin}."
        else:
            system = "2-Handed Controlled 3-6-9 Hook Adjustment"
            # Move feet opposite the leave relative to strike line
            pin_shift_steps = (kp_board - 20.0) / 5.0  # +1 for pin 2, +2 for pin 4, +3 for pin 7
            slide_b = float(np.clip(strike_stand_board - pin_shift_steps * 3.0, 6.0, 35.0))
            arrow_b = strike_arrow_board
            cue = f"Keep your strike target (Board {arrow_b:.0f}) and shift feet to Board {slide_b - personal_drift_boards:.0f} for Pin {key_pin}."
    else:
        # 1H Hook: Cross-lane straight for outside corners (10-pin RH / 7-pin LH), classic USBC 3-6-9 for everything else!
        if key_pin == outside_corner_pin or kp_board <= 10.0:
            system = "Cross-Lane Corner System (1H Hook)"
            arrow_b = 20.0
            slide_b = float(np.clip((4.0 * arrow_b - kp_board) / 3.0 + 5.0, 26.0, 35.0))
            warning = f"Corner Pin {key_pin}: break/flatten wrist (or use a spare ball) to take hook out!"
            cue = f"Stand deep at Board {slide_b - personal_drift_boards:.0f}, shoot straight across Board 20 (4th arrow) at Pin {key_pin}."
        else:
            system = "USBC 3-6-9 Spare System (1H Hook)"
            # Classic 3-6-9: move feet 3 boards right per pin left of headpin (or left per pin right)
            steps = (kp_board - 20.0) / 5.0
            slide_b = float(np.clip(strike_stand_board - steps * 3.0, 6.0, 35.0))
            arrow_b = strike_arrow_board
            cue = f"3-6-9 Move: Stand on Board {slide_b - personal_drift_boards:.0f}, keep eyes on your strike arrow (Board {arrow_b:.0f}) for Pin {key_pin}."

    slide_b = float(np.clip(slide_b, 4.0, 36.0))
    stand_b = float(np.clip(slide_b - personal_drift_boards, 3.0, 37.0))

    # Build 3D sightline points (in board space, 0..60ft) for Three.js laser overlay!
    sightline_3d = [
        {"board": round(slide_b, 1), "z_ft": 0.0},
        {"board": round(arrow_b, 1), "z_ft": 15.0},
        {"board": round(kp_board, 1), "z_ft": PIN_DIST_FT.get(key_pin, 60.0)},
    ]

    return {
        "pins_left": clean_pins,
        "key_pin": key_pin,
        "system": system,
        "stand_board": round(stand_b, 1),
        "slide_board": round(slide_b, 1),
        "target_arrow_board": round(arrow_b, 1),
        "key_pin_board": round(kp_board, 1),
        "drift_adjusted_boards": round(personal_drift_boards, 1),
        "cue": cue,
        "warning": warning,
        "sightline_3d": sightline_3d,
    }


def analyze_timing_and_balance(
    poses: list[FramePose],
    phase_indices: dict[str, int],
    fps: float,
    style: str = "1h_straight",
    hand: str = "right",
) -> dict[str, Any]:
    """
    Feature #3: Approach Timing, Footwork Cadence, Mark Baker's "Timing Spot" & "Post Your Shot" Balance Hold.
    - Detects slide-foot plant frame right before release and checks arm height at that exact instant:
        * EARLY: arm/ball already dropped below hip before slide locks in
        * ON-TIME: arm near parallel / just starting downswing as slide plants
        * LATE: ball still high in backswing after slide stops
    - Measures foul-line balance hold (torso sway over 1.0–1.5s post-release).
    """
    style = normalize_style(style)
    hand = normalize_hand(hand)
    is_left = hand == "left"
    slide_ank_id = R_ANKLE if is_left else L_ANKLE

    rel_i = phase_indices.get("RELEASE", 0)
    push_i = phase_indices.get("PUSHAWAY", max(0, rel_i - int(fps * 1.2)))
    back_i = phase_indices.get("BACKSWING PEAK", max(0, rel_i - int(fps * 0.4)))
    setup_i = phase_indices.get("SETUP", 0)

    # 1. Estimate slide-foot plant frame (where slide ankle horizontal/vertical motion decelerates right before release)
    win_lo = max(0, rel_i - int(round(fps * 0.55)))
    win_hi = min(len(poses) - 1, rel_i + int(round(fps * 0.08)))
    slide_plant_i = max(win_lo, rel_i - int(round(fps * 0.18)))
    min_spd = 1e9
    for fi in range(win_lo + 1, win_hi + 1):
        p0, p1 = poses[fi - 1], poses[fi]
        if p0.detected and p1.detected and slide_ank_id in p0.landmarks_px and slide_ank_id in p1.landmarks_px:
            a0, a1 = p0.landmarks_px[slide_ank_id], p1.landmarks_px[slide_ank_id]
            spd = math.hypot(a1[0] - a0[0], a1[1] - a0[1]) / max(p1.shoulder_width_px, 20.0)
            if spd < min_spd:
                min_spd = spd
                slide_plant_i = fi

    # 2. Mark Baker "Timing Spot": compare backswing-peak timestamp vs slide-plant timestamp!
    #    On-time: backswing peak happens ~0.08s..0.38s before slide lock (arm passing parallel at slide plant!)
    #    Early:   backswing peaked > 0.44s before slide lock (arm already dropped too early)
    #    Late:    backswing peaked after or right at slide lock (< 0.06s before slide lock -> arm stuck behind hip!)
    dt_back_to_slide = (slide_plant_i - back_i) / max(fps, 1.0)
    push_to_rel_s = (rel_i - push_i) / max(fps, 1.0)

    if dt_back_to_slide > 0.44:
        timing_status = "EARLY"
        timing_grade = "YELLOW"
        timing_cue = "Early timing — ball arrived before your slide finished. Delay your pushaway half a step!"
    elif dt_back_to_slide < 0.06:
        timing_status = "LATE"
        timing_grade = "YELLOW"
        timing_cue = "Late timing — arm stuck behind hip at slide plant. Start your pushaway slightly earlier!"
    else:
        timing_status = "ON-TIME"
        timing_grade = "GREEN"
        timing_cue = "Clean Timing Spot — slide foot and downswing arrived in sync!"

    # 3. Approach lateral footwork drift (start hip X -> slide hip X, in estimated boards!)
    #    ~1 shoulder width ≈ 16 inches ≈ 15 boards in regulation bowling!
    p_start = poses[setup_i] if poses[setup_i].detected else next((p for p in poses if p.detected), None)
    p_rel = poses[rel_i] if poses[rel_i].detected else p_start
    drift_boards = 0.0
    if p_start and p_rel and p_rel.shoulder_width_px > 12.0:
        # Positive drift = drifting toward bowler's slide-foot side (left for RH, right for LH)
        dx_px = p_rel.hip_center_x_px - p_start.hip_center_x_px
        sw_avg = 0.5 * (p_start.shoulder_width_px + p_rel.shoulder_width_px)
        sign = 1.0 if is_left else -1.0
        drift_boards = float(np.clip((dx_px / max(sw_avg, 15.0)) * 14.0 * sign, -15.0, 15.0))

    # 4. "Post Your Shot" Finish Balance Hold (measure lateral hip/shoulder sway for 0.2s..1.4s after release!)
    b_lo = min(len(poses) - 1, rel_i + int(round(fps * 0.15)))
    b_hi = min(len(poses) - 1, rel_i + int(round(fps * 1.40)))
    post_poses = [p for p in poses[b_lo : b_hi + 1] if p.detected and p.facing_away]
    if len(post_poses) >= 4:
        sw_m = float(np.median([p.shoulder_width_px for p in post_poses]))
        sway_sw = float((max(p.hip_center_x_px for p in post_poses) - min(p.hip_center_x_px for p in post_poses)) / max(sw_m, 15.0))
        hold_s = (post_poses[-1].frame_idx - post_poses[0].frame_idx) / max(fps, 1.0)
        if sway_sw <= 0.35 and hold_s >= 0.65:
            bal_status = "POSTED ✓"
            bal_grade = "GREEN"
            bal_note = f"Held balance cleanly ({hold_s:.1f}s, sway {sway_sw:.2f} sw)."
        elif sway_sw <= 0.65:
            bal_status = "MILD SWAY"
            bal_grade = "YELLOW"
            bal_note = f"Slight fall-off after release (sway {sway_sw:.2f} sw) — freeze 2s at the foul line."
        else:
            bal_status = "FELL OFF"
            bal_grade = "RED"
            bal_note = f"Lost balance after release (sway {sway_sw:.2f} sw) — keep trail toe on floor as kickstand!"
    else:
        sway_sw = 0.0
        hold_s = 0.0
        bal_status = "N/A"
        bal_grade = "YELLOW"
        bal_note = "Clip ended too soon after release to measure finish balance hold."

    return {
        "timing_status": timing_status,
        "timing_grade": timing_grade,
        "timing_cue": timing_cue,
        "backswing_to_slide_s": round(dt_back_to_slide, 3),
        "pushaway_to_release_s": round(push_to_rel_s, 3),
        "approach_drift_boards": round(drift_boards, 1),
        "balance_status": bal_status,
        "balance_grade": bal_grade,
        "balance_hold_s": round(hold_s, 2),
        "balance_sway_sw": round(sway_sw, 2),
        "balance_note": bal_note,
    }


def compute_session_analytics(history: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Feature #1 & #7: Session Consistency & Repeatability Engine ("Shot Dispersion Fingerprint")
    + Pin-Leave Weakness Summary + Evidence-Based USBC/Kegel Drill Recommender + 3D Multi-Throw Ribbon Bundle.
    """
    all_throws: list[dict[str, Any]] = []
    for clip in history:
        for t in clip.get("throws", []):
            all_throws.append({**t, "_clip_id": clip.get("clip_id"), "_filename": clip.get("filename")})

    if not all_throws:
        return {
            "total_throws": 0,
            "repeatability_score": None,
            "sigma_arrow_bd": None,
            "sigma_drift_bd": None,
            "sigma_swing_sw": None,
            "sigma_timing_ms": None,
            "avg_drift_bd": 0.0,
            "on_time_pct": None,
            "bottleneck": "Upload 3+ throws to unlock your Shot Dispersion Fingerprint!",
            "recommended_drill": {
                "name": "Baseline Session",
                "goal": "Record 3–5 throws from behind the lane to build your personal repeatability profile.",
            },
            "ribbons_3d": [],
            "spare_summary": {"strikes": 0, "spares": 0, "opens": 0, "left_leaves": 0, "right_leaves": 0, "center_leaves": 0},
        }

    arrows = [float(t["ball"]["arrow_board"]) for t in all_throws if (t.get("ball") or {}).get("tracked") and t["ball"].get("arrow_board") is not None]
    drifts = [float(t["timing"]["approach_drift_boards"]) for t in all_throws if (t.get("timing") or {}).get("approach_drift_boards") is not None]
    swings = [float(t["metrics"]["swing_plane_worst_signed_sw"]) for t in all_throws if t.get("metrics")]
    timings_ms = [float(t["timing"]["pushaway_to_release_s"]) * 1000.0 for t in all_throws if (t.get("timing") or {}).get("pushaway_to_release_s") is not None]
    timing_states = [t["timing"]["timing_status"] for t in all_throws if (t.get("timing") or {}).get("timing_status")]

    sig_arrow = float(np.std(arrows)) if len(arrows) >= 2 else None
    sig_drift = float(np.std(drifts)) if len(drifts) >= 2 else None
    sig_swing = float(np.std(swings)) if len(swings) >= 2 else None
    sig_timing = float(np.std(timings_ms)) if len(timings_ms) >= 2 else None
    avg_drift = float(np.mean(drifts)) if drifts else 0.0
    on_time_pct = round(100.0 * sum(1 for s in timing_states if s == "ON-TIME") / len(timing_states), 0) if timing_states else None

    # Repeatability Score (0..100)
    parts: list[float] = []
    if sig_arrow is not None:
        parts.append(float(np.clip(100.0 - max(0.0, sig_arrow - 0.8) * 18.0, 20.0, 100.0)))
    if sig_drift is not None:
        parts.append(float(np.clip(100.0 - max(0.0, sig_drift - 1.0) * 16.0, 20.0, 100.0)))
    if sig_swing is not None:
        parts.append(float(np.clip(100.0 - max(0.0, sig_swing - 0.08) * 160.0, 20.0, 100.0)))
    if sig_timing is not None:
        parts.append(float(np.clip(100.0 - max(0.0, sig_timing - 45.0) * 0.25, 20.0, 100.0)))
    rep_score = int(round(float(np.mean(parts)))) if parts else None

    # Pin-Leave & Outcome Summary
    strikes = spares = opens = left_l = right_l = center_l = 0
    for t in all_throws:
        p = t.get("pins") or {}
        if p.get("counted"):
            lbl = str(p.get("result_label", ""))
            if "STRIKE" in lbl:
                strikes += 1
            elif "SPARE" in lbl:
                spares += 1
            else:
                opens += 1
                side = str(p.get("leave_side", ""))
                if "LEFT" in side:
                    left_l += 1
                elif "RIGHT" in side:
                    right_l += 1
                elif "CENTER" in side:
                    center_l += 1

    # Pick #1 Highest-Impact Bottleneck & USBC/Kegel Drill!
    if on_time_pct is not None and on_time_pct < 60 and len(timing_states) >= 2:
        bottleneck = f"Timing Spot only {on_time_pct:.0f}% on-time — sync your pushaway and slide foot first!"
        drill = {
            "name": "USBC 1-Step Timing Drill",
            "goal": "Stand 1.5 steps behind the foul line; push ball as slide foot starts. Pass goal: 4/5 On-Time releases.",
        }
    elif sig_arrow is not None and sig_arrow > 2.4:
        bottleneck = f"Arrow spread is ±{sig_arrow:.1f} boards (target ≤ ±1.8 bd) — tighten target focus!"
        drill = {
            "name": "5-Shot Target Arrow Mission",
            "goal": "Lock eyes strictly on your target arrow (never the pins!) — hit within ±2 boards on 4 of 5 throws.",
        }
    elif sig_swing is not None and sig_swing > 0.25:
        bottleneck = f"Swing-plane scatter ±{sig_swing:.2f} sw across throws — build repeatable arm slot!"
        drill = {
            "name": "Kegel Foul-Line Pendulum Drill",
            "goal": "Zero steps — stand in finish position at foul line and roll 5 pure gravity swings inside the green corridor.",
        }
    elif sig_drift is not None and sig_drift > 2.5:
        bottleneck = f"Approach drift varied by ±{sig_drift:.1f} boards (consistent drift is fine; variable drift hurts spares!)."
        drill = {
            "name": "Start-to-Slide Line Drill",
            "goal": "Walk straight toward your target dot — finish your slide shoe within ±1.5 boards 5 times in a row.",
        }
    elif (left_l + right_l) >= 2:
        dom = "RIGHT-side (corner)" if right_l >= left_l else "LEFT-side"
        bottleneck = f"Recurring {dom} pin leaves — spare conversions are your fastest +20 pin jump!"
        drill = {
            "name": "Low-Ball Corner Spare Game",
            "goal": "Practice shooting the 7-pin on Ball 1 and 10-pin on Ball 2 without guttering using the 3D Spare Sightline!",
        }
    else:
        bottleneck = "Balanced consistency across recent throws — keep stacking clean reps!"
        drill = {
            "name": "5-Shot Repeatability Challenge",
            "goal": "Keep arrow spread ≤ ±1.5 boards and hold your foul-line balance for 2 full seconds on 5 straight throws.",
        }

    # Build 3D Multi-Throw Ribbon Bundle (last 10 tracked ball trajectories for Three.js!)
    ribbons_3d: list[dict[str, Any]] = []
    med_arrow = float(np.median(arrows)) if arrows else 15.0
    for idx, t in enumerate(all_throws[:10]):
        b = t.get("ball") or {}
        p3 = b.get("path_3d")
        if b.get("tracked") and p3 and len(p3) >= 4:
            ab = float(b.get("arrow_board", 15.0))
            ribbons_3d.append({
                "label": f"{t.get('_filename', 'Throw')} #{t.get('throw_num', 1)}",
                "arrow_board": ab,
                "outlier": abs(ab - med_arrow) > 3.0,
                "hand": t.get("hand", "right"),
                "pts": p3,
            })

    return {
        "total_throws": len(all_throws),
        "repeatability_score": rep_score,
        "sigma_arrow_bd": round(sig_arrow, 2) if sig_arrow is not None else None,
        "sigma_drift_bd": round(sig_drift, 2) if sig_drift is not None else None,
        "sigma_swing_sw": round(sig_swing, 2) if sig_swing is not None else None,
        "sigma_timing_ms": round(sig_timing, 0) if sig_timing is not None else None,
        "avg_drift_bd": round(avg_drift, 1),
        "on_time_pct": on_time_pct,
        "bottleneck": bottleneck,
        "recommended_drill": drill,
        "ribbons_3d": ribbons_3d,
        "spare_summary": {
            "strikes": strikes,
            "spares": spares,
            "opens": opens,
            "left_leaves": left_l,
            "right_leaves": right_l,
            "center_leaves": center_l,
        },
    }
