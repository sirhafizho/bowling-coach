"""Multi-style bowling biomechanics profiles: Right/Left-Handed × 1H Straight, 1H Hook (Spin), and 2-Handed."""

from __future__ import annotations

from dataclasses import dataclass


VALID_STYLES = ("1h_straight", "1h_hook", "2h")
VALID_HANDS = ("right", "left")


@dataclass(frozen=True)
class StyleProfile:
    style_id: str
    name: str
    short_label: str
    summary: str
    # Swing corridor abs mean thresholds (in shoulder-widths)
    plane_green: float
    plane_yellow: float
    # Throwing elbow angle (degrees) — note: 2H intentionally bends elbow to cup/cradle ball!
    elbow_ideal_min: float
    elbow_ideal_max: float
    elbow_warn_min: float
    elbow_warn_max: float
    # Shoulder / spine side tilt at release (abs degrees toward ball side)
    tilt_ideal_min: float
    tilt_ideal_max: float
    tilt_warn_max: float
    # Balance & follow-through targets
    head_green: float
    head_yellow: float
    ft_green: float
    ft_yellow: float
    # Expected ball hook movement (boards toward pocket, positive = hooks toward pocket)
    expected_hook_min: float
    expected_hook_max: float
    # Off-hand guidance (used for 2-handed)
    uses_two_hands: bool = False
    offhand_green_sw: float = 0.55
    offhand_yellow_sw: float = 0.80


PROFILES: dict[str, StyleProfile] = {
    "1h_straight": StyleProfile(
        style_id="1h_straight",
        name="1-Handed Straight",
        short_label="1H Straight",
        summary="Classic relaxed pendulum swing for house balls or straight spare/beginner play.",
        plane_green=0.24,
        plane_yellow=0.40,
        elbow_ideal_min=155.0,
        elbow_ideal_max=180.0,
        elbow_warn_min=138.0,
        elbow_warn_max=180.0,
        tilt_ideal_min=0.0,
        tilt_ideal_max=14.0,
        tilt_warn_max=22.0,
        head_green=0.35,
        head_yellow=0.60,
        ft_green=0.10,
        ft_yellow=-0.10,
        expected_hook_min=-3.0,
        expected_hook_max=4.0,
        uses_two_hands=False,
    ),
    "1h_hook": StyleProfile(
        style_id="1h_hook",
        name="1-Handed Hook (Spin)",
        short_label="1H Hook / Spin",
        summary="Modern reactive-ball release with athletic spine tilt, slight inside-out slot, and wrist uncupping.",
        plane_green=0.34,
        plane_yellow=0.54,
        elbow_ideal_min=140.0,
        elbow_ideal_max=176.0,
        elbow_warn_min=122.0,
        elbow_warn_max=180.0,
        tilt_ideal_min=6.0,
        tilt_ideal_max=24.0,
        tilt_warn_max=34.0,
        head_green=0.40,
        head_yellow=0.68,
        ft_green=0.15,
        ft_yellow=-0.05,
        expected_hook_min=4.0,
        expected_hook_max=16.0,
        uses_two_hands=False,
    ),
    "2h": StyleProfile(
        style_id="2h",
        name="2-Handed (No-Thumb)",
        short_label="2-Handed",
        summary="Two-handed no-thumb power release: deep spine tilt, cupped bent elbow, guide hand staying with the ball until release.",
        plane_green=0.42,
        plane_yellow=0.65,
        elbow_ideal_min=92.0,
        elbow_ideal_max=150.0,
        elbow_warn_min=75.0,
        elbow_warn_max=166.0,
        tilt_ideal_min=14.0,
        tilt_ideal_max=38.0,
        tilt_warn_max=48.0,
        head_green=0.50,
        head_yellow=0.80,
        ft_green=0.10,
        ft_yellow=-0.10,
        expected_hook_min=6.0,
        expected_hook_max=22.0,
        uses_two_hands=True,
        offhand_green_sw=0.55,
        offhand_yellow_sw=0.82,
    ),
}


def normalize_style(style: str | None) -> str:
    s = (style or "1h_straight").strip().lower()
    return s if s in PROFILES else "1h_straight"


def normalize_hand(hand: str | None) -> str:
    h = (hand or "right").strip().lower()
    return h if h in VALID_HANDS else "right"


def get_profile(style: str | None) -> StyleProfile:
    return PROFILES[normalize_style(style)]


def grade_throw_for_style(
    metrics: dict,
    style: str = "1h_straight",
    hand: str = "right",
) -> tuple[dict, int]:
    """
    Grade a throw's biomechanics using style-appropriate targets (1H Straight, 1H Hook, or 2-Handed).
    Returns (grades_dict, overall_score_0_to_100).
    """
    prof = get_profile(style)
    hand = normalize_hand(hand)
    arm_word = "right" if hand == "right" else "left"
    off_word = "left" if hand == "right" else "right"

    sp_abs = float(metrics.get("swing_plane_mean_abs_sw", 0.0))
    sp_worst = float(metrics.get("swing_plane_worst_signed_sw", 0.0))
    sp_dir = str(metrics.get("swing_plane_direction", "on-plane"))
    elb_mean = float(metrics.get("elbow_angle_mean_deg", 165.0))
    elb_min = float(metrics.get("elbow_angle_min_deg", 150.0))
    tilt_abs = abs(float(metrics.get("shoulder_tilt_release_deg", 0.0)))
    tilt_raw = float(metrics.get("shoulder_tilt_release_deg", 0.0))
    head_b = float(metrics.get("head_bounce_sw", 0.0))
    ft_h = float(metrics.get("follow_through_height_sw", 0.0))
    off_dist = metrics.get("off_hand_dist_downswing_sw")

    # 1. SWING PLANE / SLOT
    if sp_abs <= prof.plane_green:
        sp_st, sp_sc = "GREEN", 95
        sp_note = (
            "Compact tucked 2H swing slot — clean path into the lane"
            if prof.uses_two_hands
            else "Clean inside-out slot — great hook setup"
            if prof.style_id == "1h_hook"
            else "Straight pendulum right under shoulder"
        )
    elif sp_abs <= prof.plane_yellow:
        sp_st, sp_sc = "YELLOW", 70
        sp_note = f"Slight {sp_dir} drift ({sp_worst:+.2f} sw) — tighten path past hip"
    else:
        sp_st, sp_sc = "RED", 35
        sp_note = f"Swinging {sp_dir} ({sp_worst:+.2f} sw) — pulls ball off target line"

    # 2. ELBOW / CUP MECHANICS (style-specific!)
    if prof.uses_two_hands:
        # 2-handed SHOULD bend elbow to cup under the ball, plus keep off-hand supporting!
        elb_ok = prof.elbow_ideal_min <= elb_mean <= prof.elbow_ideal_max
        elb_warn = prof.elbow_warn_min <= elb_mean <= prof.elbow_warn_max
        if elb_ok:
            el_st, el_sc = "GREEN", 95
            el_note = f"Strong 2H elbow cup ({elb_mean:.0f}°) — stays under the ball for revs"
        elif elb_warn:
            el_st, el_sc = "YELLOW", 72
            el_note = (
                "Arm slightly too straight for 2H — bend elbow slightly to stay underneath"
                if elb_mean > prof.elbow_ideal_max
                else "Very tight elbow tuck — extend smoothly through release"
            )
        else:
            el_st, el_sc = "RED", 42
            el_note = (
                "Throwing arm locked straight — bend elbow to cup ball in 2H downswing"
                if elb_mean > prof.elbow_warn_max
                else "Over-cramped elbow — let swing flow forward toward target"
            )
        # Factor off-hand support into 2H note if measured
        if off_dist is not None and off_dist > prof.offhand_yellow_sw:
            el_st = "YELLOW" if el_st == "GREEN" else el_st
            el_sc = min(el_sc, 68)
            el_note = f"{off_word.title()} guide hand separated early ({off_dist:.2f} sw) — keep both hands on ball until release"
    else:
        if prof.elbow_ideal_min <= elb_mean <= prof.elbow_ideal_max:
            el_st, el_sc = "GREEN", 95
            el_note = (
                "Clean athletic load & uncup through release"
                if prof.style_id == "1h_hook"
                else "Relaxed straight pendulum arm"
            )
        elif prof.elbow_warn_min <= elb_mean <= prof.elbow_warn_max:
            el_st, el_sc = "YELLOW", 68
            el_note = (
                f"Noticeable elbow bend ({elb_mean:.0f}°) — uncup smoothly at the bottom"
                if prof.style_id == "1h_hook"
                else "Moderate elbow bend — let gravity swing the ball"
            )
        else:
            el_st, el_sc = "RED", 35
            el_note = f"Heavy muscling/pulling ({elb_mean:.0f}°) — relax {arm_word} arm & trust gravity"

    # 3. SPINE / SHOULDER TILT (SIGNED! Positive = leaning toward throwing arm / hip clearance; negative = leaning away!)
    if prof.style_id == "1h_straight":
        # Straight bowlers want level shoulders in EITHER direction (|tilt| <= 14°)
        if tilt_abs <= prof.tilt_ideal_max:
            sh_st, sh_sc = "GREEN", 95
            sh_note = "Level, balanced shoulders at the foul line"
        elif tilt_abs <= prof.tilt_warn_max:
            sh_st, sh_sc = "YELLOW", 66
            sh_note = f"Slight shoulder tilt ({tilt_raw:+.1f}°) — keep chest square to target"
        else:
            sh_st, sh_sc = "RED", 35
            sh_note = f"Big shoulder collapse ({tilt_raw:+.1f}°) — slows steps & hurts accuracy"
    else:
        # 1H Hook & 2-Handed REQUIRE positive spine tilt toward throwing side to clear hip!
        if prof.tilt_ideal_min <= tilt_raw <= prof.tilt_ideal_max:
            sh_st, sh_sc = "GREEN", 95
            sh_note = (
                f"Ideal 2H spine tilt ({tilt_raw:+.1f}°) — clears hip cleanly for high rev rate"
                if prof.uses_two_hands
                else f"Athletic spine tilt ({tilt_raw:+.1f}°) — great hip clearance for hook release"
            )
        elif tilt_raw < -6.0:
            sh_st, sh_sc = "RED", 38
            sh_note = f"Leaning AWAY from ball ({tilt_raw:+.1f}°) — tilt toward {arm_word} side to clear hip"
        elif tilt_raw < prof.tilt_ideal_min:
            sh_st, sh_sc = "YELLOW", 74
            sh_note = f"Slightly upright ({tilt_raw:+.1f}°) for {prof.short_label} — add gentle tilt toward {arm_word} side"
        elif tilt_raw <= prof.tilt_warn_max:
            sh_st, sh_sc = "YELLOW", 66
            sh_note = f"Tilt slightly steep ({tilt_raw:+.1f}°) — keep chest stable through release"
        else:
            sh_st, sh_sc = "RED", 35
            sh_note = f"Over-collapsing {arm_word} side ({tilt_raw:+.1f}°) — stabilize your base at the foul line"

    # 4. BALANCE & FOLLOW-THROUGH
    if head_b <= prof.head_green and ft_h >= prof.ft_green:
        bf_st, bf_sc = "GREEN", 95
        bf_note = "Quiet head + tall follow-through toward target"
    elif head_b <= prof.head_yellow and ft_h >= prof.ft_yellow:
        bf_st, bf_sc = "YELLOW", 70
        bf_note = "Keep head steadier and finish hand higher past shoulder"
    else:
        bf_st, bf_sc = "RED", 40
        bf_note = "Head bobbing or short follow-through — post your shot at the foul line"

    overall = int(round(0.38 * sp_sc + 0.24 * el_sc + 0.20 * sh_sc + 0.18 * bf_sc))

    grades = {
        "swing_plane": {
            "label": "2H SWING SLOT" if prof.uses_two_hands else "SWING PLANE",
            "status": sp_st,
            "value": f"{sp_abs:.2f} sw ({sp_dir})",
            "note": sp_note,
        },
        "elbow_pendulum": {
            "label": "2H CUP & GUIDE" if prof.uses_two_hands else ("ELBOW LOAD" if prof.style_id == "1h_hook" else "ELBOW PENDULUM"),
            "status": el_st,
            "value": (
                f"{elb_mean:.0f}° cup" + (f" | guide {off_dist:.2f} sw" if off_dist is not None else "")
                if prof.uses_two_hands
                else f"{elb_mean:.0f}° avg (min {elb_min:.0f}°)"
            ),
            "note": el_note,
        },
        "shoulder_level": {
            "label": "SPINE TILT" if prof.style_id != "1h_straight" else "SHOULDER LEVEL",
            "status": sh_st,
            "value": f"{tilt_raw:+.1f}° at release",
            "note": sh_note,
        },
        "balance_follow": {
            "label": "BALANCE & FOLLOW",
            "status": bf_st,
            "value": f"head {head_b:.2f} sw | FT {ft_h:+.2f}",
            "note": bf_note,
        },
    }
    return grades, overall
