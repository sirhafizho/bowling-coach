"""Lightweight audio telemetry for bowling clips (release thud/loft + pin-crash ball speed)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Optional

import numpy as np


def extract_mono_audio(video_path: Path, sample_rate: int = 16000) -> Optional[np.ndarray]:
    """Decode mono float32 audio track from a video via ffmpeg. Returns None if no audio."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return None
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "pipe:1",
    ]
    res = subprocess.run(cmd, capture_output=True)
    if res.returncode != 0 or len(res.stdout) < 400:
        return None
    return np.frombuffer(res.stdout, dtype=np.float32)


def analyze_throw_audio(
    audio: Optional[np.ndarray],
    sample_rate: int,
    release_time_s: float,
) -> dict:
    """Analyze release thud (loft/drop) and pin-crash timing (estimated ball speed)."""
    if audio is None or len(audio) < sample_rate:
        return {"audio_available": False}

    total_s = len(audio) / sample_rate
    # Compute short-window RMS envelope (25ms windows, 10ms hop)
    win = max(1, int(sample_rate * 0.025))
    hop = max(1, int(sample_rate * 0.010))
    n_hops = max(1, (len(audio) - win) // hop)
    rms = np.empty(n_hops, dtype=np.float64)
    for i in range(n_hops):
        seg = audio[i * hop : i * hop + win]
        rms[i] = float(np.sqrt(np.mean(seg * seg) + 1e-12))

    times = (np.arange(n_hops) * hop + 0.5 * win) / sample_rate
    baseline_rms = float(np.percentile(rms, 35)) + 1e-6

    # 1. Release Thud / Loft check: 0.0s -> +0.60s after visual release
    thud_mask = (times >= release_time_s - 0.05) & (times <= release_time_s + 0.60)
    thud_ratio = 0.0
    thud_delay_s = None
    thud_flag = "SMOOTH"
    if np.any(thud_mask):
        sub_rms = rms[thud_mask]
        sub_t = times[thud_mask]
        pk = int(np.argmax(sub_rms))
        thud_ratio = float(sub_rms[pk] / baseline_rms)
        thud_delay_s = round(float(sub_t[pk] - release_time_s), 3)
        if thud_ratio >= 5.5:
            thud_flag = "LOUD_DROP_OR_LOFT"
        elif thud_ratio >= 3.2:
            thud_flag = "MILD_THUD"
        else:
            thud_flag = "SMOOTH_ROLL"

    # 2. Pin-crash detection: +1.5s -> +4.8s after release (covers ~8.5 mph to ~27 mph)
    pin_mask = (times >= release_time_s + 1.50) & (times <= min(total_s, release_time_s + 4.80))
    pin_detected = False
    pin_crash_s = None
    travel_s = None
    est_mph = None
    est_kmh = None
    pin_ratio = 0.0

    if np.any(pin_mask):
        sub_rms = rms[pin_mask]
        sub_t = times[pin_mask]
        pk = int(np.argmax(sub_rms))
        pin_ratio = float(sub_rms[pk] / baseline_rms)
        if pin_ratio >= 3.0:
            pin_detected = True
            pin_crash_s = round(float(sub_t[pk]), 3)
            # Ball travels ~60 ft from foul line to head pin
            travel_s = round(float(sub_t[pk] - release_time_s), 3)
            if 1.3 <= travel_s <= 5.0:
                ft_per_s = 60.0 / travel_s
                est_mph = round(ft_per_s * 0.681818, 1)
                est_kmh = round(est_mph * 1.60934, 1)

    return {
        "audio_available": True,
        "release_thud_ratio": round(thud_ratio, 2),
        "release_thud_delay_s": thud_delay_s,
        "release_sound_flag": thud_flag,
        "pin_crash_detected": pin_detected,
        "pin_crash_ratio": round(pin_ratio, 2),
        "pin_crash_timestamp_s": pin_crash_s,
        "lane_travel_time_s": travel_s,
        "est_ball_speed_mph": est_mph,
        "est_ball_speed_kmh": est_kmh,
        "audio_outcome_hint": "PIN_HIT" if pin_detected else "QUIET_OR_POSSIBLE_GUTTER",
    }
