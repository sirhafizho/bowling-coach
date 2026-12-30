"""CLI for analyzing bowling videos into slow-mo replays, visual breakdown sheets, and AI-ready JSON."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import cv2

from audio_engine import analyze_throw_audio, extract_mono_audio
from pose_engine import R_WRIST, extract_video_poses
from segmenter import segment_throws
from visualizer import (
    release_zoom_frame_indices,
    render_annotated_frame,
    render_contact_sheet,
    render_release_zoom_strip,
    render_telemetry_chart,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "models" / "pose_landmarker_full.task"
DEFAULT_OUTPUT = ROOT / "output"


def _encode_h264(raw_mp4: Path, final_mp4: Path) -> None:
    """Re-encode OpenCV output to browser/QuickTime-friendly H.264."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raw_mp4.replace(final_mp4)
        return
    cmd = [
        ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(raw_mp4),
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        "20",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(final_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0:
        raw_mp4.unlink(missing_ok=True)
    else:
        raw_mp4.replace(final_mp4)


def analyze_video(
    video_path: Path,
    output_root: Path = DEFAULT_OUTPUT,
    model_path: Path = DEFAULT_MODEL,
    force_single: bool = False,
    slowmo_factor: float = 0.25,
) -> Path:
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Pose model not found: {model_path}")

    print(f"[1/4] Running MediaPipe pose tracking on {video_path.name}...")
    poses, meta = extract_video_poses(video_path, model_path)
    detected_count = sum(1 for p in poses if p.detected)
    print(f"      Tracked {detected_count}/{len(poses)} frames @ {meta['fps']:.1f} fps ({meta['width']}x{meta['height']})")

    if detected_count < 6:
        raise RuntimeError("Could not reliably detect a bowler in this video. Check lighting & camera angle.")

    print("[2/4] Splitting throws & identifying 6 bowling phases...")
    segments = segment_throws(poses, meta["fps"], force_single=force_single)
    print(f"      Found {len(segments)} throw(s).")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = output_root / f"{stamp}_{video_path.stem}"
    session_dir.mkdir(parents=True, exist_ok=True)

    # Extract optional audio track for loft/thud + pin-crash ball speed telemetry
    audio_sr = 16000
    audio_wave = extract_mono_audio(video_path, sample_rate=audio_sr)

    # Second pass through video to render annotated slow-mo & capture key frames cleanly
    print("[3/4] Rendering slow-mo replays, hero screenshots, release zoom, contact sheets & telemetry...")
    cap = cv2.VideoCapture(str(video_path))
    scale = meta["scale"]
    proc_w, proc_h = meta["width"], meta["height"]
    out_fps = max(12.0, min(30.0, meta["fps"] * slowmo_factor))

    # Map frame_idx -> list of segments needing it (6 phases + 5 release micro-zoom frames)
    needed_key_frames: set[int] = set()
    zoom_specs_by_throw: dict[int, list[tuple[str, int]]] = {}
    for seg in segments:
        needed_key_frames.update(seg.phase_indices.values())
        z_specs = release_zoom_frame_indices(seg.phase_indices["RELEASE"], meta["fps"], len(poses))
        zoom_specs_by_throw[seg.throw_num] = z_specs
        for _, z_idx in z_specs:
            needed_key_frames.add(z_idx)

    writers: dict[int, tuple[cv2.VideoWriter, Path, Path]] = {}
    trails: dict[int, list[tuple[float, float, float]]] = {}
    key_raw_frames: dict[int, object] = {}

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    for seg in segments:
        raw_out = session_dir / f"_tmp_throw_{seg.throw_num}_slowmo.mp4"
        final_out = session_dir / f"throw_{seg.throw_num}_slowmo.mp4"
        writers[seg.throw_num] = (cv2.VideoWriter(str(raw_out), fourcc, out_fps, (proc_w, proc_h)), raw_out, final_out)
        trails[seg.throw_num] = []

    frame_idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if scale != 1.0:
            frame = cv2.resize(frame, (proc_w, proc_h), interpolation=cv2.INTER_AREA)

        if frame_idx in needed_key_frames:
            key_raw_frames[frame_idx] = frame.copy()

        pose = poses[frame_idx]
        for seg in segments:
            if seg.start_idx <= frame_idx <= seg.end_idx:
                if pose.detected and R_WRIST in pose.landmarks_px:
                    rw = pose.landmarks_px[R_WRIST]
                    trails[seg.throw_num].append((rw[0], rw[1], abs(pose.swing_plane_dev)))
                    if len(trails[seg.throw_num]) > 40:
                        trails[seg.throw_num] = trails[seg.throw_num][-40:]

                ann = render_annotated_frame(frame, pose, trails[seg.throw_num], seg, draw_hud=True)
                writers[seg.throw_num][0].write(ann)

                # Save crisp hero screenshot at RELEASE
                if frame_idx == seg.phase_indices["RELEASE"]:
                    cv2.imwrite(str(session_dir / f"throw_{seg.throw_num}_hero_release.png"), ann)

        frame_idx += 1

    cap.release()
    for throw_num, (writer, raw_out, final_out) in writers.items():
        writer.release()
        _encode_h264(raw_out, final_out)

    # Render contact sheets & telemetry charts + build JSON report
    report = {
        "analyzed_at": datetime.now().isoformat(timespec="seconds"),
        "bowler_profile": {"hand": "right", "style": "one-handed", "goal": "90-100 avg (anti-gutter)"},
        "video": meta,
        "throws": [],
    }

    for seg in segments:
        cs_path = session_dir / f"throw_{seg.throw_num}_contact_sheet.png"
        tel_path = session_dir / f"throw_{seg.throw_num}_telemetry.png"
        zoom_path = session_dir / f"throw_{seg.throw_num}_release_zoom.png"
        audio_info = analyze_throw_audio(audio_wave, audio_sr, seg.metrics["release_timestamp_s"])

        render_contact_sheet(key_raw_frames, poses, seg, cs_path)
        render_telemetry_chart(poses, seg, tel_path)
        render_release_zoom_strip(
            key_raw_frames,
            poses,
            seg,
            zoom_specs_by_throw[seg.throw_num],
            zoom_path,
            audio_info=audio_info,
        )

        report["throws"].append(
            {
                "throw_num": seg.throw_num,
                "start_s": round(poses[seg.start_idx].timestamp_s, 2),
                "end_s": round(poses[seg.end_idx].timestamp_s, 2),
                "overall_score": seg.overall_score,
                "grades": seg.grades,
                "metrics": seg.metrics,
                "audio": audio_info,
                "coaching_cues": seg.coaching_cues,
                "phases": {
                    name: poses[idx].to_summary()
                    for name, idx in seg.phase_indices.items()
                },
                "files": {
                    "slowmo_video": f"throw_{seg.throw_num}_slowmo.mp4",
                    "contact_sheet": f"throw_{seg.throw_num}_contact_sheet.png",
                    "release_zoom": f"throw_{seg.throw_num}_release_zoom.png",
                    "telemetry_chart": f"throw_{seg.throw_num}_telemetry.png",
                    "hero_release": f"throw_{seg.throw_num}_hero_release.png",
                },
            }
        )

    metrics_path = session_dir / "metrics.json"
    metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Maintain a convenient pointer to the latest session for OpenCode ("analyze my latest frame")
    latest_link = output_root / "LATEST"
    try:
        if latest_link.is_symlink() or latest_link.exists():
            latest_link.unlink()
        latest_link.symlink_to(session_dir.name)
    except OSError:
        pass

    print(f"[4/4] Done! Results saved to: {session_dir}\n")
    for t in report["throws"]:
        print(f"=== THROW #{t['throw_num']}  |  Anti-Gutter Score: {t['overall_score']}/100 ===")
        for key in ("swing_plane", "elbow_pendulum", "shoulder_level", "balance_follow"):
            g = t["grades"][key]
            print(f"  [{g['status']:6s}] {g['label']:16s} : {g['value']}  — {g['note']}")
        print("  Focus next frame:")
        for c in t["coaching_cues"]:
            print(f"    -> {c}")
        print()

    return session_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze a bowling video (RH 1H anti-gutter pipeline).")
    parser.add_argument("video", type=Path, help="Path to .mov or .mp4 bowling video")
    parser.add_argument("--single", action="store_true", help="Treat the entire clip as a single throw")
    parser.add_argument("--slowmo", type=float, default=0.25, help="Slow-motion speed factor (default: 0.25)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help="Output root directory")
    args = parser.parse_args()

    analyze_video(
        video_path=args.video,
        output_root=args.out,
        force_single=args.single,
        slowmo_factor=args.slowmo,
    )


if __name__ == "__main__":
    main()
