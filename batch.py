"""Batch-analyze a folder of bowling clips in chronological order & build a session progression report."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from analyze import DEFAULT_OUTPUT, ROOT, analyze_video

VIDEO_EXTS = {".mov", ".mp4", ".m4v"}


def _video_timestamp(path: Path) -> tuple[float, str]:
    """Read recording creation_time via ffprobe when available, else file mtime."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        cmd = [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format_tags=creation_time",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        raw = res.stdout.strip()
        if raw:
            try:
                iso = raw.replace("Z", "+00:00")
                dt = datetime.fromisoformat(iso)
                return dt.timestamp(), dt.astimezone().strftime("%Y-%m-%d %H:%M:%S")
            except Exception:
                pass
    mtime = path.stat().st_mtime
    return mtime, datetime.fromtimestamp(mtime).strftime("%Y-%m-%d %H:%M:%S")


def _render_session_progression(throws_flat: list[dict], out_path: Path) -> None:
    if len(throws_flat) < 2:
        return

    xs = np.arange(1, len(throws_flat) + 1)
    scores = [t["overall_score"] for t in throws_flat]
    planes = [t["metrics"]["swing_plane_mean_abs_sw"] for t in throws_flat]
    elbows = [t["metrics"]["elbow_angle_mean_deg"] for t in throws_flat]
    labels = [f"C{t['clip_idx']}-T{t['throw_num']}" for t in throws_flat]

    plt.style.use("dark_background")
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.2), sharex=True, facecolor="#0D1117")
    fig.subplots_adjust(hspace=0.28, top=0.89, bottom=0.11, left=0.09, right=0.96)
    fig.suptitle(
        f"Bowling Practice Session Progression  ({len(throws_flat)} Throws Tracked)",
        fontsize=15,
        fontweight="bold",
        color="#F0F6FC",
        x=0.09,
        ha="left",
    )

    # 1. Overall Form Score
    ax0 = axes[0]
    ax0.set_facecolor("#161B22")
    ax0.axhspan(80, 100, color="#10B981", alpha=0.14, label="Target Consistency Zone (80+)")
    ax0.plot(xs, scores, marker="o", color="#22D3EE", linewidth=2.4, markersize=6)
    ax0.set_ylim(20, 105)
    ax0.set_ylabel("Form Score\n(0–100)", color="#CBD5E1")
    ax0.set_title("1. Anti-Gutter Form Score Across Session", loc="left", fontsize=11, color="#E2E8F0")
    ax0.grid(color="#30363D", linestyle=":", linewidth=0.8)
    ax0.legend(loc="lower right", frameon=True, facecolor="#0D1117", edgecolor="#30363D", fontsize=9)

    # 2. Swing Plane Deviation (lower is straighter)
    ax1 = axes[1]
    ax1.set_facecolor("#161B22")
    ax1.axhspan(0, 0.24, color="#10B981", alpha=0.14, label="Straight Pendulum Zone (≤0.24 sw)")
    ax1.plot(xs, planes, marker="o", color="#F59E0B", linewidth=2.4, markersize=6)
    ax1.set_ylabel("Swing Plane Dev\n(shoulder-widths)", color="#CBD5E1")
    ax1.set_title("2. Right-Arm Swing Plane Deviation (Lower = Straighter)", loc="left", fontsize=11, color="#E2E8F0")
    ax1.grid(color="#30363D", linestyle=":", linewidth=0.8)
    ax1.legend(loc="upper right", frameon=True, facecolor="#0D1117", edgecolor="#30363D", fontsize=9)

    # 3. Elbow Angle
    ax2 = axes[2]
    ax2.set_facecolor("#161B22")
    ax2.axhspan(150, 180, color="#10B981", alpha=0.14, label="Relaxed Pendulum Zone (150°–180°)")
    ax2.plot(xs, elbows, marker="o", color="#A78BFA", linewidth=2.4, markersize=6)
    ax2.set_ylim(100, 185)
    ax2.set_ylabel("Elbow Angle\n(degrees)", color="#CBD5E1")
    ax2.set_xlabel("Chronological Throw (Clip#-Throw#)", color="#CBD5E1")
    ax2.set_title("3. Mean Elbow Straightness During Swing", loc="left", fontsize=11, color="#E2E8F0")
    ax2.set_xticks(xs)
    ax2.set_xticklabels(labels, rotation=45 if len(labels) > 10 else 0, ha="right" if len(labels) > 10 else "center", fontsize=9)
    ax2.grid(color="#30363D", linestyle=":", linewidth=0.8)
    ax2.legend(loc="lower right", frameon=True, facecolor="#0D1117", edgecolor="#30363D", fontsize=9)

    for ax in axes:
        for spine in ax.spines.values():
            spine.set_color("#30363D")

    fig.savefig(str(out_path), dpi=160, facecolor="#0D1117")
    plt.close(fig)


def run_batch(input_dir: Path, force_single: bool = False) -> Path:
    clips = [p for p in input_dir.iterdir() if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in VIDEO_EXTS]
    if not clips:
        raise FileNotFoundError(f"No .mov/.mp4 clips found in {input_dir}")

    # Sort chronologically by video creation timestamp
    timed = [(p, *_video_timestamp(p)) for p in clips]
    timed.sort(key=lambda item: (item[1], item[0].name))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = DEFAULT_OUTPUT / f"session_{stamp}"
    session_dir.mkdir(parents=True, exist_ok=True)

    print(f"Found {len(timed)} clips in {input_dir} (sorted chronologically). Output -> {session_dir}\n")

    summary = {
        "session_created_at": datetime.now().isoformat(timespec="seconds"),
        "source_dir": str(input_dir),
        "clips": [],
    }
    throws_flat: list[dict] = []

    for clip_idx, (clip_path, ts_epoch, ts_str) in enumerate(timed, start=1):
        print(f"--- Clip {clip_idx}/{len(timed)}: {clip_path.name} (recorded {ts_str}) ---")
        try:
            clip_out = analyze_video(clip_path, output_root=session_dir, force_single=force_single)
            metrics_data = json.loads((clip_out / "metrics.json").read_text(encoding="utf-8"))
            summary["clips"].append(
                {
                    "clip_idx": clip_idx,
                    "filename": clip_path.name,
                    "recorded_at": ts_str,
                    "output_folder": clip_out.name,
                    "throws": metrics_data["throws"],
                }
            )
            for t in metrics_data["throws"]:
                throws_flat.append(
                    {
                        "clip_idx": clip_idx,
                        "filename": clip_path.name,
                        "recorded_at": ts_str,
                        "throw_num": t["throw_num"],
                        "overall_score": t["overall_score"],
                        "metrics": t["metrics"],
                        "grades": t["grades"],
                    }
                )
        except Exception as exc:
            print(f"  [WARN] Skipped {clip_path.name}: {exc}\n")
            summary["clips"].append(
                {
                    "clip_idx": clip_idx,
                    "filename": clip_path.name,
                    "recorded_at": ts_str,
                    "error": str(exc),
                }
            )

    (session_dir / "session_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _render_session_progression(throws_flat, session_dir / "session_progression.png")

    latest_session = DEFAULT_OUTPUT / "LATEST_SESSION"
    try:
        if latest_session.is_symlink() or latest_session.exists():
            latest_session.unlink()
        latest_session.symlink_to(session_dir.name)
    except OSError:
        pass

    print(f"\nBatch complete! Summary saved to: {session_dir / 'session_summary.json'}")
    if (session_dir / "session_progression.png").exists():
        print(f"Progression chart saved to:       {session_dir / 'session_progression.png'}")
    return session_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch-analyze all bowling clips in chronological order.")
    parser.add_argument("dir", type=Path, nargs="?", default=ROOT / "inbox", help="Folder containing .mov/.mp4 clips (default: ./inbox)")
    parser.add_argument("--single", action="store_true", help="Treat each clip as a single throw")
    args = parser.parse_args()
    run_batch(args.dir, force_single=args.single)


if __name__ == "__main__":
    main()
