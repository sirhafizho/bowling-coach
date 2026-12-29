"""Auto-watch inbox/ or ~/Downloads for AirDropped iPhone bowling videos and analyze them immediately."""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from analyze import DEFAULT_OUTPUT, ROOT, analyze_video

VIDEO_EXTS = {".mov", ".mp4", ".m4v"}


def _wait_for_complete_file(path: Path, stable_checks: int = 3, interval_s: float = 0.6) -> bool:
    last_size = -1
    stable = 0
    for _ in range(60):
        if not path.exists():
            return False
        size = path.stat().st_size
        if size > 0 and size == last_size:
            stable += 1
            if stable >= stable_checks:
                return True
        else:
            stable = 0
            last_size = size
        time.sleep(interval_s)
    return path.exists() and path.stat().st_size > 0


class BowlingDropHandler(FileSystemEventHandler):
    def __init__(self, open_results: bool = True, force_single: bool = False) -> None:
        self.open_results = open_results
        self.force_single = force_single
        self._seen: set[str] = set()

    def _maybe_process(self, src_path: str) -> None:
        p = Path(src_path)
        if p.name.startswith(".") or p.suffix.lower() not in VIDEO_EXTS:
            return
        key = str(p.resolve())
        if key in self._seen:
            return
        self._seen.add(key)

        print(f"\n[WATCH] New clip detected: {p.name} — waiting for AirDrop/copy to finish...")
        if not _wait_for_complete_file(p):
            print(f"[WATCH] Skipped incomplete file: {p.name}")
            return

        try:
            out_dir = analyze_video(p, output_root=DEFAULT_OUTPUT, force_single=self.force_single)
            if self.open_results:
                sheet = out_dir / "throw_1_contact_sheet.png"
                if sheet.exists():
                    subprocess.run(["open", str(sheet)], check=False)
        except Exception as exc:
            print(f"[WATCH] Error analyzing {p.name}: {exc}")

    def on_created(self, event) -> None:
        if not event.is_directory:
            self._maybe_process(event.src_path)

    def on_moved(self, event) -> None:
        if not event.is_directory:
            self._maybe_process(event.dest_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Watch for AirDropped bowling clips and auto-analyze.")
    parser.add_argument("--downloads", action="store_true", help="Watch ~/Downloads (great for direct iPhone AirDrop)")
    parser.add_argument("--dir", type=Path, default=None, help="Custom directory to watch (default: ./inbox)")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open the contact sheet in Preview")
    parser.add_argument("--single", action="store_true", help="Force single-throw mode per clip")
    args = parser.parse_args()

    watch_dir = Path.home() / "Downloads" if args.downloads else (args.dir or (ROOT / "inbox"))
    watch_dir.mkdir(parents=True, exist_ok=True)

    print("============================================================")
    print("  BOWLING COACH CV — AUTO-WATCHER (RIGHT-HANDED 1H)")
    print(f"  Watching: {watch_dir}")
    print("  AirDrop a .mov/.mp4 clip from your iPhone -> instant breakdown!")
    print("  Press Ctrl+C to stop.")
    print("============================================================\n")

    handler = BowlingDropHandler(open_results=not args.no_open, force_single=args.single)
    observer = Observer()
    observer.schedule(handler, str(watch_dir), recursive=False)
    observer.start()
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()


if __name__ == "__main__":
    main()
