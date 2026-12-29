# Bowling Coach AI 🎳🧊

**Local, open-source Computer Vision + 3D Biomechanics Bowling Coach** that turns any phone clip recorded behind the bowler into instant coaching feedback in **~7–10 seconds** — completely offline on your laptop.

Built with **MediaPipe Pose**, **OpenCV**, **FastAPI**, **FFmpeg hardware acceleration** (Apple Silicon VideoToolbox + cross-platform `libx264`), and an interactive **Three.js 3D Real-Throw-vs-Ideal-Ghost Simulator**.

---

## Features

- **Multi-Style & Ambidextrous Coaching (6 Bowler Profiles)** — switch live between **Right-Handed (RH)** or **Left-Handed (LH)** and **3 distinct biomechanics styles**:
  | Style | Swing Corridor | Elbow / Cup Mechanics | Spine / Shoulder Tilt | Ball Shape Expectation |
  |---|---|---|---|---|
  | **1-Handed Straight** *(Beginner / House Ball)* | Tight straight pendulum (`≤ 0.24 sw`) | Straight relaxed pendulum (`155–180°`) | Level shoulders (`≤ 14°`) | Straight line (`-3..+4` boards) |
  | **1-Handed Hook / Spin** *(Reactive Ball)* | Athletic inside-out slot (`≤ 0.34 sw`) | Slight load & uncup (`140–176°`) | Healthy hip-clearance tilt (`6–24°`) | Controlled hook (`+4..+16` boards) |
  | **2-Handed (No-Thumb)** *(Belmonte / High-Rev)* | Compact tucked slot (`≤ 0.42 sw`) | **Bent cupped elbow (`92–150°`)** + guide-hand timing | Deep power spine tilt (`14–38°`) | Sweeping backend hook (`+6..+22` boards) |
- **Unified Web UI + Embedded 3D Form Simulator (`http://localhost:8765`)**:
  - Toggle **`🎬 2D Replay`** ↔ **`🧊 3D vs Ghost`** inline on every throw, or jump to the full **`3D Form Simulator`** tab.
  - **Anchored Dynamic Time Warping (DTW)** + Gaussian & Catmull-Rom 3D spline smoothing aligns your real MediaPipe 3D pose frame-for-frame against the style-matched translucent green **Ideal Ghost** (including 1H Straight, 1H Hook, and 2-Handed Ghosts — mirrored for Lefties!).
  - Live **Wrist Drift vs. Ghost (cm / inches)** readout + **Overlaid / Side-by-Side** comparison mode.
- **Ball Trajectory + Arrow Board (1–39) Tracker (`ball_tracker.py`)**:
  - Auto-estimates the lane trapezoid from dark gutter rails, filters out maple wood & dark clothing, renders a glowing neon curve down the lane, and reports **Arrow Crossed** + **Entry Board** + **Hook Movement** (automatically mirrored for Left-Handed board numbering!).
- **Active-Lane Pin Counter & Spare-Leave Detector (`pin_counter.py`)**:
  - Auto-locates your single active lane's dark pinsetter pit (ignoring neighbor lanes & lane-floor glare), removes bowler occlusion via pose-masked frame compositing, counts pins knocked down, detects leave side (`LEFT / CENTER / RIGHT`), and gives an instant diagonal spare tip + Before/After zoomed pin-deck PNG.
- **Lane Audio Telemetry (`audio_engine.py`)**:
  - Detects smooth quiet rolls vs. loud release drops/lofts, pin crashes, and estimates ball speed (MPH).
- **±100ms Hand Release Micro-Zoom & 6-Phase Breakdown Sheet**:
  - Automatically zooms in on the throwing hand at `-100ms`, `0ms (Release)`, and `+100ms` plus a 6-phase contact sheet (`Setup → Pushaway → Backswing → Downswing → Release → Follow-Through`).
- **In-App AI Coach Chat (Offline or API)**:
  - Works **100% offline** with local [Ollama](https://ollama.com/) (`qwen3:1.7b`, `llama3.2`, etc.) or with any **OpenAI-compatible API** (OpenAI, OpenRouter, Gemini, Groq, LM Studio) via `.env`.
  - Can directly control the 3D simulator camera & playback phase (`[CAM:side]`, `[JUMP:release]`, `[SPLIT:on]`).

---

## Quick Start

### Prerequisites
- **Python 3.10+**
- **FFmpeg** (`brew install ffmpeg` on macOS, `sudo apt install ffmpeg` on Ubuntu/Debian, or `winget install Gyan.FFmpeg` on Windows)

### Install & Run
```bash
git clone https://github.com/sirhafizho/bowling-coach.git
cd bowling-coach

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# (Optional) Pre-download the lightweight ~6 MB MediaPipe Pose model (also auto-downloads on first run)
python setup_models.py

# Launch the unified Live Coach + 3D Form Simulator web app
python web_app.py
```

Open **`http://localhost:8765`** in your browser!
1. Pick your **Style** (`1H Straight`, `1H Hook`, or `2-Handed`) and **Handedness** (`RH` / `LH`) in the top bar.
2. Drag & drop any `.mov` / `.mp4` bowling clip (or AirDrop directly to `~/Downloads` on macOS for auto-loading!).
3. Review your slow-mo CV replay, glowing ball curve, pin deck counter, hand release zoom, and **3D Real-vs-Ghost** comparison in seconds.

### Optional: AI Coach Chat Setup
All computer vision, ball tracking, pin counting, and 3D replays run **100% locally with zero API keys**. To enable the floating **AI Coach Chat** drawer:
```bash
cp .env.example .env
# Either install Ollama locally (`ollama pull qwen3:1.7b`) OR set OPENAI_API_KEY in `.env`
```

---

## CLI Usage (Batch / Single Clip)

```bash
# Deep single-clip analysis + contact sheet + telemetry chart
python analyze.py path/to/throw.mov

# Extract a standalone DTW-aligned 3D pose JSON for the Three.js simulator
python extract_3d_pose.py path/to/throw.mov -o 3d-sim/real_throws/my_throw.json
```

---

## Best Camera / Tripod Placement (Posture + Ball + Pins Together)

For the cleanest skeleton tracking, ball arrow curve, and unobstructed pin-deck counting in a single clip:
- **Horizontal:** Place the tripod **~1 foot (30–40 cm) behind and slightly to your throwing-arm side**, aimed straight down your lane.
- **Height:** Set the phone at **chest-to-shoulder height (~1.3–1.5 m)** angled slightly downward over your shoulder — keeps your back posture, swing slot, rolling ball over the arrows, and all 10 pins clearly in frame.
- **Recording:** **1080p @ 60fps** gives crisp hand-release zoom frames and fast ~6–10s processing.

---

## Architecture

```text
bowling-coach/
├── web_app.py          # FastAPI server, SSE live progress, Downloads auto-watcher & AI chat API
├── fast_pipeline.py    # Hardware-accelerated decode/encode + MediaPipe Lite live pipeline
├── styles.py           # 6 bowler biomechanics profiles (RH/LH × 1H Straight, 1H Hook, 2-Handed)
├── pose_engine.py      # MediaPipe Pose Landmarker + throwing-arm & 2H guide-hand metrics
├── segmenter.py        # Throw windowing, 6-phase detection & style-aware grading
├── ball_tracker.py     # Lane gutter trapezoid homography, ball curve & Board 1–39 arrow tracker
├── pin_counter.py      # Pose-masked single-lane pinsetter pit auto-locator & spare-leave detector
├── audio_engine.py     # Release thud/drop detection, pin-crash timing & speed estimation
├── extract_3d_pose.py  # MediaPipe world-landmark 3D extraction + Anchored DTW + Gaussian smoothing
├── visualizer.py       # ±100ms release hand micro-zoom, 6-phase contact sheet & telemetry plots
├── setup_models.py     # On-demand MediaPipe .task model downloader
├── static/index.html   # Unified dark-mode Live Coach + embedded 3D Web UI
└── 3d-sim/index.html   # Offline Three.js 3D Bowling Form Simulator (1H Straight / 1H Hook / 2H Ghosts)
```

---

## License

MIT License — see [LICENSE](LICENSE).
