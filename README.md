# Bowling Coach AI 🎳🧊

**Local, open-source Computer Vision + 3D Biomechanics Bowling Coach** that turns any phone clip recorded behind the bowler into instant coaching feedback in **~7–10 seconds** — completely offline on your laptop.

Built with **MediaPipe Pose & Hand Landmarker**, **OpenCV**, **FastAPI**, **FFmpeg hardware acceleration** (Apple Silicon VideoToolbox + cross-platform `libx264`), and an interactive **Three.js 3D Form & Spare Simulator**.

---

## Features

- **Multi-Style & Ambidextrous Coaching (6 Bowler Profiles)** — switch live between **Right-Handed (`RH`)** or **Left-Handed (`LH`)** and **3 distinct biomechanics styles** (with instant live re-grading!):
  | Style | Swing Slot | 3D Elbow / Cup Mechanics | Signed Spine Tilt | 3D Ideal & Mistake Demos |
  |---|---|---|---|---|
  | **1-Handed Straight** *(Beginner / House Ball)* | Tight straight pendulum (`≤ 0.24 sw`) | True 3D straight pendulum (`155–180°`) | Level shoulders (`|tilt| ≤ 14°`) | Straight Ideal vs. Collapsing Wide Flare |
  | **1-Handed Hook / Spin** *(Reactive Ball)* | Inside-out slot (`≤ 0.34 sw`) | Slight load & uncup (`140–176°`) | Positive hip-clearance tilt (`+6..+24°`) | Hook Ideal vs. "Suitcasing / Chicken-Wing" |
  | **2-Handed (No-Thumb)** *(Belmonte / High-Rev)* | Compact tucked slot (`≤ 0.42 sw`) | **Bent cupped elbow (`92–150°`)** + guide-hand timing | Deep power tilt (`+14..+38°`) | 2H Ideal vs. Popping Up + Early Guide-Hand Drop |
- **Consistency & Repeatability Engine ("Shot Dispersion Fingerprint")**:
  - Measures session-wide variance across throws (`σ_arrow`, `σ_drift`, `σ_swing`, `σ_timing`) → **0–100 Repeatability Score**, pinpoints your #1 variance bottleneck, prescribes an evidence-based **USBC/Kegel Drill** (1-Step Timing Drill, Foul-Line Pendulum Drill, 5-Shot Target Mission, Low-Ball Corner Game), and renders a **3D Multi-Throw Ribbon Bundle** down the Three.js lane!
- **Style-Aware 3D Spare Shooting System (3-6-9 / Diagonal / 2H Cross-Lane)**:
  - Interactive 10-pin triangle calculator computes your exact **Stand Board → Target Arrow → Key Pin**, automatically adjusted for your **measured personal approach drift** — and projects a **Bowler's-Eye 3D Laser Sightline** right onto the Three.js lane!
- **Approach Timing, Mark Baker's "Timing Spot" & "Post Your Shot" Balance Hold**:
  - Checks whether your ball arrives **EARLY / ON-TIME / LATE** when your slide foot locks in, tracks approach lateral drift in boards, and verifies foul-line balance hold after release.
- **"My Best Throw vs. Latest Throw" 3D Ghost + Anchored DTW**:
  - Star (`⭐`) any throw as your Personal Reference and overlay your latest throw directly against **your own best 3D skeleton** (translucent cyan) OR the style-matched **Ideal Ghost** (translucent green), smoothed with a zero-phase **Savitzky-Golay filter** + **Catmull-Rom 3D splines**.
- **Universal Ball Trajectory + Optical Speed & Breakpoint Tracker (`ball_tracker.py`)**:
  - Uses **CIE Lab luminance + chroma differencing** against an empty-lane median — tracks **black/charcoal, white/pearl, orange/gold, and vivid colored balls** cleanly, projects the **bottom-center contact point** `(cx, y_max)` to eliminate radius parallax, and reports **Arrow Crossed (Board 1–39, RH/LH mirrored)**, **Breakpoint Board & Distance (ft)**, **Entry Angle**, **True Backend Hook**, and **Optical Ball Speed (MPH)**!
- **Wrist-Cropped Hand Landmarker at `±100ms` Release (`release_hand.py`)**:
  - Crops a tight `256×256` ROI around the throwing wrist at release to measure **Wrist Cup Angle**, **Behind/Under vs. On-Top ("Suitcasing")**, and **Axis Rotation Proxy**.
- **Sweep-Bar-Safe Active-Lane Pin Counter (`pin_counter.py`)**:
  - Auto-locates your single active lane's dark pinsetter pit (blocking neighbor-lane hijacks and pinsetter sweep-bar false strikes), removes bowler occlusion via pose-masked frame compositing, counts knocked/remaining pins, and links directly into the 3D Spare Sightline.
- **Hands-Free Alley Audio Cues + Offline/API AI Coach Chat**:
  - Optional browser Web-Speech TTS speaks a 5-second cue after every throw (zero touching the laptop with rosin hands!), plus a floating **AI Coach Chat** supporting **free offline Ollama** or **any OpenAI-compatible Vision API** (automatically attaches your release hand zoom & pin-deck PNGs!).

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

# (Optional) Pre-download MediaPipe models (~13 MB total; also auto-downloads on first run)
python setup_models.py

# Launch the unified Live Coach + 3D Form Simulator web app
python web_app.py
```

Open **`http://localhost:8765`** in your browser!
1. Choose your **Style** (`1H Straight`, `1H Hook`, or `2-Handed`) and **Handedness** (`RH` / `LH`) in the top bar.
2. Drag & drop any `.mov` / `.mp4` bowling clip (or drop into `inbox/` — set `WATCH_DOWNLOADS=1` in `.env` on macOS for instant AirDrop auto-loading!).
3. Inspect your slow-mo CV replay, glowing ball curve, Timing Spot, Pin Counter, Hand Release Zoom, Repeatability Strip, **3D Spare Laser**, and **3D Real-vs-Ghost / Best-vs-Latest** overlay!

### Optional Configuration (`.env`)
```bash
cp .env.example .env
```
- **Phone LAN Companion:** Set `HOST=0.0.0.0` on a trusted Wi-Fi/hotspot to open on your phone.
- **AI Coach Chat:** Install [Ollama](https://ollama.com/) (`ollama pull qwen3:1.7b`) for free offline chat, OR set `OPENAI_API_KEY` (works with OpenAI, OpenRouter, Gemini, Groq, LM Studio — includes Vision image uploads!).

---

## CLI Usage

```bash
# Full single-clip analysis + contact sheet + telemetry chart (auto-downloads model on first run)
python analyze.py path/to/throw.mov

# Extract a standalone DTW-aligned 3D pose JSON for the Three.js simulator
python extract_3d_pose.py path/to/throw.mov -o 3d-sim/real_throws/my_throw.json
```

---

## Best Tripod Placement (Posture + Ball + Pins Together)

- **Horizontal:** Place the tripod **~1 foot (30–40 cm) behind and slightly to your throwing-arm side**, aimed straight down your lane.
- **Height:** Set the phone at **chest-to-shoulder height (~1.3–1.5 m)** angled slightly downward over your shoulder — keeps back posture, swing slot, rolling ball over the arrows, and all 10 pins unobstructed in one shot.
- **Recording:** **1080p @ 60fps** gives sharp ±100ms release hand frames and ~7–10s local analysis.

---

## Architecture

```text
bowling-coach/
├── web_app.py             # Hardened FastAPI server, SSE progress, Regrade/Star/Analytics/Spare APIs & Vision AI chat
├── fast_pipeline.py       # Single-pass hardware-accelerated decode/encode + 3D world-landmark capture
├── styles.py              # 6 bowler biomechanics profiles (RH/LH × 1H Straight, 1H Hook, 2-Handed) with signed tilt
├── coaching_analytics.py  # Consistency & Repeatability Engine, Style-Aware 3D Spare System, Timing Spot & Balance Hold
├── release_hand.py        # ±100ms wrist-cropped MediaPipe Hand Landmarker (Cup Angle, Behind-vs-Top, Axis Rotation)
├── pose_engine.py         # MediaPipe Pose Landmarker + true 3D elbow angle & 2H guide-hand metrics
├── segmenter.py           # Celebration-proof 6-phase detection & detrended head stability
├── ball_tracker.py        # Universal CIE Lab ball tracker, bottom-center projection, optical speed & breakpoint
├── pin_counter.py         # Sweep-bar-safe single-lane pinsetter pit auto-locator & spare-leave detector
├── audio_engine.py        # Release thud/drop detection, pin-crash timing & speed estimation
├── extract_3d_pose.py     # Raw-frame 3D extraction + Anchored DTW + Zero-Phase Savitzky-Golay smoothing (RH & LH)
├── visualizer.py          # RH/LH & style-aware ±100ms hand micro-zoom, 6-phase contact sheet & telemetry plots
├── setup_models.py        # On-demand MediaPipe Pose (lite/full/heavy) & Hand model downloader
├── static/index.html      # Hardened dark-mode Live Coach + Repeatability Strip + 10-Pin Spare Calculator + Audio Cues
└── 3d-sim/index.html      # Offline Three.js 3D Simulator (Ideal/Mistake × 3 Styles, Best-vs-Latest Ghost, Ribbons & Spare Laser)
```

---

## License

MIT License — see [LICENSE](LICENSE).
