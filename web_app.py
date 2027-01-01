"""FastAPI Live Bowling Coach Web UI (<10s local CV + Multi-Style + Repeatability + 3D Spare System + AI Coach)."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import queue
import shutil
import socket
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from watchdog.events import FileSystemEventHandler
from watchdog.observers import Observer

from coaching_analytics import compute_session_analytics, compute_spare_plan
from fast_pipeline import LIVE_OUTPUT, ROOT, analyze_video_fast
from styles import PROFILES, grade_throw_for_style, normalize_hand, normalize_style


def _load_dotenv(env_path: Path) -> None:
    """Minimal zero-dependency .env loader (does not overwrite existing env vars)."""
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


_load_dotenv(ROOT / ".env")

VIDEO_EXTS = {".mov", ".mp4", ".m4v"}
INBOX_DIR = ROOT / "inbox"
INBOX_DIR.mkdir(parents=True, exist_ok=True)
LIVE_OUTPUT.mkdir(parents=True, exist_ok=True)
LIVE_ROOT_RESOLVED = LIVE_OUTPUT.resolve()


def _safe_clip_dir(clip_id: str) -> Path:
    """Strictly validate clip_id is a single child directory inside LIVE_OUTPUT (blocks .., ., & prefix tricks!)."""
    if not clip_id or clip_id in (".", "..") or "/" in clip_id or "\\" in clip_id or ".." in clip_id:
        raise HTTPException(status_code=400, detail="Invalid clip_id")
    target = (LIVE_OUTPUT / clip_id).resolve()
    if target == LIVE_ROOT_RESOLVED or not target.is_relative_to(LIVE_ROOT_RESOLVED):
        raise HTTPException(status_code=403, detail="Forbidden clip path")
    return target


def _safe_media_path(clip_id: str, filename: str) -> Path:
    if not filename or filename in (".", "..") or "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    cdir = _safe_clip_dir(clip_id)
    target = (cdir / filename).resolve()
    if not target.is_relative_to(cdir) or target == cdir:
        raise HTTPException(status_code=403, detail="Forbidden media path")
    return target


app = FastAPI(title="Bowling Coach AI")


@app.middleware("http")
async def _no_cache_html(request, call_next):
    resp = await call_next(request)
    ct = resp.headers.get("content-type", "")
    if "text/html" in ct or request.url.path.startswith("/3d/"):
        resp.headers["Cache-Control"] = "no-store, no-cache, must-revalidate"
    return resp


_sim_dir = ROOT / "3d-sim"
if _sim_dir.exists():
    app.mount("/3d", StaticFiles(directory=str(_sim_dir), html=True), name="sim3d")

STATE: dict[str, Any] = {
    "busy": False,
    "stage": "Ready — Drop a bowling clip (or place in inbox/)",
    "progress": 0,
    "active_file": None,
    "watching": [],
    "started_at": 0.0,
    "profile": {
        "style": normalize_style(os.environ.get("BOWLING_DEFAULT_STYLE", "1h_straight")),
        "hand": normalize_hand(os.environ.get("BOWLING_DEFAULT_HAND", "right")),
    },
}
JOB_QUEUE: queue.Queue[tuple[Path, str, str]] = queue.Queue()
SSE_SUBSCRIBERS: list[asyncio.Queue] = []
EVENT_LOOP: asyncio.AbstractEventLoop | None = None
SEEN_FILES: set[str] = set()


def _broadcast(event: str, payload: dict) -> None:
    if EVENT_LOOP is None:
        return
    msg = f"event: {event}\ndata: {json.dumps(payload)}\n\n"
    for q in list(SSE_SUBSCRIBERS):
        EVENT_LOOP.call_soon_threadsafe(q.put_nowait, msg)


def _load_history() -> list[dict]:
    items = []
    for mpath in sorted(LIVE_OUTPUT.glob("*/metrics.json"), reverse=True):
        try:
            items.append(json.loads(mpath.read_text(encoding="utf-8")))
        except Exception:
            continue
    return items[:40]


def _worker_loop() -> None:
    while True:
        video_path, style, hand = JOB_QUEUE.get()
        try:
            STATE["busy"] = True
            STATE["active_file"] = video_path.name
            STATE["started_at"] = time.time()
            STATE["progress"] = 5
            STATE["stage"] = f"Starting {video_path.name} ({PROFILES[style].short_label}, {hand.upper()})..."
            _broadcast("status", dict(STATE))

            def on_prog(msg: str, pct: int) -> None:
                STATE["stage"] = msg
                STATE["progress"] = pct
                _broadcast("status", dict(STATE))

            result = analyze_video_fast(video_path, progress_cb=on_prog, style=style, hand=hand)
            STATE["busy"] = False
            STATE["progress"] = 100
            STATE["stage"] = f"Done in {result['elapsed_s']}s ({len(result['throws'])} throw(s))"
            STATE["active_file"] = None
            _broadcast("result", result)
            _broadcast("status", dict(STATE))
        except Exception as exc:
            STATE["busy"] = False
            STATE["progress"] = -1  # Negative progress signals visible error state in UI!
            STATE["stage"] = f"Error on {video_path.name}: {exc}"
            STATE["active_file"] = None
            _broadcast("status", dict(STATE))
        finally:
            JOB_QUEUE.task_done()


def _wait_stable(path: Path) -> bool:
    last = -1
    stable = 0
    for _ in range(45):
        if not path.exists():
            return False
        sz = path.stat().st_size
        if sz > 10_000 and sz == last:
            stable += 1
            if stable >= 2:
                return True
        else:
            stable = 0
            last = sz
        time.sleep(0.35)
    return path.exists() and path.stat().st_size > 10_000


class _DropWatcher(FileSystemEventHandler):
    def _handle(self, raw_path: str) -> None:
        p = Path(raw_path)
        if p.name.startswith(".") or p.suffix.lower() not in VIDEO_EXTS:
            return
        key = str(p.resolve())
        if key in SEEN_FILES:
            return
        SEEN_FILES.add(key)

        def _enqueue() -> None:
            if _wait_stable(p):
                prof = STATE["profile"]
                JOB_QUEUE.put((p, prof["style"], prof["hand"]))

        threading.Thread(target=_enqueue, daemon=True).start()

    def on_created(self, event) -> None:
        if not event.is_directory:
            self._handle(event.src_path)

    def on_moved(self, event) -> None:
        if not event.is_directory:
            self._handle(event.dest_path)


def _start_watchers() -> Observer:
    obs = Observer()
    handler = _DropWatcher()
    watched = []

    obs.schedule(handler, str(INBOX_DIR), recursive=False)
    watched.append("inbox/")

    for existing in INBOX_DIR.iterdir():
        if existing.suffix.lower() in VIDEO_EXTS:
            SEEN_FILES.add(str(existing.resolve()))

    # Opt-in iCloud Drive auto-watch (save a video to iCloud Drive/Bowling-Inbox on iPhone -> Mac auto-analyzes!)
    if os.environ.get("WATCH_ICLOUD", "0").strip() == "1":
        icloud_root = Path.home() / "Library" / "Mobile Documents" / "com~apple~CloudDocs"
        if icloud_root.exists():
            icloud_inbox = icloud_root / "Bowling-Inbox"
            try:
                icloud_inbox.mkdir(parents=True, exist_ok=True)
                for existing in icloud_inbox.iterdir():
                    if existing.suffix.lower() in VIDEO_EXTS:
                        SEEN_FILES.add(str(existing.resolve()))
                obs.schedule(handler, str(icloud_inbox), recursive=False)
                watched.append("iCloud Drive/Bowling-Inbox")
            except OSError:
                pass

    # Opt-in ~/Downloads auto-watch (set WATCH_DOWNLOADS=1 in .env for instant macOS AirDrop!)
    if os.environ.get("WATCH_DOWNLOADS", "0").strip() == "1":
        dl = Path.home() / "Downloads"
        if dl.exists():
            try:
                for existing in dl.iterdir():
                    if existing.suffix.lower() in VIDEO_EXTS:
                        SEEN_FILES.add(str(existing.resolve()))
                obs.schedule(handler, str(dl), recursive=False)
                watched.append("~/Downloads (AirDrop)")
            except PermissionError:
                pass

    STATE["watching"] = watched
    obs.start()
    return obs


@app.on_event("startup")
async def startup_event() -> None:
    global EVENT_LOOP
    EVENT_LOOP = asyncio.get_running_loop()
    threading.Thread(target=_worker_loop, daemon=True).start()
    app.state.observer = _start_watchers()


@app.on_event("shutdown")
async def shutdown_event() -> None:
    obs = getattr(app.state, "observer", None)
    if obs:
        obs.stop()
        obs.join(timeout=2)


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse((ROOT / "static" / "index.html").read_text(encoding="utf-8"))


@app.get("/api/state")
async def get_state() -> dict:
    hist = _load_history()
    return {"status": STATE, "history": hist, "analytics": compute_session_analytics(hist)}


@app.get("/api/analytics")
async def get_analytics() -> dict:
    """Sprint 2: Consistency & Repeatability Engine + 3D Multi-Throw Ribbon Bundle + Drill Recommender."""
    return compute_session_analytics(_load_history())


@app.get("/api/spare-plan")
async def get_spare_plan(
    pins: str = Query(default="10"),
    style: str | None = Query(default=None),
    hand: str | None = Query(default=None),
    strike_stand: float = Query(default=20.0),
    strike_arrow: float = Query(default=15.0),
) -> dict:
    """Sprint 2: Style-Aware 3D Spare Shooting System adjusted for bowler's measured personal drift!"""
    pin_list = []
    for tok in pins.replace(" ", ",").split(","):
        tok = tok.strip()
        if tok.isdigit() and 1 <= int(tok) <= 10:
            pin_list.append(int(tok))
    analytics = compute_session_analytics(_load_history())
    st = normalize_style(style or STATE["profile"]["style"])
    hd = normalize_hand(hand or STATE["profile"]["hand"])
    return compute_spare_plan(
        pins_left=pin_list,
        style=st,
        hand=hd,
        strike_stand_board=strike_stand,
        strike_arrow_board=strike_arrow,
        personal_drift_boards=float(analytics.get("avg_drift_bd") or 0.0),
    )


class ProfilePayload(BaseModel):
    style: str = "1h_straight"
    hand: str = "right"


@app.post("/api/profile")
async def set_profile(payload: ProfilePayload) -> dict:
    STATE["profile"] = {
        "style": normalize_style(payload.style),
        "hand": normalize_hand(payload.hand),
    }
    _broadcast("status", dict(STATE))
    return {"profile": STATE["profile"]}


class RegradePayload(BaseModel):
    clip_id: str
    throw_num: int
    style: str
    hand: str


@app.post("/api/regrade")
async def regrade_throw(payload: RegradePayload) -> dict:
    """Live re-grade an existing throw when switching Style (1H Straight / 1H Hook / 2H) in the UI."""
    cdir = _safe_clip_dir(payload.clip_id)
    mpath = cdir / "metrics.json"
    if not mpath.exists():
        raise HTTPException(status_code=404, detail="Clip not found")
    st = normalize_style(payload.style)
    hd = normalize_hand(payload.hand)
    data = json.loads(mpath.read_text(encoding="utf-8"))
    updated = None
    for t in data.get("throws", []):
        if t.get("throw_num") == payload.throw_num:
            grades, score = grade_throw_for_style(t.get("metrics") or {}, style=st, hand=hd)
            t["style"] = st
            t["hand"] = hd
            t["grades"] = grades
            t["overall_score"] = score
            if "cue" in t and isinstance(t["cue"], dict):
                t["cue"]["style"] = st
                t["cue"]["hand"] = hd
                t["cue"]["style_label"] = PROFILES[st].short_label
            updated = t
            break
    if updated is None:
        raise HTTPException(status_code=404, detail="Throw not found")
    mpath.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return {"throw": updated}


class StarPayload(BaseModel):
    clip_id: str
    throw_num: int
    starred: bool = True


@app.post("/api/star")
async def star_throw(payload: StarPayload) -> dict:
    """Sprint 2: Star any throw as Personal Best Reference Throw for 'My Best vs. Latest' 3D Ghost!"""
    cdir = _safe_clip_dir(payload.clip_id)
    mpath = cdir / "metrics.json"
    if not mpath.exists():
        raise HTTPException(status_code=404, detail="Clip not found")
    data = json.loads(mpath.read_text(encoding="utf-8"))
    for t in data.get("throws", []):
        if t.get("throw_num") == payload.throw_num:
            t["starred"] = bool(payload.starred)
    mpath.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return {"ok": True, "starred": bool(payload.starred)}


@app.get("/api/3d-throws")
async def list_3d_throws() -> list[dict]:
    """Return locally extracted 3D throws (with starred Personal Best flags) for Three.js simulator."""
    out: list[dict] = []
    local_idx = ROOT / "3d-sim" / "real_throws" / "index.json"
    if local_idx.exists():
        try:
            for item in json.loads(local_idx.read_text(encoding="utf-8")):
                out.append({**item, "url": f"/3d/real_throws/{item['id']}.json", "starred": bool(item.get("starred", False))})
        except Exception:
            pass
    for mpath in sorted(LIVE_OUTPUT.glob("*/metrics.json"), reverse=True):
        try:
            d = json.loads(mpath.read_text(encoding="utf-8"))
            cid = d["clip_id"]
            for t in d.get("throws", []):
                p3d = (t.get("files") or {}).get("pose3d")
                if p3d:
                    is_star = bool(t.get("starred", False))
                    out.append({
                        "id": f"{cid}_t{t['throw_num']}",
                        "title": ("⭐ " if is_star else "") + f"LIVE: {d['filename']} — Throw #{t['throw_num']}",
                        "subtitle": f"Tilt {t['metrics']['shoulder_tilt_release_deg']:+.1f}° • {t['cue']['headline']}",
                        "url": p3d,
                        "starred": is_star,
                        "style": t.get("style", "1h_straight"),
                        "hand": t.get("hand", "right"),
                    })
        except Exception:
            continue
    return out


@app.get("/api/events")
async def sse_events() -> StreamingResponse:
    q: asyncio.Queue = asyncio.Queue()
    SSE_SUBSCRIBERS.append(q)

    async def gen():
        try:
            yield f"event: status\ndata: {json.dumps(STATE)}\n\n"
            while True:
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=20.0)
                    yield msg
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
        finally:
            if q in SSE_SUBSCRIBERS:
                SSE_SUBSCRIBERS.remove(q)

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/api/upload")
async def upload_video(
    file: UploadFile = File(...),
    style: str | None = Query(default=None),
    hand: str | None = Query(default=None),
) -> dict:
    raw_name = Path(file.filename or "clip.mov").name
    suffix = Path(raw_name).suffix.lower()
    ctype = (file.content_type or "").lower()
    if suffix not in VIDEO_EXTS and not ctype.startswith("video/"):
        raise HTTPException(status_code=400, detail=f"Please upload a video file (got {suffix or ctype}).")
    if suffix not in VIDEO_EXTS:
        suffix = ".mov"
    st = normalize_style(style or STATE["profile"]["style"])
    hd = normalize_hand(hand or STATE["profile"]["hand"])
    STATE["profile"] = {"style": st, "hand": hd}

    # Sanitize filename to safe characters (prevents URL & shell issues while keeping readability)
    clean_stem = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in Path(raw_name).stem).strip("._") or "clip"
    safe_name = f"upload_{int(time.time())}_{clean_stem}{suffix}"
    dst = INBOX_DIR / safe_name
    SEEN_FILES.add(str(dst.resolve()))
    with dst.open("wb") as f:
        while chunk := await file.read(1024 * 1024):
            f.write(chunk)
    JOB_QUEUE.put((dst, st, hd))
    return {"queued": safe_name, "style": st, "hand": hd}


class TagPayload(BaseModel):
    clip_id: str
    throw_num: int
    outcome: str


@app.post("/api/tag")
async def tag_throw(payload: TagPayload) -> dict:
    cdir = _safe_clip_dir(payload.clip_id)
    mpath = cdir / "metrics.json"
    if not mpath.exists():
        raise HTTPException(status_code=404, detail="Clip not found")
    data = json.loads(mpath.read_text(encoding="utf-8"))
    for t in data.get("throws", []):
        if t.get("throw_num") == payload.throw_num:
            t["outcome"] = payload.outcome
    mpath.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return {"ok": True}


@app.delete("/api/clip/{clip_id}")
async def delete_clip(clip_id: str) -> dict:
    target = _safe_clip_dir(clip_id)
    if not target.exists():
        raise HTTPException(status_code=404, detail="Clip not found")
    shutil.rmtree(target, ignore_errors=True)
    return {"deleted": clip_id}


def _available_chat_models() -> list[dict[str, str]]:
    models: list[dict[str, str]] = []
    raw_list = os.environ.get("BOWLING_COACH_MODELS", "").strip()
    if raw_list:
        for item in raw_list.split(","):
            item = item.strip()
            if not item:
                continue
            if "|" in item:
                mid, lbl = item.split("|", 1)
                models.append({"id": mid.strip(), "label": lbl.strip()})
            else:
                models.append({"id": item, "label": item})
    if os.environ.get("OPENAI_API_KEY"):
        default_oai = os.environ.get("BOWLING_COACH_MODEL", "gpt-4o-mini")
        if not any(m["id"] == default_oai for m in models):
            models.append({"id": default_oai, "label": f"API ({default_oai})"})
    ollama_m = os.environ.get("OLLAMA_MODEL", "qwen3:1.7b")
    if not any(m["id"] == f"ollama:{ollama_m}" for m in models):
        models.append({"id": f"ollama:{ollama_m}", "label": f"Ollama Local ({ollama_m})"})
    return models


@app.get("/api/chat/config")
async def chat_config() -> dict:
    return {
        "backend": os.environ.get("BOWLING_COACH_BACKEND", "auto"),
        "models": _available_chat_models(),
    }


class ChatPayload(BaseModel):
    message: str
    model: str = ""
    context: dict[str, Any] = {}
    attach_files: list[str] = []
    history: list[dict[str, str]] = []


def _resolve_attached_paths(attach_files: list[str]) -> list[Path]:
    resolved: list[Path] = []
    for rel in attach_files[:2]:
        if not isinstance(rel, str) or not rel.startswith("/media/"):
            continue
        parts = rel[len("/media/"):].split("/", 1)
        if len(parts) != 2:
            continue
        try:
            fp = _safe_media_path(unquote(parts[0]), unquote(parts[1]))
            if fp.exists() and fp.suffix.lower() in (".png", ".jpg", ".jpeg"):
                resolved.append(fp)
        except HTTPException:
            continue
    return resolved


def _call_openai_compat(model: str, system_prompt: str, user_msg: str, img_paths: list[Path]) -> str | None:
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        return None
    base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    # Attach release zoom / pin deck images as vision content blocks when available!
    user_content: Any = user_msg
    if img_paths:
        blocks: list[dict[str, Any]] = [{"type": "text", "text": user_msg}]
        for fp in img_paths[:2]:
            try:
                b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
                mime = "image/png" if fp.suffix.lower() == ".png" else "image/jpeg"
                blocks.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
            except Exception:
                pass
        user_content = blocks

    body = json.dumps({
        "model": model or os.environ.get("BOWLING_COACH_MODEL", "gpt-4o-mini"),
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.4,
        "max_tokens": 450,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return (data["choices"][0]["message"]["content"] or "").strip()
    except Exception:
        return None


def _run_coach_chat(payload: ChatPayload) -> str:
    # Strictly validate model against allowlist (blocks CLI flag injection completely!)
    allowed_ids = {m["id"] for m in _available_chat_models()}
    selected_model = (payload.model or "").strip()
    if selected_model and (selected_model not in allowed_ids or selected_model.startswith("-")):
        selected_model = next(iter(allowed_ids), "")

    notes_path = ROOT / "BOWLING_PROGRESS_LOG.md"
    notes_excerpt = notes_path.read_text(encoding="utf-8")[:1800] if notes_path.exists() else ""
    hist_txt = "\n".join(
        f"{m.get('role', 'user').upper()}: {m.get('text', '')}"
        for m in payload.history[-6:]
    )
    prof = STATE["profile"]
    prof_obj = PROFILES[prof["style"]]
    img_paths = _resolve_attached_paths(payload.attach_files)

    system_prompt = (
        "You are an expert bowling biomechanics coach inside the Bowling Coach AI 2D/3D web app.\n"
        f"Active bowler profile: {prof_obj.name} ({prof['hand'].upper()}-handed). {prof_obj.summary}\n"
        "Adapt ALL advice strictly to their selected style (1H Straight vs 1H Hook/Spin vs 2-Handed No-Thumb, and Right vs Left hand).\n"
        "Be concise (3-6 lines max unless asked for detail), practical, friendly, and grounded in their exact metrics.\n"
        "If the user asks to see a 3D angle or phase, you may append control tags: "
        "[CAM:behind|side|front|hand|top], [JUMP:setup|push|back|down|release|follow], [MODE:real|good|bad], [SPLIT:on|off].\n\n"
        + (f"--- LOCAL PROGRESS NOTES ---\n{notes_excerpt}\n\n" if notes_excerpt else "")
        + f"--- CURRENT THROW / 3D CONTEXT ---\n{json.dumps(payload.context, indent=2)}\n\n"
        + (f"--- RECENT CHAT ---\n{hist_txt}\n\n" if hist_txt else "")
    )
    full_prompt = system_prompt + f"USER QUESTION: {payload.message}"
    backend = os.environ.get("BOWLING_COACH_BACKEND", "auto").strip().lower()

    if selected_model.startswith("ollama:"):
        oll_m = selected_model.split(":", 1)[1]
        if oll_m and not oll_m.startswith("-"):
            ollama = shutil.which("ollama")
            if ollama:
                try:
                    res = subprocess.run([ollama, "run", oll_m, full_prompt], capture_output=True, text=True, timeout=50)
                    if res.stdout.strip():
                        return res.stdout.strip()
                except Exception:
                    pass

    if backend == "opencode" or (backend == "auto" and os.environ.get("OPENCODE_ENABLED") == "1"):
        oc = os.environ.get("OPENCODE_BIN") or shutil.which("opencode")
        if oc and Path(oc).exists():
            oc_model = selected_model if (selected_model and not selected_model.startswith("ollama:")) else os.environ.get("BOWLING_COACH_MODEL", "")
            cmd = [oc, "run", "--archived"]
            if oc_model and not oc_model.startswith("-"):
                cmd.extend(["-m", oc_model])
            for fp in img_paths:
                cmd.extend(["-f", str(fp)])
            cmd.append(full_prompt)
            try:
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=75)
                txt = (res.stdout or "").strip()
                if res.returncode == 0 and txt:
                    return txt
            except Exception:
                pass

    oai_reply = _call_openai_compat(selected_model, system_prompt, payload.message, img_paths)
    if oai_reply:
        return oai_reply

    ollama = shutil.which("ollama")
    if ollama:
        oll_m = os.environ.get("OLLAMA_MODEL", "qwen3:1.7b")
        if not oll_m.startswith("-"):
            try:
                res = subprocess.run([ollama, "run", oll_m, full_prompt], capture_output=True, text=True, timeout=50)
                txt = (res.stdout or "").strip()
                if txt:
                    return txt + "\n\n_(answered offline via local Ollama)_"
            except Exception:
                pass

    return (
        "No AI backend configured yet. Set `OPENAI_API_KEY` in `.env` (works with OpenAI / OpenRouter / Gemini / Groq) "
        "or install local Ollama (`ollama pull qwen3:1.7b`) for free offline coaching!"
    )


@app.post("/api/chat")
async def chat_with_coach(payload: ChatPayload) -> dict:
    reply = await asyncio.to_thread(_run_coach_chat, payload)
    return {"reply": reply, "model": payload.model}


@app.get("/media/{clip_id}/{filename}")
async def serve_media(clip_id: str, filename: str) -> FileResponse:
    target = _safe_media_path(unquote(clip_id), unquote(filename))
    if not target.exists():
        raise HTTPException(status_code=404, detail="Media not found")
    return FileResponse(str(target))


def _lan_ip() -> str:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "127.0.0.1"


def _tailscale_ip() -> str | None:
    """Detect active Tailscale 100.x.y.z IPv4 address via ifconfig (non-blocking, <20ms)."""
    try:
        res = subprocess.run(["ifconfig"], capture_output=True, text=True, timeout=1.5)
        for line in res.stdout.splitlines():
            line = line.strip()
            if line.startswith("inet 100."):
                parts = line.split()
                if len(parts) >= 2:
                    return parts[1]
    except Exception:
        pass
    return None


@app.get("/api/remote-info")
async def remote_info() -> dict:
    port = int(os.environ.get("PORT", "8765"))
    host = os.environ.get("HOST", "127.0.0.1")
    ts_ip = _tailscale_ip()
    lan_ip = _lan_ip()
    return {
        "host": host,
        "port": port,
        "tailscale_ip": ts_ip,
        "tailscale_url": f"http://{ts_ip}:{port}" if ts_ip else None,
        "lan_url": f"http://{lan_ip}:{port}",
        "watching": STATE.get("watching", []),
    }


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", "8765"))
    host = os.environ.get("HOST", "127.0.0.1")
    ip = _lan_ip()
    ts_ip = _tailscale_ip()
    print(f"\n  BOWLING COACH AI — LIVE WEB UI + 3D SIMULATOR")
    print(f"  Local URL:      http://localhost:{port}")
    if ts_ip:
        print(f"  Tailscale 5G:   http://{ts_ip}:{port}  (Open on iPhone from anywhere!)")
    if host == "0.0.0.0":
        print(f"  Same Wi-Fi URL: http://{ip}:{port}")
    print(f"  Watching:       {INBOX_DIR}\n")
    uvicorn.run(app, host=host, port=port, log_level="warning")
