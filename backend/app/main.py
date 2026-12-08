"""SENTINEL AI API (per-visitor sessions).

REST   /api/...   controls, state, history, event log, evaluation results, CSV analysis
WS     /ws        live frames pushed to the dashboard

Every visitor gets their own simulation (header X-Session-Id / ?sid=, else their IP address).
The trained models are loaded once and shared. All data is SIMULATED.
Run from the project root:
    python -m uvicorn backend.app.main:app --port 8000
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import re
import threading
import time

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from backend.app.analyze import analyze_csv, sample_csv
from backend.app.explain import explain
from backend.app.simulation import Simulation
from ml.config import RESULTS_DIR
from ml.recovery import RecoveryEngine

logger = logging.getLogger("uvicorn.error")

TICK_SECONDS = 1.0
MAX_TICK_FAILURES = 3
MAX_SESSIONS = 12
IDLE_SECONDS = 600
EVAL_FILES = {"reconstruction": "reconstruction_metrics.json", "uncertainty": "uncertainty_metrics.json",
              "fusion": "fusion_scenarios.json", "health": "health_metrics.json",
              "recovery": "recovery_metrics.json"}


def make_sim(template: Simulation) -> Simulation:
    """A fresh simulation that SHARES the template's trained models (they keep no per-window state)."""
    sim = Simulation.__new__(Simulation)
    sim._lock = threading.RLock()
    sim.fusion = template.fusion
    sim.estimator = template.estimator
    sim.recovery = RecoveryEngine(template.fusion.uncertainty)
    sim.profile = "healthy"
    sim.running = False
    sim._reset_state()
    return sim


class Session:
    def __init__(self, sid: str, sim: Simulation) -> None:
        self.sid = sid
        self.sim = sim
        self.clients: set[WebSocket] = set()
        self.last_seen = time.monotonic()
        self.failures = 0

    def touch(self) -> None:
        self.last_seen = time.monotonic()

    async def broadcast(self, message: dict) -> None:
        for ws in list(self.clients):
            try:
                await asyncio.wait_for(ws.send_json(message), timeout=2.0)
            except Exception:
                self.clients.discard(ws)


class SessionManager:
    def __init__(self) -> None:
        self.sessions: dict[str, Session] = {}
        self.template: Simulation | None = None
        self._lock = asyncio.Lock()

    async def get(self, sid: str) -> Session:
        async with self._lock:
            s = self.sessions.get(sid)
            if s is None:
                if len(self.sessions) >= MAX_SESSIONS:
                    idle = [x for x in self.sessions.values() if not x.clients]
                    if not idle:
                        raise HTTPException(status_code=503, detail="The demo is busy. Please try again in a minute.")
                    del self.sessions[min(idle, key=lambda x: x.last_seen).sid]
                sim = await asyncio.to_thread(make_sim, self.template)
                s = self.sessions[sid] = Session(sid, sim)
            s.touch()
            return s

    def cleanup(self) -> None:
        now = time.monotonic()
        for sid, s in list(self.sessions.items()):
            if not s.clients and now - s.last_seen > IDLE_SECONDS:
                del self.sessions[sid]


sessions = SessionManager()


def clean_sid(raw: str | None, fallback: str) -> str:
    if raw and re.fullmatch(r"[A-Za-z0-9_-]{8,64}", raw):
        return raw
    return "ip-" + re.sub(r"[^A-Za-z0-9.:_-]", "", fallback)[:60]


def client_ip(conn) -> str:
    fwd = conn.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return conn.client.host if conn.client else "unknown"


async def current_session(request: Request, x_session_id: str | None = Header(None),
                          sid: str | None = Query(None)) -> Session:
    return await sessions.get(clean_sid(x_session_id or sid, client_ip(request)))


def with_explanation(frame: dict | None) -> dict | None:
    if frame is None:
        return None
    out = dict(frame)
    try:
        out["explanation"] = explain(frame)
    except Exception:
        logger.exception("explain() failed; sending the frame without an explanation")
        out["explanation"] = None
    return out


async def tick_session(s: Session) -> None:
    try:
        frame = await asyncio.to_thread(s.sim.tick)
        s.failures = 0
        await s.broadcast({"type": "frame", "frame": with_explanation(frame)})
    except Exception:
        s.failures += 1
        logger.exception("simulation tick failed (%d/%d)", s.failures, MAX_TICK_FAILURES)
        if s.failures >= MAX_TICK_FAILURES:
            await asyncio.to_thread(s.sim.pause)
            await s.broadcast({"type": "error", "message": "Simulation paused after repeated errors. See the server log."})
            s.failures = 0


async def simulation_loop() -> None:
    """Once per second, tick every session that is running AND has a browser connected."""
    loop = asyncio.get_running_loop()
    while True:
        started = loop.time()
        active = [s for s in list(sessions.sessions.values()) if s.sim.running and s.clients]
        if active:
            await asyncio.gather(*(tick_session(s) for s in active))
        sessions.cleanup()
        await asyncio.sleep(max(0.05, TICK_SECONDS - (loop.time() - started)))


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading SENTINEL AI models (a few seconds)...")
    try:
        sessions.template = await asyncio.to_thread(Simulation)
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"A trained model file is missing: {exc}. Run the ML steps in order from the project root: "
            "python -m ml.features, ml.sensor_health, ml.reconstruction, ml.uncertainty, ml.fusion, "
            "ml.health_classifier") from exc
    task = asyncio.create_task(simulation_loop())
    logger.info("SENTINEL AI ready. Docs: http://127.0.0.1:8000/docs")
    yield
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


app = FastAPI(title="SENTINEL AI", version="1.2", lifespan=lifespan,
              description="Missing-sensor intelligence for industrial monitoring. All data is SIMULATED.")

origins = ["http://localhost:5173", "http://127.0.0.1:5173"]
origins += [o.strip() for o in os.environ.get("SENTINEL_ALLOWED_ORIGINS", "").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])


async def _control(s: Session, fn, *args) -> dict:
    def work():
        fn(*args)
        return s.sim.controls()
    try:
        controls = await asyncio.to_thread(work)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    await s.broadcast({"type": "controls", "controls": controls})
    return controls


# ------------------------------------------------------------------ REST
@app.get("/")
def root() -> dict:
    return {"name": "SENTINEL AI", "data": "SIMULATED", "docs": "/docs", "websocket": "/ws"}


@app.api_route("/api/status", methods=["GET", "HEAD"])
async def status(s: Session = Depends(current_session)) -> dict:
    return {"status": "ok", "mode": "simulation", "data": "SIMULATED", "running": s.sim.running,
            "window": s.sim.t, "sessions": len(sessions.sessions)}


@app.get("/api/state")
async def get_state(s: Session = Depends(current_session)) -> dict:
    snap = await asyncio.to_thread(s.sim.snapshot)
    snap["frame"] = with_explanation(snap["frame"])
    return snap


@app.get("/api/history")
async def get_history(s: Session = Depends(current_session)) -> dict:
    return {"points": await asyncio.to_thread(s.sim.history_points)}


@app.get("/api/events")
async def get_events(since: int = 0, s: Session = Depends(current_session)) -> dict:
    return {"events": await asyncio.to_thread(s.sim.events_since, since)}


@app.get("/api/evaluation")
def get_evaluation() -> dict:
    """Saved results of the offline experiments (what the Analytics page shows)."""
    out = {}
    for key, name in EVAL_FILES.items():
        path = RESULTS_DIR / name
        out[key] = json.loads(path.read_text()) if path.exists() else None
    return {"data": "SIMULATED", "results": out}


@app.get("/api/real-data")
def get_real_data() -> dict:
    """Saved results of the real-data (IM-VACD) validation."""
    path = RESULTS_DIR / "real_data_metrics.json"
    return json.loads(path.read_text()) if path.exists() else {"available": False}


@app.get("/api/sample-csv")
def get_sample_csv(profile: str = "degrading", windows: int = 12) -> Response:
    """A CSV generated by the simulator, in the exact format /api/analyze-csv accepts."""
    try:
        text = sample_csv(profile, windows)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return Response(content=text, media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="sentinel_sample_{profile}.csv"'})


@app.post("/api/analyze-csv")
async def analyze_upload(request: Request) -> dict:
    """Run the real SENTINEL pipeline on an uploaded CSV (body = raw CSV text)."""
    body = await request.body()
    if len(body) > 12_000_000:
        raise HTTPException(status_code=413, detail="File too large (limit 12 MB).")
    try:
        text = body.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=422, detail="The file must be UTF-8 text (CSV).") from exc
    tpl = sessions.template
    try:
        return await asyncio.to_thread(analyze_csv, text, tpl.fusion, tpl.estimator)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/api/control/start")
async def start(s: Session = Depends(current_session)) -> dict:
    return await _control(s, s.sim.start)


@app.post("/api/control/pause")
async def pause(s: Session = Depends(current_session)) -> dict:
    return await _control(s, s.sim.pause)


@app.post("/api/control/reset")
async def reset(s: Session = Depends(current_session)) -> dict:
    controls = await _control(s, s.sim.reset)
    await s.broadcast({"type": "reset"})
    return controls


@app.post("/api/control/profile")
async def set_profile(profile: str, s: Session = Depends(current_session)) -> dict:
    controls = await _control(s, s.sim.set_profile, profile)
    await s.broadcast({"type": "reset"})
    return controls


@app.post("/api/sensors/{sensor}/fault")
async def inject_fault(sensor: str, kind: str, magnitude: float | None = None,
                       s: Session = Depends(current_session)) -> dict:
    return await _control(s, s.sim.inject, sensor, kind, magnitude)


@app.post("/api/sensors/{sensor}/restore")
async def restore_sensor(sensor: str, s: Session = Depends(current_session)) -> dict:
    return await _control(s, s.sim.restore, sensor)


@app.post("/api/sensors/restore")
async def restore_all(s: Session = Depends(current_session)) -> dict:
    return await _control(s, s.sim.restore, None)


@app.post("/api/step")
async def step(s: Session = Depends(current_session)) -> dict:
    """Advance one window manually (only while paused)."""
    if s.sim.running:
        raise HTTPException(status_code=409, detail="Pause the simulation before stepping manually.")
    payload = with_explanation(await asyncio.to_thread(s.sim.tick))
    await s.broadcast({"type": "frame", "frame": payload})
    return payload


# ------------------------------------------------------------- WebSocket
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket, sid: str | None = None) -> None:
    try:
        s = await sessions.get(clean_sid(sid, client_ip(ws)))
    except HTTPException:
        await ws.close(code=1013)
        return
    await ws.accept()
    s.clients.add(ws)
    try:
        snap = await asyncio.to_thread(s.sim.snapshot)
        snap["frame"] = with_explanation(snap["frame"])
        history = await asyncio.to_thread(s.sim.history_points)
        await ws.send_json({"type": "hello", "snapshot": snap, "history": history})
        while True:
            await ws.receive_text()      # clients send nothing; this call raises when they disconnect
    except WebSocketDisconnect:
        pass
    finally:
        s.clients.discard(ws)
        s.touch()