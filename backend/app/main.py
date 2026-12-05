"""SENTINEL AI API.

REST   /api/...   controls, state, history, event log, evaluation results
WS     /ws        live frames (one per simulated second) pushed to the dashboard

All data is SIMULATED. Run from the project root:
    python -m uvicorn backend.app.main:app --port 8000
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from backend.app.explain import explain
from backend.app.simulation import Simulation
from ml.config import RESULTS_DIR

logger = logging.getLogger("uvicorn.error")

TICK_SECONDS = 1.0
MAX_TICK_FAILURES = 3
EVAL_FILES = {"reconstruction": "reconstruction_metrics.json", "uncertainty": "uncertainty_metrics.json",
              "fusion": "fusion_scenarios.json", "health": "health_metrics.json",
              "recovery": "recovery_metrics.json"}


class ConnectionManager:
    def __init__(self) -> None:
        self.clients: set[WebSocket] = set()

    async def connect(self, ws: WebSocket) -> None:
        await ws.accept()
        self.clients.add(ws)

    def disconnect(self, ws: WebSocket) -> None:
        self.clients.discard(ws)

    async def broadcast(self, message: dict) -> None:
        for ws in list(self.clients):
            try:
                await asyncio.wait_for(ws.send_json(message), timeout=2.0)
            except Exception:
                self.clients.discard(ws)


manager = ConnectionManager()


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


async def simulation_loop(app: FastAPI) -> None:
    """Tick the simulation once per second while it is running and push each frame to all clients."""
    loop = asyncio.get_running_loop()
    failures = 0
    while True:
        started = loop.time()
        sim: Simulation = app.state.sim
        if sim.running:
            try:
                frame = await asyncio.to_thread(sim.tick)
                failures = 0
                await manager.broadcast({"type": "frame", "frame": with_explanation(frame)})
            except Exception:
                failures += 1
                logger.exception("simulation tick failed (%d/%d)", failures, MAX_TICK_FAILURES)
                if failures >= MAX_TICK_FAILURES:
                    await asyncio.to_thread(sim.pause)
                    await manager.broadcast({"type": "error", "message": "Simulation paused after repeated errors. See the server log."})
                    failures = 0
        await asyncio.sleep(max(0.05, TICK_SECONDS - (loop.time() - started)))


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Loading SENTINEL AI models (a few seconds)...")
    try:
        app.state.sim = await asyncio.to_thread(Simulation)
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"A trained model file is missing: {exc}. Run the ML steps in order from the project root: "
            "python -m ml.features, ml.sensor_health, ml.reconstruction, ml.uncertainty, ml.fusion, "
            "ml.health_classifier") from exc
    task = asyncio.create_task(simulation_loop(app))
    logger.info("SENTINEL AI ready. Docs: http://127.0.0.1:8000/docs")
    yield
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


app = FastAPI(title="SENTINEL AI", version="1.0", lifespan=lifespan,
              description="Missing-sensor intelligence for industrial monitoring. All data is SIMULATED.")

origins = ["http://localhost:5173", "http://127.0.0.1:5173"]
origins += [o.strip() for o in os.environ.get("SENTINEL_ALLOWED_ORIGINS", "").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])


async def _control(fn, *args) -> dict:
    """Run a control action off the event loop, tell every client, return the new controls."""
    def work():
        fn(*args)
        return app.state.sim.controls()
    try:
        controls = await asyncio.to_thread(work)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    await manager.broadcast({"type": "controls", "controls": controls})
    return controls


# ------------------------------------------------------------------ REST
@app.get("/")
def root() -> dict:
    return {"name": "SENTINEL AI", "data": "SIMULATED", "docs": "/docs", "websocket": "/ws"}


@app.get("/api/status")
def status() -> dict:
    sim: Simulation = app.state.sim
    return {"status": "ok", "mode": "simulation", "data": "SIMULATED", "running": sim.running, "window": sim.t}


@app.get("/api/state")
async def get_state() -> dict:
    snap = await asyncio.to_thread(app.state.sim.snapshot)
    snap["frame"] = with_explanation(snap["frame"])
    return snap


@app.get("/api/history")
async def get_history() -> dict:
    return {"points": await asyncio.to_thread(app.state.sim.history_points)}


@app.get("/api/events")
async def get_events(since: int = 0) -> dict:
    return {"events": await asyncio.to_thread(app.state.sim.events_since, since)}


@app.get("/api/evaluation")
def get_evaluation() -> dict:
    """Saved results of the offline experiments (what the Analytics page shows)."""
    out = {}
    for key, name in EVAL_FILES.items():
        path = RESULTS_DIR / name
        out[key] = json.loads(path.read_text()) if path.exists() else None
    return {"data": "SIMULATED", "results": out}


@app.post("/api/control/start")
async def start() -> dict:
    return await _control(app.state.sim.start)


@app.post("/api/control/pause")
async def pause() -> dict:
    return await _control(app.state.sim.pause)


@app.post("/api/control/reset")
async def reset() -> dict:
    controls = await _control(app.state.sim.reset)
    await manager.broadcast({"type": "reset"})
    return controls


@app.post("/api/control/profile")
async def set_profile(profile: str) -> dict:
    controls = await _control(app.state.sim.set_profile, profile)
    await manager.broadcast({"type": "reset"})
    return controls


@app.post("/api/sensors/{sensor}/fault")
async def inject_fault(sensor: str, kind: str, magnitude: float | None = None) -> dict:
    return await _control(app.state.sim.inject, sensor, kind, magnitude)


@app.post("/api/sensors/{sensor}/restore")
async def restore_sensor(sensor: str) -> dict:
    return await _control(app.state.sim.restore, sensor)


@app.post("/api/sensors/restore")
async def restore_all() -> dict:
    return await _control(app.state.sim.restore, None)


@app.post("/api/step")
async def step() -> dict:
    """Advance one window manually (only while paused)."""
    sim: Simulation = app.state.sim
    if sim.running:
        raise HTTPException(status_code=409, detail="Pause the simulation before stepping manually.")
    payload = with_explanation(await asyncio.to_thread(sim.tick))
    await manager.broadcast({"type": "frame", "frame": payload})
    return payload


# ------------------------------------------------------------- WebSocket
@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket) -> None:
    await manager.connect(ws)
    sim: Simulation = app.state.sim
    try:
        snap = await asyncio.to_thread(sim.snapshot)
        snap["frame"] = with_explanation(snap["frame"])
        history = await asyncio.to_thread(sim.history_points)
        await ws.send_json({"type": "hello", "snapshot": snap, "history": history})
        while True:
            await ws.receive_text()      # clients send nothing; this call raises when they disconnect
    except WebSocketDisconnect:
        pass
    finally:
        manager.disconnect(ws)