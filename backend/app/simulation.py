"""Live simulation engine for SENTINEL AI.

Wraps the whole ML pipeline in one object that the API drives:

    simulated machine  ->  fault injection  ->  fusion (health, features,
    consistency, reconstruction, weights)  ->  recovery tracking  ->
    machine health estimate  ->  one JSON-safe "frame" per window

Everything here is SIMULATED. Each frame also carries the simulation's hidden
ground truth, clearly labelled, so reconstructions can be scored live. A real
machine would not have it.

Controls (all thread-safe): start, pause, reset, set_profile, inject, restore.
`tick()` advances the machine by exactly one 1-second window; the caller (the
API's background loop) decides when to call it.
"""

from __future__ import annotations

import logging
import math
import threading
from collections import deque

import numpy as np

from ml.config import MODALITIES, SEED, SIGNALS
from ml.data_generator import FAULT_KINDS, PROFILES, SensorFault, apply_fault, generate_run
from ml.features import FEATURE_NAMES, extract_features
from ml.fusion import SensorFusion
from ml.health_classifier import HealthEstimator
from ml.recovery import RecoveryEngine

logger = logging.getLogger(__name__)

KEY_TRACE = {"vibration": "rms", "acoustic": "rms", "temperature": "mean"}
UNITS = {"vibration": "g (simulated)", "acoustic": "Pa (simulated)", "temperature": "deg C"}
WAVE_VIEW = {"vibration": (500, 2, SIGNALS.vibration_fs),     # samples shown, stride, sample rate
             "acoustic": (800, 4, SIGNALS.acoustic_fs),
             "temperature": (10, 1, SIGNALS.temperature_fs)}
DEFAULT_MAGNITUDE = {"noise": 2.0, "drift": 0.05, "dropout": 0.3, "disconnect": 0.0, "flatline": 0.0}
MAX_MAGNITUDE = {"noise": 20.0, "drift": 1.0, "dropout": 1.0}
HISTORY_LENGTH = 300
EVENT_LOG_LENGTH = 500


def _clean(obj):
    """Recursively make a structure JSON-safe: numpy -> python, NaN/inf -> None."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def _new_stats() -> dict:
    return {"windows": 0, "nmae_sum": 0.0, "abs_sum": 0.0, "sq_sum": 0.0, "inside_sum": 0.0}


class Simulation:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.fusion = SensorFusion.load()
        self.estimator = HealthEstimator.load()
        self.recovery = RecoveryEngine(self.fusion.uncertainty)
        self.profile = "healthy"
        self.running = False
        self._reset_state()

    # ------------------------------------------------------------------ state
    def _reset_state(self) -> None:
        self.t = 0                       # global window counter
        self.i = 0                       # index inside the current run
        self.run_counter = 0
        self.run = self._new_run()
        self.faults: dict[str, SensorFault] = {}
        self.fault_since: dict[str, int] = {}
        self.rng = np.random.default_rng([SEED, 99])
        self.recovery.reset()
        self.events: deque = deque(maxlen=EVENT_LOG_LENGTH)
        self._event_id = 0
        self._frame_event_id = 0
        self.history: deque = deque(maxlen=HISTORY_LENGTH)
        self.last_frame: dict | None = None
        self._last_status: dict[str, str] = {}
        self._last_condition: str | None = None
        self._pending_condition: str | None = None
        self._pending_count = 0
        self.recon_stats = {m: _new_stats() for m in MODALITIES}
        self.cond_stats = {"windows": 0, "correct": 0, "not_assessed": 0}

    def _new_run(self):
        run = generate_run(self.run_counter, self.profile,
                           np.random.default_rng([SEED, 10, self.run_counter]))
        self.run_counter += 1
        return run

    def _log(self, level: str, source: str, message: str) -> None:
        self._event_id += 1
        self.events.append({"id": self._event_id, "t": self.t, "level": level, "source": source, "message": message})

    # --------------------------------------------------------------- controls
    def start(self) -> None:
        with self._lock:
            if not self.running:
                self.running = True
                self._log("info", "control", "Simulation started")

    def pause(self) -> None:
        with self._lock:
            if self.running:
                self.running = False
                self._log("info", "control", "Simulation paused")

    def reset(self) -> None:
        with self._lock:
            self.running = False
            self._reset_state()
            self._log("info", "control", f"Simulation reset (machine profile: {self.profile})")

    def set_profile(self, profile: str) -> None:
        if profile not in PROFILES:
            raise ValueError(f"Unknown profile '{profile}'. Choose from {PROFILES}")
        with self._lock:
            self.profile = profile
            was_running = self.running
            self._reset_state()
            self.running = was_running
            self._log("info", "control", f"Machine profile set to '{profile}' (simulation restarted)")

    def inject(self, sensor: str, kind: str, magnitude: float | None = None) -> dict:
        """Inject a fault on one sensor. kind 'none' restores that sensor."""
        if sensor not in MODALITIES:
            raise ValueError(f"Unknown sensor '{sensor}'. Choose from {MODALITIES}")
        if kind not in FAULT_KINDS:
            raise ValueError(f"Unknown fault kind '{kind}'. Choose from {FAULT_KINDS}")
        if kind == "none":
            return self.restore(sensor)
        value = DEFAULT_MAGNITUDE[kind] if magnitude is None else float(magnitude)
        if kind in MAX_MAGNITUDE and not 0.0 < value <= MAX_MAGNITUDE[kind]:
            raise ValueError(f"{kind} magnitude must be in (0, {MAX_MAGNITUDE[kind]}]")
        fault = SensorFault(kind, value)
        with self._lock:
            self.faults[sensor] = fault
            self.fault_since[sensor] = self.t
            detail = f" (magnitude {value:g})" if kind in MAX_MAGNITUDE else ""
            self._log("warning", "control", f"Injected fault on {sensor}: {kind}{detail}")
            return self.controls()

    def restore(self, sensor: str | None = None) -> dict:
        """Remove the injected fault from one sensor, or from all of them."""
        if sensor is not None and sensor not in MODALITIES:
            raise ValueError(f"Unknown sensor '{sensor}'. Choose from {MODALITIES}")
        with self._lock:
            targets = [sensor] if sensor else list(self.faults)
            for m in targets:
                if self.faults.pop(m, None) is not None:
                    self.fault_since.pop(m, None)
                    self._log("info", "control", f"Restored {m} sensor")
            return self.controls()

    def controls(self) -> dict:
        with self._lock:
            return {"running": self.running, "profile": self.profile, "window": self.t,
                    "profiles": list(PROFILES), "fault_kinds": [k for k in FAULT_KINDS if k != "none"],
                    "faults": {m: {"kind": f.kind, "magnitude": f.magnitude, "since_window": self.fault_since[m]}
                               for m, f in self.faults.items()}}

    def events_since(self, last_id: int = 0) -> list[dict]:
        with self._lock:
            return [e for e in self.events if e["id"] > last_id]

    def history_points(self) -> list[dict]:
        with self._lock:
            return list(self.history)

    def snapshot(self) -> dict:
        with self._lock:
            return {"controls": self.controls(), "frame": self.last_frame, "metrics": self._metrics()}

    # ------------------------------------------------------------------- tick
    def tick(self) -> dict:
        """Advance the machine by one window and return the frame."""
        with self._lock:
            if self.i >= self.run.n_windows:
                self.run = self._new_run()
                self.i = 0
                self._log("info", "machine", "New machine session started")
            clean = self.run.window(self.i)
            observed = {}
            for m in MODALITIES:
                fault = self.faults.get(m, SensorFault())
                elapsed = self.t - self.fault_since.get(m, self.t)
                observed[m] = apply_fault(clean[m], m, fault, self.rng, elapsed)

            res = self.fusion.analyze(observed)
            events = self.recovery.observe(self.t, res)
            health = self.estimator.assess(res)
            truth = {m: (extract_features(m, clean[m]) if m in self.faults else res.features.get(m))
                     for m in MODALITIES}
            for m in MODALITIES:
                if truth[m] is None:
                    truth[m] = extract_features(m, clean[m])

            frame = self._build_frame(res, health, events, observed, truth)
            self.history.append(self._history_point(frame))
            self.last_frame = frame
            self.t += 1
            self.i += 1
            return frame

    # ------------------------------------------------------------ frame build
    def _build_frame(self, res, health, events, observed, truth) -> dict:
        sensors = {}
        for m in MODALITIES:
            kidx = FEATURE_NAMES[m].index(KEY_TRACE[m])
            h = res.health[m]
            rec = self.recovery.adjust(res.reconstructions[m]) if m in res.reconstructions else None
            is_observed = h.available and m in res.features
            source = "observed" if is_observed else ("reconstructed" if rec is not None and rec.available else "unavailable")

            trace = {"feature": KEY_TRACE[m], "unit": UNITS[m] if m == "temperature" else "relative",
                     "observed": float(res.features[m][kidx]) if is_observed else None,
                     "reconstructed": None, "lower": None, "upper": None,
                     "truth": float(truth[m][kidx])}
            reconstruction = None
            if source == "reconstructed":
                trace.update(reconstructed=float(rec.mean[0][kidx]), lower=float(rec.lower[0][kidx]),
                             upper=float(rec.upper[0][kidx]))
                reconstruction = rec.summary()
                reconstruction["features"] = {
                    name: {"value": float(rec.mean[0][j]), "lower": float(rec.lower[0][j]),
                           "upper": float(rec.upper[0][j])} for j, name in enumerate(FEATURE_NAMES[m])}
                self._score_reconstruction(m, rec, truth[m], kidx)
            elif source == "unavailable" and rec is not None:
                reconstruction = rec.summary()

            fault = self.faults.get(m)
            sensors[m] = {
                "status": h.status, "reliability": h.reliability, "available": h.available, "reasons": h.reasons,
                "source": source,
                "injected_fault": {"kind": fault.kind, "magnitude": fault.magnitude} if fault else None,
                "weight": res.weights[m],
                "waveform": self._waveform(m, observed[m]),
                "features": {n: float(v) for n, v in zip(FEATURE_NAMES[m], res.features[m])} if is_observed else None,
                "trace": trace,
                "reconstruction": reconstruction,
            }
            previous = self._last_status.get(m)
            if previous is not None and previous != h.status:
                level = "info" if h.status == "online" else ("warning" if h.status == "degraded" else "critical")
                why = f" ({'; '.join(h.reasons)})" if h.reasons else ""
                self._log(level, "sensor-health", f"{m}: {previous} -> {h.status}{why}")
            self._last_status[m] = h.status

        for e in events:
            level = "info" if e.status in ("recovered", "reconnected") else "warning"
            self._log(level, "recovery", e.message)

        truth_condition = self.run.condition_name(self.i)
        self.cond_stats["windows"] += 1
        if health.available:
            self.cond_stats["correct"] += int(health.condition == truth_condition)
        else:
            self.cond_stats["not_assessed"] += 1
        if health.available:
            if health.condition == self._last_condition:
                self._pending_condition, self._pending_count = None, 0
            else:
                if health.condition == self._pending_condition:
                    self._pending_count += 1
                else:
                    self._pending_condition, self._pending_count = health.condition, 1
                if self._last_condition is None or self._pending_count >= 3:
                    if self._last_condition is not None:
                        self._log("warning" if health.condition != "normal" else "info", "machine-health",
                                  f"Estimated condition changed: {self._last_condition} -> {health.condition}")
                    self._last_condition = health.condition
                    self._pending_condition, self._pending_count = None, 0

        new_events = self.events_since(self._frame_event_id)
        self._frame_event_id = self._event_id
        return _clean({
            "t": self.t, "sim_time": self.t * SIGNALS.window_seconds, "running": self.running,
            "profile": self.profile, "mode": "simulation",
            "data_notice": "All data is SIMULATED",
            "controls": self.controls(),
            "sensors": sensors,
            "fusion": {"weights": res.weights, "consistency_z": res.consistency_z, "alerts": res.alerts},
            "health": health.to_dict(),
            "recovery": {"events": [e.to_dict() for e in events], "state": self.recovery.state()},
            "ground_truth": {"condition": truth_condition, "severity": float(self.run.severity[self.i]),
                             "note": "simulation ground truth; a real machine would not have this"},
            "metrics": self._metrics(),
            "events": new_events,
        })

    def _waveform(self, modality: str, x: np.ndarray) -> dict | None:
        n, stride, fs = WAVE_VIEW[modality]
        seg = np.asarray(x[:n:stride], dtype=float)
        if not np.isfinite(seg).any():
            return None
        return {"dt": stride / fs, "values": seg}

    def _score_reconstruction(self, m: str, rec, truth_vec: np.ndarray, kidx: int) -> None:
        scale = self.fusion.reconstruction.scalers[m].scale_
        err = np.abs(truth_vec - rec.mean[0])
        s = self.recon_stats[m]
        s["windows"] += 1
        s["nmae_sum"] += float(np.mean(err / scale))
        s["abs_sum"] += float(err[kidx])
        s["sq_sum"] += float(err[kidx] ** 2)
        s["inside_sum"] += float(np.mean((truth_vec >= rec.lower[0]) & (truth_vec <= rec.upper[0])))

    def _metrics(self) -> dict:
        recon = {}
        for m, s in self.recon_stats.items():
            n = s["windows"]
            recon[m] = {"windows_reconstructed": n, "key_feature": KEY_TRACE[m],
                        "mae": s["abs_sum"] / n if n else None,
                        "rmse": math.sqrt(s["sq_sum"] / n) if n else None,
                        "nmae_all_features": s["nmae_sum"] / n if n else None,
                        "interval_coverage": s["inside_sum"] / n if n else None}
        c = self.cond_stats
        assessed = c["windows"] - c["not_assessed"]
        return {"reconstruction": recon,
                "condition": {"windows": c["windows"], "assessed": assessed,
                              "accuracy": c["correct"] / assessed if assessed else None,
                              "not_assessed": c["not_assessed"]},
                "note": "scored against simulation ground truth"}

    @staticmethod
    def _history_point(frame: dict) -> dict:
        return {"t": frame["t"], "health_score": frame["health"]["health_score"],
                "condition": frame["health"]["condition"], "true_condition": frame["ground_truth"]["condition"],
                "sensors": {m: {"status": s["status"], "source": s["source"], "reliability": s["reliability"],
                                "weight": s["weight"], **{k: s["trace"][k] for k in
                                                          ("observed", "reconstructed", "lower", "upper", "truth")}}
                            for m, s in frame["sensors"].items()}}