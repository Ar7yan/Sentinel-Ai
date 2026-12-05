"""Sensor health engine for SENTINEL AI.

Looks at the RAW window of each sensor and answers: can this sensor be
trusted right now? For each modality it reports

    status       online | degraded | offline
    reliability  0.0 (useless) .. 1.0 (fully trusted)
    reasons      plain-language explanation of every problem found

Checks performed
    1. Availability  - disconnected (all NaN), mostly missing, flat-lined.
    2. Missing data  - scattered lost samples (dropout).
    3. Noise         - robust high-frequency noise floor compared with the
                       level learned from healthy training data.
    4. Drift         - DC offset on the AC-coupled vibration and acoustic
                       sensors, measured in standard deviations.
    5. Consistency   - OPTIONAL z-score supplied later by the fusion layer:
                       how far a sensor is from what the OTHER sensors predict.

Honest limitation
    A drifting temperature sensor cannot be recognised from its own window,
    because temperature has no zero reference. It is only visible through the
    cross-sensor consistency check (item 5). This module reports that
    openly in its evaluation.

Reliability = product of the individual check scores (treated as independent
ways a sensor can go wrong). All data is SIMULATED.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
from scipy import signal as sp_signal

from ml.config import (
    MODALITIES,
    MODELS_DIR,
    SIGNALS,
    STATUS_DEGRADED,
    STATUS_OFFLINE,
    STATUS_ONLINE,
    SignalConfig,
    ensure_directories,
)
from ml.data_generator import RunData, SensorFault, apply_fault, iter_split_runs
from ml.features import _repair as repair_window

logger = logging.getLogger(__name__)

BASELINE_PATH = MODELS_DIR / "sensor_health_baseline.json"

MAX_MISSING = 0.5               # at or above this fraction missing -> sensor treated as offline
FLATLINE_STD = 1e-6             # a window with less variation than this is flat-lined
DEGRADED_BELOW = 0.75           # reliability under this -> "degraded"

NOISE_FULL_LOSS_RATIO = 4.0     # noise this many times above the healthy limit -> reliability 0
DC_OK_Z, DC_FULL_LOSS_Z = 5.0, 25.0
CONSISTENCY_OK_Z, CONSISTENCY_FULL_LOSS_Z = 3.0, 12.0

# Frequency range (fraction of Nyquist) where machine signals are weak, so the
# median power there is a robust estimate of the sensor's own noise.
NOISE_BAND = {"vibration": (0.70, 1.0), "acoustic": (0.90, 1.0)}
NOISE_NPERSEG = {"vibration": 512, "acoustic": 2048}


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------
@dataclass
class SensorHealth:
    modality: str
    status: str
    reliability: float
    available: bool
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, float | None] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class ModalityBaseline:
    """What 'healthy' looks like for one sensor, learned from training data."""

    noise_ref: float      # 99th percentile of the healthy noise level
    noise_median: float
    dc_sigma: float       # std of the window-mean (DC) value of a healthy sensor


# ---------------------------------------------------------------------------
# Raw-window statistics
# ---------------------------------------------------------------------------
def _noise_level(modality: str, y: np.ndarray, cfg: SignalConfig) -> float:
    """Estimated sensor noise standard deviation of a repaired window."""
    if modality == "temperature":
        t = np.arange(y.size) / cfg.temperature_fs
        slope, intercept = np.polyfit(t, y, 1)
        return float(np.std(y - (slope * t + intercept)))

    fs = cfg.vibration_fs if modality == "vibration" else cfg.acoustic_fs
    freqs, psd = sp_signal.welch(y - y.mean(), fs=fs,
                                 nperseg=min(NOISE_NPERSEG[modality], y.size))
    nyquist = fs / 2.0
    lo, hi = NOISE_BAND[modality]
    mask = (freqs >= lo * nyquist) & (freqs <= hi * nyquist)
    # White noise of std s has one-sided PSD 2*s^2/fs, so s = sqrt(PSD * fs / 2).
    return float(np.sqrt(np.median(psd[mask]) * nyquist))


def _window_stats(modality: str, window: np.ndarray, cfg: SignalConfig) -> dict:
    x = np.asarray(window, dtype=np.float64)
    if x.ndim != 1 or x.size < 2:
        raise ValueError("A sensor window must be a 1-D array with at least 2 samples")

    stats = {"missing_fraction": float(np.mean(~np.isfinite(x))),
             "flatline": False, "noise": None, "dc": None}
    if stats["missing_fraction"] >= MAX_MISSING:
        return stats

    y = repair_window(x, MAX_MISSING)
    if y.std() < FLATLINE_STD:
        stats["flatline"] = True
        return stats
    stats["noise"] = _noise_level(modality, y, cfg)
    if modality != "temperature":
        stats["dc"] = float(np.nanmean(x))
    return stats


def _linear_score(value: float, ok_below: float, loss_at: float) -> float:
    """1.0 up to 'ok_below', falling linearly to 0.0 at 'loss_at'."""
    if value <= ok_below:
        return 1.0
    return float(np.clip(1.0 - (value - ok_below) / (loss_at - ok_below), 0.0, 1.0))


# ---------------------------------------------------------------------------
# Monitor
# ---------------------------------------------------------------------------
class SensorHealthMonitor:
    def __init__(self, baselines: dict[str, ModalityBaseline] | None = None,
                 cfg: SignalConfig = SIGNALS) -> None:
        self.baselines = baselines or {}
        self.cfg = cfg

    @property
    def is_fitted(self) -> bool:
        return all(m in self.baselines for m in MODALITIES)

    # -- learning healthy behaviour ------------------------------------------
    def fit(self, runs: Iterable[RunData], stride: int = 2) -> "SensorHealthMonitor":
        """Learn healthy-sensor baselines from fault-free runs (all machine conditions)."""
        noise: dict[str, list] = {m: [] for m in MODALITIES}
        dc: dict[str, list] = {m: [] for m in MODALITIES}
        for run in runs:
            for i in range(0, run.n_windows, stride):
                window = run.window(i)
                for m in MODALITIES:
                    s = _window_stats(m, window[m], self.cfg)
                    noise[m].append(s["noise"])
                    if s["dc"] is not None:
                        dc[m].append(s["dc"])
        for m in MODALITIES:
            if not noise[m]:
                raise ValueError(f"No healthy windows available to fit baseline for {m}")
            self.baselines[m] = ModalityBaseline(
                noise_ref=float(np.percentile(noise[m], 99)),
                noise_median=float(np.median(noise[m])),
                dc_sigma=float(max(np.std(dc[m]), 1e-6)) if dc[m] else 1.0,
            )
        logger.info("Sensor health baselines fitted")
        return self

    def save(self, path: Path = BASELINE_PATH) -> None:
        ensure_directories()
        path.write_text(json.dumps({m: asdict(b) for m, b in self.baselines.items()}, indent=2))

    @classmethod
    def load(cls, path: Path = BASELINE_PATH, cfg: SignalConfig = SIGNALS) -> "SensorHealthMonitor":
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run 'python -m ml.sensor_health' first.")
        raw = json.loads(path.read_text())
        return cls({m: ModalityBaseline(**v) for m, v in raw.items()}, cfg)

    # -- assessing a window ---------------------------------------------------
    def assess_modality(self, modality: str, window: np.ndarray,
                        consistency_z: float | None = None) -> SensorHealth:
        if modality not in MODALITIES:
            raise ValueError(f"Unknown modality '{modality}'. Choose from {MODALITIES}")
        if not self.is_fitted:
            raise RuntimeError("Monitor has no baselines. Call fit() or load() first.")

        base = self.baselines[modality]
        s = _window_stats(modality, window, self.cfg)
        missing = s["missing_fraction"]
        metrics: dict[str, float | None] = {
            "missing_fraction": missing, "noise_ratio": None, "dc_z": None,
            "consistency_z": consistency_z,
        }

        if missing >= MAX_MISSING:
            reason = ("disconnected: no valid data received" if missing >= 1.0
                      else f"unavailable: {missing:.0%} of samples missing")
            return SensorHealth(modality, STATUS_OFFLINE, 0.0, False, [reason], metrics)
        if s["flatline"]:
            return SensorHealth(modality, STATUS_OFFLINE, 0.0, False,
                                ["flat-lined: output is constant"], metrics)

        reliability, reasons = 1.0, []

        def apply(score: float, reason: str) -> None:
            nonlocal reliability
            reliability *= score
            if score < 0.9:
                reasons.append(reason)

        if missing > 0.0:
            apply(_linear_score(missing, 0.0, MAX_MISSING), f"{missing:.0%} of samples missing")

        ratio = s["noise"] / base.noise_ref
        metrics["noise_ratio"] = ratio
        noise_score = 1.0 if ratio <= 1.0 else float(
            np.clip(1.0 - np.log(ratio) / np.log(NOISE_FULL_LOSS_RATIO), 0.0, 1.0))
        apply(noise_score, f"abnormal noise: {ratio:.1f}x the healthy limit")

        if s["dc"] is not None:
            dc_z = abs(s["dc"]) / base.dc_sigma
            metrics["dc_z"] = dc_z
            apply(_linear_score(dc_z, DC_OK_Z, DC_FULL_LOSS_Z), f"drift: DC offset of {dc_z:.0f} sigma")

        if consistency_z is not None:
            apply(_linear_score(abs(consistency_z), CONSISTENCY_OK_Z, CONSISTENCY_FULL_LOSS_Z),
                  f"inconsistent with other sensors (z={abs(consistency_z):.1f})")

        status = STATUS_DEGRADED if reliability < DEGRADED_BELOW else STATUS_ONLINE
        return SensorHealth(modality, status, float(reliability), True, reasons, metrics)

    def assess(self, window: dict[str, np.ndarray],
               consistency_z: dict[str, float] | None = None) -> dict[str, SensorHealth]:
        """Assess all three sensors of one synchronized window."""
        missing_keys = [m for m in MODALITIES if m not in window]
        if missing_keys:
            raise ValueError(f"Window is missing modalities: {missing_keys}")
        consistency_z = consistency_z or {}
        return {m: self.assess_modality(m, window[m], consistency_z.get(m)) for m in MODALITIES}


# ---------------------------------------------------------------------------
# Evaluation: python -m ml.sensor_health
# ---------------------------------------------------------------------------
SCENARIOS = (
    ("disconnect", SensorFault("disconnect"), 0),
    ("flatline", SensorFault("flatline"), 0),
    ("noise 0.25x ref", SensorFault("noise", 0.25), 0),
    ("noise 0.5x ref", SensorFault("noise", 0.5), 0),
    ("noise 1x ref", SensorFault("noise", 1.0), 0),
    ("noise 2x ref", SensorFault("noise", 2.0), 0),
    ("dropout 10%", SensorFault("dropout", 0.10), 0),
    ("dropout 30%", SensorFault("dropout", 0.30), 0),
    ("dropout 70%", SensorFault("dropout", 0.70), 0),
    ("drift, after 5 win", SensorFault("drift", 0.05), 5),
    ("drift, after 20 win", SensorFault("drift", 0.05), 20),
)


def _evaluate(monitor: SensorHealthMonitor) -> None:
    """Measure false alarms and detection rates on the separate calibration split."""
    rng = np.random.default_rng(7)
    clean = {m: [] for m in MODALITIES}
    for run in iter_split_runs("calibration"):
        for i in range(0, run.n_windows, 4):
            for m, w in run.window(i).items():
                clean[m].append(w)
    n = len(clean["vibration"])

    def rate(modality: str, fault: SensorFault, elapsed: int) -> tuple[float, float]:
        flagged, rel = 0, []
        for w in clean[modality]:
            h = monitor.assess_modality(modality, apply_fault(w, modality, fault, rng, elapsed))
            flagged += h.status != STATUS_ONLINE
            rel.append(h.reliability)
        return flagged / len(rel), float(np.mean(rel))

    print(f"\nEvaluation on {n} windows from the separate calibration split "
          "(fault applied to one sensor at a time)\n")
    far = [rate(m, SensorFault("none"), 0) for m in MODALITIES]
    print("FALSE ALARMS on clean sensors (share flagged, mean reliability):")
    for m, (r, rel) in zip(MODALITIES, far):
        print(f"  {m:<12}{r:>6.1%}   mean reliability {rel:.2f}")

    print(f"\n{'DETECTION (share flagged | mean reliability)':<46}" + "".join(f"{m:<18}" for m in MODALITIES))
    for name, fault, elapsed in SCENARIOS:
        cells = []
        for m in MODALITIES:
            r, rel = rate(m, fault, elapsed)
            cells.append(f"{r:>5.0%} | {rel:.2f}".ljust(18))
        print(f"  {name:<44}" + "".join(cells))

    window = {m: clean[m][0] for m in MODALITIES}
    before = monitor.assess_modality("vibration", window["vibration"])
    after = monitor.assess_modality("vibration", window["vibration"], consistency_z=8.0)
    print(f"\nCross-sensor inconsistency (z=8) lowers vibration reliability "
          f"{before.reliability:.2f} -> {after.reliability:.2f}: {after.reasons}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print("SENTINEL AI sensor health engine (all data is SIMULATED)")
    start = time.time()
    monitor = SensorHealthMonitor().fit(iter_split_runs("train"))
    monitor.save()
    print(f"\nBaselines learned from healthy training runs ({time.time() - start:.0f}s):")
    for m, b in monitor.baselines.items():
        dc_text = "n/a (no zero reference)" if m == "temperature" else f"{b.dc_sigma:.5f}"
        print(f"  {m:<12} noise median {b.noise_median:.4f}   healthy limit (p99) {b.noise_ref:.4f}   "
              f"DC sigma {dc_text}")
    print(f"Saved to: {BASELINE_PATH}")
    _evaluate(monitor)


if __name__ == "__main__":
    main()