"""Adaptive multimodal fusion for SENTINEL AI.

One call, `SensorFusion.analyze(raw_window)`, runs the whole pipeline for one
synchronized window and returns a FusionResult:

    1. Sensor health   - status + reliability per sensor (raw-signal checks)
    2. Features        - extracted only from sensors that are available
    3. Consistency     - do the sensors agree with each other? Disagreement
                         lowers reliability of the sensor to blame
    4. Reconstruction  - every unavailable sensor is estimated (with
                         uncertainty and confidence) from the trusted others
    5. Fusion weights  - how much each sensor should count, proportional to
                         reliability x informativeness, summing to 1

Consistency rules (who gets blamed?)
    * vibration and acoustic share most of their information, so each is
      predicted from the other and compared with what was measured.
    * If they disagree and one of them was ALREADY flagged by its own raw-signal
      checks, the disagreement is explained: no extra penalty.
    * If they disagree and neither was flagged, we cannot tell which is wrong,
      so both are penalised.
    * Temperature is checked against vibration + acoustic, but only when those
      two agree with each other (otherwise their prediction cannot be trusted).
    * Temperature is a weak reconstruction target, so only LARGE temperature
      faults will be caught this way. The evaluation reports exactly how large.

Reconstructed values never increase information: a reconstructed sensor gets
fusion weight 0, because its numbers were computed from sensors that are
already counted. Reconstruction exists to fill the display, support recovery
checks and quantify what is lost, not to add evidence.

All data is SIMULATED.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
from ml.features import FeatureSet, extract_features, load_feature_set
from ml.reconstruction import ReconstructionEngine
from ml.sensor_health import SensorHealth, SensorHealthMonitor
from ml.uncertainty import UncertainReconstruction, UncertaintyEngine

logger = logging.getLogger(__name__)

FUSION_PATH = MODELS_DIR / "fusion.json"
MIN_INPUT_RELIABILITY = 0.2     # sensors below this are not used as inputs for reconstruction
CONSISTENCY_FLAG_Z = 3.0        # disagreement threshold (robust z-score)
MIN_FEATURE_R2 = 0.5            # features below this are excluded from consistency checks
EXPLAINED_BELOW = 0.75          # a sensor under this reliability already "explains" a disagreement

# Consistency checks: (sensor checked, sensors it is predicted from)
CHECKS = {
    "vibration": ("acoustic",),
    "acoustic": ("vibration",),
    "temperature": ("vibration", "acoustic"),
}


@dataclass
class FusionResult:
    health: dict[str, SensorHealth]
    features: dict[str, np.ndarray]                    # only available sensors, shape (f,)
    reconstructions: dict[str, UncertainReconstruction]  # only unavailable sensors
    weights: dict[str, float]                          # sums to 1 (or all 0 if nothing usable)
    consistency_z: dict[str, float]
    alerts: list[str] = field(default_factory=list)

    @property
    def available(self) -> list[str]:
        return [m for m in MODALITIES if self.health[m].available]

    @property
    def unavailable(self) -> list[str]:
        return [m for m in MODALITIES if not self.health[m].available]

    def to_dict(self) -> dict:
        return {
            "health": {m: h.to_dict() for m, h in self.health.items()},
            "weights": self.weights,
            "consistency_z": self.consistency_z,
            "reconstructions": {m: r.summary() for m, r in self.reconstructions.items()},
            "alerts": self.alerts,
        }


class SensorFusion:
    def __init__(self, monitor: SensorHealthMonitor, reconstruction: ReconstructionEngine,
                 uncertainty: UncertaintyEngine, cfg: SignalConfig = SIGNALS) -> None:
        self.monitor = monitor
        self.reconstruction = reconstruction
        self.uncertainty = uncertainty
        self.cfg = cfg
        # Learned in fit(): spread of the window-level error of each consistency check, and
        # how informative each sensor is about machine severity.
        self.consistency_ref: dict[str, dict] = {}
        self.skill: dict[str, float] = {}

    @property
    def is_fitted(self) -> bool:
        return bool(self.consistency_ref) and bool(self.skill)

    # -- consistency ----------------------------------------------------------
    def _window_error(self, target: str, features: dict[str, np.ndarray]) -> np.ndarray:
        """Mean standardised absolute error of predicting `target` from CHECKS[target], per window."""
        subset = CHECKS[target]
        res = self.reconstruction.predict(target, {m: features[m] for m in subset})
        scale = self.reconstruction.scalers[target].scale_
        err = np.abs(features[target] - res.mean) / scale
        mask = self.consistency_ref.get(target, {}).get("use")
        if mask is not None:
            err = err[:, np.asarray(mask, dtype=bool)]
        return np.mean(err, axis=1)

    def fit(self, calibration: FeatureSet, train: FeatureSet) -> "SensorFusion":
        for target in MODALITIES:
            # Only features the models can actually predict (calibration R2 >= MIN_FEATURE_R2) take part
            # in the consistency check; unpredictable ones (pure sensor noise) would only dilute it.
            subset = CHECKS[target]
            res = self.reconstruction.predict(target, {m: calibration.features[m] for m in subset})
            r2 = r2_score(calibration.features[target], res.mean, multioutput="raw_values")
            use = [bool(v >= MIN_FEATURE_R2) for v in r2]
            if not any(use):
                use = [True] * len(use)
            self.consistency_ref[target] = {"use": use}
            err = self._window_error(target, calibration.features)
            med = float(np.median(err))
            mad = float(np.median(np.abs(err - med))) * 1.4826
            self.consistency_ref[target].update({"median": med, "mad": max(mad, 1e-6)})
        for m in MODALITIES:
            model = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(train.features[m], train.severity)
            r2 = r2_score(calibration.severity, model.predict(calibration.features[m]))
            self.skill[m] = float(np.clip(r2, 0.0, 1.0))
        return self

    def _consistency_z(self, target: str, features: dict[str, np.ndarray]) -> float:
        """Robust z-score of how badly `target` disagrees with the sensors that predict it."""
        row = {m: v[None, :] for m, v in features.items()}
        err = float(self._window_error(target, row)[0])
        ref = self.consistency_ref[target]
        return (err - ref["median"]) / ref["mad"]

    def save(self, path: Path = FUSION_PATH) -> None:
        ensure_directories()
        path.write_text(json.dumps({"consistency_ref": self.consistency_ref, "skill": self.skill}, indent=2))

    def load_params(self, path: Path = FUSION_PATH) -> "SensorFusion":
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run 'python -m ml.fusion' first.")
        raw = json.loads(path.read_text())
        self.consistency_ref, self.skill = raw["consistency_ref"], raw["skill"]
        return self

    @classmethod
    def load(cls, cfg: SignalConfig = SIGNALS) -> "SensorFusion":
        engine = ReconstructionEngine.load()
        return cls(SensorHealthMonitor.load(cfg=cfg), engine, UncertaintyEngine.load(engine), cfg).load_params()

    # -- main entry point -----------------------------------------------------
    def analyze(self, window: dict[str, np.ndarray]) -> FusionResult:
        """Run the full pipeline on one raw synchronized window."""
        if not self.is_fitted:
            raise RuntimeError("Fusion is not fitted. Call fit() or load() first.")
        missing_keys = [m for m in MODALITIES if m not in window]
        if missing_keys:
            raise ValueError(f"Window is missing modalities: {missing_keys}")

        health = self.monitor.assess(window)
        alerts: list[str] = []

        features: dict[str, np.ndarray] = {}
        for m in MODALITIES:
            if health[m].available:
                vec = extract_features(m, window[m], self.cfg)
                if np.isfinite(vec).all():
                    features[m] = vec
                else:  # features could not be computed even though raw checks passed
                    health[m] = SensorHealth(m, STATUS_OFFLINE, 0.0, False,
                                             ["no usable signal content"], health[m].metrics)
                    alerts.append(f"{m}: signal unusable, treated as offline")

        consistency_z = self._apply_consistency(window, health, features, alerts)

        reconstructions = self._reconstruct_missing(health, features)
        weights = self._weights(health)

        for m in MODALITIES:
            h = health[m]
            if h.status != STATUS_ONLINE:
                alerts.append(f"{m}: {h.status}" + (f" - {'; '.join(h.reasons)}" if h.reasons else ""))
        if not features:
            alerts.append("no usable sensors: machine condition cannot be assessed")
        return FusionResult(health, features, reconstructions, weights, consistency_z, alerts)

    def _apply_consistency(self, window, health, features, alerts) -> dict[str, float]:
        z: dict[str, float] = {}

        def penalise(modality: str, value: float) -> None:
            z[modality] = value
            health[modality] = self.monitor.assess_modality(modality, window[modality], consistency_z=value)

        if "vibration" in features and "acoustic" in features:
            zv = self._consistency_z("vibration", features)
            za = self._consistency_z("acoustic", features)
            z["pair_vibration_acoustic"] = min(zv, za)
            if min(zv, za) > CONSISTENCY_FLAG_Z:
                explained = (health["vibration"].reliability < EXPLAINED_BELOW
                             or health["acoustic"].reliability < EXPLAINED_BELOW)
                if not explained:
                    penalise("vibration", zv)
                    penalise("acoustic", za)
                    alerts.append("vibration and acoustic disagree and neither shows a fault of its own: "
                                  "cannot tell which sensor is wrong")
            elif "temperature" in features:
                zt = self._consistency_z("temperature", features)
                z["temperature"] = zt
                if zt > CONSISTENCY_FLAG_Z:
                    penalise("temperature", zt)
        return z

    def _reconstruct_missing(self, health, features) -> dict[str, UncertainReconstruction]:
        usable = {m: v[None, :] for m, v in features.items()
                  if health[m].reliability >= MIN_INPUT_RELIABILITY}
        reliability = {m: health[m].reliability for m in usable}
        out: dict[str, UncertainReconstruction] = {}
        for m in MODALITIES:
            if m not in features:
                out[m] = self.uncertainty.reconstruct(m, usable, reliability)
        return out

    def _weights(self, health) -> dict[str, float]:
        raw = {m: (health[m].reliability * self.skill[m] if m in health and health[m].available else 0.0)
               for m in MODALITIES}
        total = sum(raw.values())
        return {m: (v / total if total > 0 else 0.0) for m, v in raw.items()}


# ---------------------------------------------------------------------------
# Evaluation: python -m ml.fusion
# ---------------------------------------------------------------------------
def _sample_windows(split: str, stride: int) -> list[tuple[int, dict[str, np.ndarray]]]:
    out = []
    for run in iter_split_runs(split):
        for i in range(0, run.n_windows, stride):
            out.append((run.run_id * 1000 + i, run.window(i)))
    return out


def _run_scenario(fusion: SensorFusion, windows, faults: dict[str, SensorFault], elapsed: int, rng) -> dict:
    flagged = {m: 0 for m in MODALITIES}
    rel = {m: [] for m in MODALITIES}
    wts = {m: [] for m in MODALITIES}
    conf, unc = {m: [] for m in MODALITIES}, {m: [] for m in MODALITIES}
    for _, window in windows:
        faulty = {m: apply_fault(window[m], m, faults.get(m, SensorFault()), rng, elapsed) for m in MODALITIES}
        res = fusion.analyze(faulty)
        for m in MODALITIES:
            flagged[m] += res.health[m].status != STATUS_ONLINE
            rel[m].append(res.health[m].reliability)
            wts[m].append(res.weights[m])
            if m in res.reconstructions and res.reconstructions[m].available:
                conf[m].append(res.reconstructions[m].confidence)
                unc[m].append(res.reconstructions[m].uncertainty)
    n = len(windows)
    return {"flagged": {m: flagged[m] / n for m in MODALITIES},
            "reliability": {m: float(np.mean(rel[m])) for m in MODALITIES},
            "weights": {m: float(np.mean(wts[m])) for m in MODALITIES},
            "confidence": {m: (float(np.mean(conf[m])) if conf[m] else None) for m in MODALITIES},
            "uncertainty": {m: (float(np.mean(unc[m])) if unc[m] else None) for m in MODALITIES}}


SCENARIOS = (
    ("A  normal operation", {}, 0),
    ("B  vibration disconnected", {"vibration": SensorFault("disconnect")}, 0),
    ("C  acoustic noise 2x", {"acoustic": SensorFault("noise", 2.0)}, 0),
    ("D  vibration + acoustic disconnected",
     {"vibration": SensorFault("disconnect"), "acoustic": SensorFault("disconnect")}, 0),
    ("   acoustic disconnected", {"acoustic": SensorFault("disconnect")}, 0),
    ("   temperature disconnected", {"temperature": SensorFault("disconnect")}, 0),
    ("   temperature drift (+3 C)", {"temperature": SensorFault("drift", 0.05)}, 20),
    ("   temperature drift (+9 C)", {"temperature": SensorFault("drift", 0.05)}, 60),
    ("   temperature drift (+15 C)", {"temperature": SensorFault("drift", 0.05)}, 100),
    ("   all sensors disconnected", {m: SensorFault("disconnect") for m in MODALITIES}, 0),
)


def _print_report(rows: list[tuple[str, dict]]) -> None:
    print(f"\n{'scenario':<39}{'flagged (V/A/T)':<18}{'reliability (V/A/T)':<21}{'fusion weights (V/A/T)':<24}")
    for name, r in rows:
        f = "/".join(f"{r['flagged'][m]:.0%}" for m in MODALITIES)
        q = "/".join(f"{r['reliability'][m]:.2f}" for m in MODALITIES)
        w = "/".join(f"{r['weights'][m]:.2f}" for m in MODALITIES)
        print(f"{name:<39}{f:<18}{q:<21}{w:<24}")
    print("\nRECONSTRUCTION QUALITY DURING FAILURES (mean over windows, only sensors that were missing)")
    for name, r in rows:
        parts = [f"{m}: conf {r['confidence'][m]:.2f} / unc {r['uncertainty'][m]:.2f}"
                 for m in MODALITIES if r["confidence"][m] is not None]
        print(f"  {name:<37}" + ("   ".join(parts) if parts else "(nothing reconstructed)"))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print("SENTINEL AI adaptive fusion (all data is SIMULATED)\n")
    engine = ReconstructionEngine.load()
    fusion = SensorFusion(SensorHealthMonitor.load(), engine, UncertaintyEngine.load(engine))
    fusion.fit(load_feature_set("calibration"), load_feature_set("train"))
    fusion.save()

    print("How informative each sensor is about machine severity (calibration R2, used in fusion weights):")
    for m in MODALITIES:
        print(f"  {m:<12}{fusion.skill[m]:.2f}")
    print("\nConsistency baselines (typical disagreement between sensors on healthy-sensor data):")
    for m, ref in fusion.consistency_ref.items():
        print(f"  {m:<12}median error {ref['median']:.3f}   robust spread {ref['mad']:.3f}   "
              f"features used {sum(ref['use'])}/{len(ref['use'])}")

    windows = _sample_windows("test", stride=20)
    print(f"\nEvaluating on {len(windows)} windows from the held-out test runs "
          "(this takes a minute)...")
    rng = np.random.default_rng(11)
    start = time.time()
    rows = [(name, _run_scenario(fusion, windows, faults, elapsed, rng)) for name, faults, elapsed in SCENARIOS]
    print(f"Done in {time.time() - start:.0f}s")
    _print_report(rows)

    from ml.config import RESULTS_DIR
    ensure_directories()
    (RESULTS_DIR / "fusion_scenarios.json").write_text(json.dumps(
        {"data": "SIMULATED", "windows": len(windows),
         "scenarios": [{"name": n.strip(), **r} for n, r in rows]}, indent=2))
    print(f"\nSaved fusion parameters to: {FUSION_PATH}")


if __name__ == "__main__":
    main()