"""Uncertainty engine for SENTINEL AI.

Turns a reconstruction (a point estimate) into

    * a CALIBRATED prediction interval for every reconstructed feature
    * a separate CONFIDENCE score (0..1) for the whole reconstruction

Method: split conformal prediction. On the CALIBRATION split (runs the
models never trained on) we measure how large the real reconstruction errors
are for every (missing sensor, available sensors) case and every feature.
The interval half-width is the 90th percentile of those errors, so on new
runs about 90% of true values should fall inside. We then CHECK that claim on
the separate test split instead of just asserting it.

Two interval styles are compared:
    constant   half-width fixed per case and feature
    adaptive   half-width scaled by the ensemble spread of that prediction
The better one on calibration data is used.

Uncertainty and confidence are different things and are reported separately:
    uncertainty  how wide the interval is (in the units of the feature, and
                 as a share of the feature's natural variation)
    confidence   how much of the sensor's variation this kind of
                 reconstruction explains (calibration R^2), reduced further
                 if the sensors being used are themselves unreliable

When no other sensor is available there is NO estimate. We return
available=False and never invent a number.

Honest limit: calibration windows come from only a few runs, and windows
within one run are correlated, so coverage on a new run can vary. The
evaluation reports that per-run variation. All data is SIMULATED.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np

from ml.config import MODALITIES, MODELS_DIR, RESULTS_DIR, ensure_directories
from ml.features import FEATURE_NAMES, FeatureSet, load_feature_set
from ml.reconstruction import (
    ReconstructionEngine,
    available_subsets,
)

logger = logging.getLogger(__name__)

CALIBRATOR_PATH = MODELS_DIR / "uncertainty.joblib"
METRICS_PATH = RESULTS_DIR / "uncertainty_metrics.json"
COVERAGE_LEVEL = 0.90
SPREAD_FLOOR = 0.02   # in standardised units; prevents division by ~0 in adaptive scaling
MODES = ("constant", "adaptive")


@dataclass
class UncertainReconstruction:
    target: str
    available: bool
    inputs: tuple[str, ...]
    method: str
    mean: np.ndarray | None = None     # (n, f) estimates (NaN-free) or None
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None
    uncertainty: float = 1.0           # 0 (tight) .. 1 (as wide as natural variation); lower is better
    confidence: float = 0.0            # 0..1; higher is better
    is_observed: bool = False          # ALWAYS False: reconstructions are never measurements
    notes: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        return {"target": self.target, "available": self.available, "inputs": list(self.inputs),
                "method": self.method, "uncertainty": self.uncertainty, "confidence": self.confidence,
                "is_observed": self.is_observed, "notes": self.notes}


def _conformal_quantile(scores: np.ndarray, level: float) -> np.ndarray:
    """Finite-sample-corrected quantile per column of an (n, f) score matrix."""
    n = scores.shape[0]
    rank = min(math.ceil((n + 1) * level), n)
    return np.sort(scores, axis=0)[rank - 1]


class UncertaintyEngine:
    def __init__(self, engine: ReconstructionEngine, level: float = COVERAGE_LEVEL) -> None:
        if not 0.5 <= level < 1.0:
            raise ValueError("level must be in [0.5, 1.0)")
        self.engine = engine
        self.level = level
        # key -> {"mode", "q" (per feature, standardised), "r2": calibration R^2, "n": windows}
        self.cases: dict[tuple[str, tuple[str, ...]], dict] = {}

    @property
    def is_fitted(self) -> bool:
        return bool(self.cases)

    # -- calibration ----------------------------------------------------------
    def _standardised_errors(self, target: str, subset: tuple[str, ...], fs: FeatureSet):
        res = self.engine.predict(target, {m: fs.features[m] for m in subset})
        scale = self.engine.scalers[target].scale_
        truth = fs.features[target]
        err = np.abs(truth - res.mean) / scale
        spread = np.maximum(res.spread / scale, SPREAD_FLOOR)
        return err, spread

    def fit(self, calibration: FeatureSet) -> "UncertaintyEngine":
        for target in MODALITIES:
            for subset in available_subsets(target):
                err, spread = self._standardised_errors(target, subset, calibration)
                q_const = _conformal_quantile(err, self.level)
                q_adapt = _conformal_quantile(err / spread, self.level)

                # Pick the style with the narrower average interval at the same target coverage.
                width_const = float(np.mean(q_const))
                width_adapt = float(np.mean(q_adapt * spread))
                mode = "adaptive" if width_adapt < 0.95 * width_const else "constant"

                # Calibration R^2 in standardised units: 1 - mean squared error / variance (=1).
                r2 = float(1.0 - np.mean(err ** 2))
                self.cases[(target, subset)] = {
                    "mode": mode, "q_const": q_const, "q_adapt": q_adapt,
                    "r2": float(np.clip(r2, 0.0, 1.0)), "n": int(err.shape[0]),
                }
                logger.info("  calibrated %s <- %s (%s intervals)", target, "+".join(subset), mode)
        return self

    # -- prediction -----------------------------------------------------------
    def reconstruct(self, target: str, features: dict[str, np.ndarray],
                    input_reliability: dict[str, float] | None = None) -> UncertainReconstruction:
        """Estimate `target` features with intervals from whichever other sensors are in `features`.

        input_reliability: optional 0..1 reliability of each input sensor
        (from the sensor health engine). Confidence is capped by the least
        reliable sensor used.
        """
        if not self.is_fitted:
            raise RuntimeError("Uncertainty engine is not calibrated. Call fit() or load() first.")
        usable = tuple(m for m in MODALITIES if m != target and m in features)
        if not usable:
            return UncertainReconstruction(
                target, False, (), "no estimate: no other sensor is available",
                notes=["All sensors are unavailable; nothing can be inferred."])

        res = self.engine.predict(target, {m: features[m] for m in usable})
        case = self.cases[(target, usable)]
        scale = self.engine.scalers[target].scale_
        if case["mode"] == "adaptive":
            half = case["q_adapt"] * np.maximum(res.spread / scale, SPREAD_FLOOR) * scale
        else:
            half = np.broadcast_to(case["q_const"] * scale, res.mean.shape)

        # Share of natural variation covered by the interval: 0 tight .. 1 uninformative
        uncertainty = float(np.clip(np.mean(half / scale) / 2.0, 0.0, 1.0))
        confidence = case["r2"]
        notes = []
        if input_reliability:
            weakest = min(input_reliability.get(m, 1.0) for m in usable)
            if weakest < 1.0:
                confidence *= weakest
                notes.append(f"confidence reduced: weakest input sensor reliability is {weakest:.2f}")
        if case["r2"] < 0.5:
            notes.append(f"weak reconstruction: this combination explains only {case['r2']:.0%} of the variation")
        return UncertainReconstruction(
            target, True, usable, res.method, res.mean, res.mean - half, res.mean + half,
            uncertainty, float(confidence), False, notes)

    # -- persistence ----------------------------------------------------------
    def save(self, path: Path = CALIBRATOR_PATH) -> None:
        ensure_directories()
        joblib.dump({"level": self.level, "cases": self.cases}, path, compress=3)

    @classmethod
    def load(cls, engine: ReconstructionEngine, path: Path = CALIBRATOR_PATH) -> "UncertaintyEngine":
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run 'python -m ml.uncertainty' first.")
        blob = joblib.load(path)
        unc = cls(engine, blob["level"])
        unc.cases = blob["cases"]
        return unc


# ---------------------------------------------------------------------------
# Evaluation on the held-out test split
# ---------------------------------------------------------------------------
def evaluate(unc: UncertaintyEngine, test: FeatureSet) -> dict:
    results: dict = {}
    runs = np.unique(test.run_ids)
    for target in MODALITIES:
        results[target] = {}
        for subset in available_subsets(target):
            out = unc.reconstruct(target, {m: test.features[m] for m in subset})
            truth = test.features[target]
            inside = (truth >= out.lower) & (truth <= out.upper)
            per_run = [float(inside[test.run_ids == r].mean()) for r in runs]
            results[target]["+".join(subset)] = {
                "mode": unc.cases[(target, subset)]["mode"],
                "coverage": float(inside.mean()),
                "coverage_per_run_min": float(min(per_run)),
                "coverage_per_run_max": float(max(per_run)),
                "uncertainty": out.uncertainty,
                "confidence": out.confidence,
            }
    return results


def _print_report(results: dict, level: float) -> None:
    print(f"\nCALIBRATION CHECK ON HELD-OUT TEST RUNS (target coverage {level:.0%}: share of true feature values "
          "that fall inside the interval)")
    print(f"{'missing sensor':<15}{'reconstructed from':<24}{'style':<10}{'coverage':>9}{'worst run':>10}"
          f"{'best run':>9}{'uncertainty':>12}{'confidence':>11}")
    for target, cases in results.items():
        for key, r in cases.items():
            print(f"{target:<15}{key:<24}{r['mode']:<10}{r['coverage']:>9.1%}{r['coverage_per_run_min']:>10.0%}"
                  f"{r['coverage_per_run_max']:>9.0%}{r['uncertainty']:>12.2f}{r['confidence']:>11.2f}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print("SENTINEL AI uncertainty engine (all data is SIMULATED)\n")
    engine = ReconstructionEngine.load()
    calibration, test = load_feature_set("calibration"), load_feature_set("test")
    print(f"Calibration windows: {calibration.n_windows} (from {len(np.unique(calibration.run_ids))} runs) | "
          f"test windows: {test.n_windows} (from {len(np.unique(test.run_ids))} different runs)\n")

    unc = UncertaintyEngine(engine).fit(calibration)
    unc.save()
    results = evaluate(unc, test)
    _print_report(results, unc.level)

    # Demonstrate the three behaviours the dashboard relies on.
    print("\nBEHAVIOUR CHECKS")
    window = {m: test.features[m][:1] for m in MODALITIES}
    cases = [("vibration", {"acoustic": window["acoustic"], "temperature": window["temperature"]}, None),
             ("vibration", {"temperature": window["temperature"]}, None),
             ("vibration", {"acoustic": window["acoustic"], "temperature": window["temperature"]},
              {"acoustic": 0.4, "temperature": 1.0}),
             ("vibration", {}, None)]
    labels = ["vibration missing, 2 sensors left", "vibration missing, only temperature left",
              "vibration missing, acoustic reliability 0.40", "ALL sensors missing"]
    for label, (target, feats, rel) in zip(labels, cases):
        r = unc.reconstruct(target, feats, rel)
        if r.available:
            print(f"  {label:<46} uncertainty {r.uncertainty:.2f}  confidence {r.confidence:.2f}  observed={r.is_observed}")
        else:
            print(f"  {label:<46} -> {r.method}")

    ensure_directories()
    METRICS_PATH.write_text(json.dumps({"data": "SIMULATED", "target_coverage": unc.level,
                                         "results": results}, indent=2))
    print(f"\nSaved calibrator to: {CALIBRATOR_PATH}")
    print(f"Saved metrics to: {METRICS_PATH}")


if __name__ == "__main__":
    main()