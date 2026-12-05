"""Machine health estimation for SENTINEL AI.

Estimates the machine's operating condition (normal / warning / critical)
and a continuous severity (0 healthy .. 1 failing) from whichever sensors
are available, and measures how that degrades as sensors are removed.

Models (all trained on the TRAIN split only)
    One logistic-regression classifier and one ridge severity regressor for
    every non-empty combination of sensors (7 combinations).

Two ways to combine sensors
    subset  use the model trained for exactly the sensors that are present
    fusion  average the single-sensor models' outputs, weighted by the
            adaptive fusion weights (reliability x informativeness). A noisy
            or drifting sensor therefore counts for less instead of being
            trusted fully.

    gated   (default in the live system) use only sensors the health engine
            rates ONLINE and the subset model for exactly those sensors. If
            every remaining sensor is degraded, fall back to fusion and say
            the result has low reliability.

Baselines it is compared against
    majority      always predict the most common class (the "historical" answer)
    mean-impute   a full 3-sensor model where a missing sensor's features are
                  replaced by their training averages
    reconstruct   a full 3-sensor model where a missing sensor's features are
                  replaced by SENTINEL's reconstruction

Only real measurements enter the estimate. A reconstructed sensor is never
counted as evidence about machine health (see ml/fusion.py).

All data is SIMULATED, and the simulation is cleaner than real machinery,
so absolute accuracy here should not be expected on real equipment.
"""

from __future__ import annotations

import itertools
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.config import CONDITIONS, MODALITIES, MODELS_DIR, RESULTS_DIR, STATUS_ONLINE, ensure_directories
from ml.data_generator import SensorFault, apply_fault, iter_split_runs
from ml.features import FeatureSet, load_feature_set
from ml.fusion import FusionResult, SensorFusion
from ml.reconstruction import ReconstructionEngine

logger = logging.getLogger(__name__)

MODEL_PATH = MODELS_DIR / "health.joblib"
METRICS_PATH = RESULTS_DIR / "health_metrics.json"
METHODS = ("subset", "fusion")
STRATEGIES = ("gated", "fusion", "trust_all")


def _key(modalities) -> tuple[str, ...]:
    return tuple(m for m in MODALITIES if m in modalities)


def all_subsets() -> list[tuple[str, ...]]:
    return [c for r in (3, 2, 1) for c in itertools.combinations(MODALITIES, r)]


def subset_label(subset) -> str:
    return "+".join(m[:3] for m in subset) if subset else "none"


@dataclass
class HealthAssessment:
    available: bool
    condition: str | None = None
    probabilities: dict[str, float] = field(default_factory=dict)
    severity: float | None = None
    health_score: float | None = None      # 0..100, 100 = healthy
    certainty: float = 0.0                 # probability of the predicted class (model output, not guaranteed)
    sensors_used: list[str] = field(default_factory=list)
    method: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("available", "condition", "probabilities", "severity",
                                               "health_score", "certainty", "sensors_used", "method", "notes")}


class HealthEstimator:
    def __init__(self) -> None:
        self.classifiers: dict[tuple[str, ...], object] = {}
        self.regressors: dict[tuple[str, ...], object] = {}
        self.feature_means: dict[str, np.ndarray] = {}
        self.skill: dict[str, float] = {}      # per-sensor informativeness, used for default weights
        self.majority_class: int = 0           # most common TRAINING class (for the majority baseline)

    @property
    def is_fitted(self) -> bool:
        return bool(self.classifiers)

    @staticmethod
    def _stack(features: dict, subset) -> np.ndarray:
        return np.hstack([np.atleast_2d(features[m]) for m in subset])

    def fit(self, train: FeatureSet, skill: dict[str, float] | None = None) -> "HealthEstimator":
        for subset in all_subsets():
            x = self._stack(train.features, subset)
            self.classifiers[subset] = make_pipeline(
                StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)).fit(x, train.condition)
            self.regressors[subset] = make_pipeline(
                StandardScaler(), Ridge(alpha=1.0)).fit(x, train.severity)
        self.feature_means = {m: train.features[m].mean(axis=0) for m in MODALITIES}
        self.skill = dict(skill) if skill else {m: 1.0 for m in MODALITIES}
        self.majority_class = int(np.bincount(train.condition).argmax())
        return self

    # -- prediction -----------------------------------------------------------
    def _normalised_weights(self, avail, weights: dict[str, float] | None) -> dict[str, float] | None:
        raw = {m: (weights.get(m, 0.0) if weights is not None else self.skill[m]) for m in avail}
        total = sum(raw.values())
        return None if total <= 0 else {m: v / total for m, v in raw.items()}

    def predict(self, features: dict[str, np.ndarray], method: str = "fusion",
                weights: dict[str, float] | None = None):
        """Return (probabilities (n,3), severity (n,)) from the sensors present in `features`,
        or None if no sensor is present or all weights are zero."""
        if method not in METHODS:
            raise ValueError(f"Unknown method '{method}'. Choose from {METHODS}")
        if not self.is_fitted:
            raise RuntimeError("Estimator is not fitted. Call fit() or load() first.")
        avail = _key(features)
        if not avail:
            return None
        if method == "subset":
            x = self._stack(features, avail)
            return self.classifiers[avail].predict_proba(x), self.regressors[avail].predict(x)
        w = self._normalised_weights(avail, weights)
        if w is None:
            return None
        proba = sum(w[m] * self.classifiers[(m,)].predict_proba(np.atleast_2d(features[m])) for m in avail)
        severity = sum(w[m] * self.regressors[(m,)].predict(np.atleast_2d(features[m])) for m in avail)
        return proba, severity

    def _select_inputs(self, fusion: FusionResult, strategy: str):
        """Choose which sensors feed the estimate. Returns (features, predict_method, weights, notes)."""
        feats = {m: v[None, :] for m, v in fusion.features.items()}
        if strategy == "trust_all":
            return feats, "subset", None, []
        if strategy == "fusion":
            return feats, "fusion", fusion.weights, []
        if strategy == "gated":
            online = {m: v for m, v in feats.items() if fusion.health[m].status == STATUS_ONLINE}
            if online:
                ignored = [m for m in feats if m not in online]
                notes = [f"ignored degraded sensor(s): {', '.join(ignored)}"] if ignored else []
                return online, "subset", None, notes
            if feats:
                return feats, "fusion", fusion.weights, ["every remaining sensor is degraded: low reliability"]
            return feats, "subset", None, []
        raise ValueError(f"Unknown strategy '{strategy}'. Choose from {STRATEGIES}")

    def assess(self, fusion: FusionResult, strategy: str = "gated") -> HealthAssessment:
        """Machine health from one fusion result. Only real measurements are used."""
        feats, method, weights, notes = self._select_inputs(fusion, strategy)
        out = self.predict(feats, method, weights)
        if out is None:
            return HealthAssessment(False, notes=["No usable sensor: machine condition cannot be assessed."])
        proba, severity = out
        idx = int(np.argmax(proba[0]))
        sev = float(np.clip(severity[0], 0.0, 1.0))
        used = [m for m in MODALITIES if m in feats]
        missing = [m for m in MODALITIES if m not in used]
        if missing:
            notes.append("estimated without: " + ", ".join(missing) + " (reconstructed values are not used as evidence)")
        return HealthAssessment(True, CONDITIONS[idx], {c: float(p) for c, p in zip(CONDITIONS, proba[0])},
                                sev, 100.0 * (1.0 - sev), float(proba[0][idx]), used, strategy, notes)

    # -- persistence ----------------------------------------------------------
    def save(self, path: Path = MODEL_PATH) -> None:
        ensure_directories()
        joblib.dump({"classifiers": self.classifiers, "regressors": self.regressors,
                     "feature_means": self.feature_means, "skill": self.skill,
                     "majority_class": self.majority_class}, path, compress=3)

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "HealthEstimator":
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run 'python -m ml.health_classifier' first.")
        blob = joblib.load(path)
        est = cls()
        est.classifiers, est.regressors = blob["classifiers"], blob["regressors"]
        est.feature_means, est.skill = blob["feature_means"], blob["skill"]
        est.majority_class = blob["majority_class"]
        return est


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def _scores(y_true: np.ndarray, y_pred: np.ndarray, sev_true=None, sev_pred=None) -> dict:
    out = {"accuracy": float(accuracy_score(y_true, y_pred)),
           "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=[0, 1, 2], zero_division=0)),
           "critical_recall": float(recall_score(y_true, y_pred, labels=[2], average="macro", zero_division=0))}
    if sev_true is not None:
        out["severity_mae"] = float(np.mean(np.abs(np.clip(sev_pred, 0, 1) - sev_true)))
    return out


def _removal_grid(est: HealthEstimator, engine: ReconstructionEngine, test: FeatureSet) -> dict:
    """Clean features with sensors removed: compare every method on the full test split."""
    y, sev = test.condition, test.severity
    majority = est.majority_class
    full = est.classifiers[MODALITIES]
    full_reg = est.regressors[MODALITIES]
    results = {}
    for subset in all_subsets():
        feats = {m: test.features[m] for m in subset}
        missing = [m for m in MODALITIES if m not in subset]
        row = {"majority": _scores(y, np.full_like(y, majority))}

        # mean-impute baseline
        filled = {m: (test.features[m] if m in subset else np.tile(est.feature_means[m], (len(y), 1)))
                  for m in MODALITIES}
        x_full = est._stack(filled, MODALITIES)
        row["mean_impute"] = _scores(y, full.predict(x_full), sev, full_reg.predict(x_full))

        # reconstruct-then-full-model
        recon = dict(feats)
        for m in missing:
            recon[m] = engine.predict(m, feats).mean
        x_rec = est._stack(recon, MODALITIES)
        row["reconstruct"] = _scores(y, full.predict(x_rec), sev, full_reg.predict(x_rec))

        for method in METHODS:
            proba, severity = est.predict(feats, method)
            row[f"sentinel_{method}"] = _scores(y, proba.argmax(axis=1), sev, severity)
        results["+".join(subset)] = row
    return results


NOISE_SCENARIOS = (
    ("all sensors clean", {}),
    ("acoustic noise 2x", {"acoustic": SensorFault("noise", 2.0)}),
    ("acoustic noise 4x", {"acoustic": SensorFault("noise", 4.0)}),
    ("vibration noise 2x", {"vibration": SensorFault("noise", 2.0)}),
    ("vibration + acoustic noise 2x", {"vibration": SensorFault("noise", 2.0), "acoustic": SensorFault("noise", 2.0)}),
)


def _noise_experiment(est: HealthEstimator, fusion: SensorFusion, split: str, stride: int) -> dict:
    """Raw windows with noisy (still connected) sensors, run through the full pipeline."""
    windows, truth, sev_true = [], [], []
    for run in iter_split_runs(split):
        for i in range(0, run.n_windows, stride):
            windows.append(run.window(i))
            truth.append(run.condition_index[i])
            sev_true.append(run.severity[i])
    truth, sev_true = np.array(truth), np.array(sev_true)
    rng = np.random.default_rng(23)

    results = {}
    for name, faults in NOISE_SCENARIOS:
        preds = {s: ([], []) for s in STRATEGIES}
        for window in windows:
            faulty = {m: apply_fault(window[m], m, faults.get(m, SensorFault()), rng) for m in MODALITIES}
            res = fusion.analyze(faulty)
            for strategy in STRATEGIES:
                feats, method, weights, _ = est._select_inputs(res, strategy)
                out = est.predict(feats, method, weights) if feats else None
                if out is None:  # nothing usable: fall back to the most common training class
                    preds[strategy][0].append(est.majority_class)
                    preds[strategy][1].append(0.0)
                else:
                    preds[strategy][0].append(int(out[0][0].argmax()))
                    preds[strategy][1].append(float(out[1][0]))
        results[name] = {s: _scores(truth, np.array(v[0]), sev_true, np.array(v[1])) for s, v in preds.items()}
    return {"windows": len(windows), "scenarios": results}


def _print_removal(grid: dict) -> None:
    print("\nMACHINE CONDITION WITH SENSORS REMOVED (held-out test runs, all 2400 windows)")
    print("accuracy / macro-F1 / critical-recall.  Majority = always guess the most common class.\n")
    print(f"{'sensors left':<32}{'majority':<19}{'mean-impute':<19}{'reconstruct':<19}"
          f"{'SENTINEL subset':<19}{'SENTINEL fusion':<19}")
    cell = lambda s: f"{s['accuracy']:.2f}/{s['macro_f1']:.2f}/{s['critical_recall']:.2f}".ljust(19)
    for key, row in grid.items():
        print(f"{key:<32}{cell(row['majority'])}{cell(row['mean_impute'])}{cell(row['reconstruct'])}"
              f"{cell(row['sentinel_subset'])}{cell(row['sentinel_fusion'])}")
    print("\nSeverity error (MAE, severity runs 0..1) with sensors removed:")
    print(f"{'sensors left':<32}{'mean-impute':<14}{'reconstruct':<14}{'SENTINEL subset':<17}{'SENTINEL fusion':<17}")
    for key, row in grid.items():
        print(f"{key:<32}{row['mean_impute']['severity_mae']:<14.3f}{row['reconstruct']['severity_mae']:<14.3f}"
              f"{row['sentinel_subset']['severity_mae']:<17.3f}{row['sentinel_fusion']['severity_mae']:<17.3f}")


def _print_noise(noise: dict) -> None:
    print(f"\nNOISY (BUT CONNECTED) SENSORS - full pipeline on {noise['windows']} raw test windows")
    print("accuracy / macro-F1 / critical-recall / severity-MAE\n")
    print(f"{'scenario':<32}{'trust every sensor':<28}{'SENTINEL fusion':<28}{'SENTINEL gated':<28}")
    cell = lambda s: (f"{s['accuracy']:.2f}/{s['macro_f1']:.2f}/{s['critical_recall']:.2f}/{s['severity_mae']:.3f}").ljust(28)
    for name, row in noise["scenarios"].items():
        print(f"{name:<32}{cell(row['trust_all'])}{cell(row['fusion'])}{cell(row['gated'])}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print("SENTINEL AI machine health estimation (all data is SIMULATED)\n")
    train, test = load_feature_set("train"), load_feature_set("test")
    fusion = SensorFusion.load()
    est = HealthEstimator().fit(train, fusion.skill)
    est.save()
    print(f"Trained {len(est.classifiers)} classifiers + {len(est.regressors)} severity models on {train.n_windows} "
          f"training windows. Test classes (normal/warning/critical): {np.bincount(test.condition).tolist()}")

    grid = _removal_grid(est, fusion.reconstruction, test)
    _print_removal(grid)

    start = time.time()
    # Strategy choice is made on the CALIBRATION runs; the TEST runs are only used for the final report.
    val = _noise_experiment(est, fusion, "calibration", stride=12)
    faulty = [r for name, r in val["scenarios"].items() if name != "all sensors clean"]
    print("\nSTRATEGY SELECTION on calibration runs - mean accuracy over the four noisy scenarios:")
    for strategy in STRATEGIES:
        print(f"  {strategy:<10}{np.mean([r[strategy]['accuracy'] for r in faulty]):.3f}")
    noise = _noise_experiment(est, fusion, "test", stride=10)
    print(f"\n(noise experiments took {time.time() - start:.0f}s)")
    _print_noise(noise)

    ensure_directories()
    METRICS_PATH.write_text(json.dumps({"data": "SIMULATED", "removal_grid": grid, "noise_experiment": noise,
                                         "strategy_selection_calibration": val}, indent=2))
    print(f"\nSaved model to: {MODEL_PATH}")
    print(f"Saved metrics to: {METRICS_PATH}")


if __name__ == "__main__":
    main()