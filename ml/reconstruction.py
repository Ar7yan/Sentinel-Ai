"""Missing-sensor reconstruction for SENTINEL AI.

When a sensor is unavailable, predict ITS FEATURES from the sensors that
still work. One regression model is trained for every (missing sensor,
available sensors) combination:

    missing vibration     <- acoustic + temperature | acoustic only | temperature only
    missing acoustic      <- vibration + temperature | vibration only | temperature only
    missing temperature   <- vibration + acoustic | vibration only | acoustic only

So a double failure simply uses the single-sensor models, and if nothing is
available we fall back to the historical mean and say so.

Model: Extra-Trees ensemble (multi-output regression). Besides the mean
prediction we return the SPREAD of the individual trees. That spread is the
raw material for the uncertainty engine (next step), which calibrates it
against real errors.

What is reconstructed: FEATURES (RMS, band energies, ...), never raw
waveforms. Output is always an estimate, never an observed measurement.

Run  python -m ml.reconstruction  to train, evaluate on the held-out test
split, and save results. All data is SIMULATED.
"""

from __future__ import annotations

import itertools
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from scipy import stats as sp_stats
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.config import MODALITIES, MODELS_DIR, RESULTS_DIR, SEED, ensure_directories
from ml.features import FEATURE_NAMES, FeatureSet, load_feature_set

logger = logging.getLogger(__name__)

MODEL_PATH = MODELS_DIR / "reconstruction.joblib"
METRICS_PATH = RESULTS_DIR / "reconstruction_metrics.json"
RELIABLE_R2 = 0.5   # mean R^2 below this is reported as a WEAK reconstruction


def available_subsets(target: str) -> list[tuple[str, ...]]:
    """All non-empty combinations of the other sensors, largest first."""
    others = [m for m in MODALITIES if m != target]
    return [c for r in range(len(others), 0, -1) for c in itertools.combinations(others, r)]


def _stack(features: dict[str, np.ndarray], modalities: tuple[str, ...]) -> np.ndarray:
    for m in modalities:
        arr = np.asarray(features[m])
        if arr.ndim != 2 or arr.shape[1] != len(FEATURE_NAMES[m]):
            raise ValueError(f"{m} features must have shape (n, {len(FEATURE_NAMES[m])}), got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError(f"{m} features contain NaN/inf. Pass only modalities that are available.")
    return np.hstack([np.asarray(features[m]) for m in modalities]).astype(np.float32)


@dataclass
class ReconstructionResult:
    target: str
    mean: np.ndarray        # (n, n_features) reconstructed feature estimates
    spread: np.ndarray      # (n, n_features) std of the ensemble members, same units
    inputs: tuple[str, ...]  # sensors actually used
    method: str             # human-readable description


class ReconstructionEngine:
    def __init__(self, n_estimators: int = 60, min_samples_leaf: int = 8,
                 max_features: float = 0.7, seed: int = SEED) -> None:
        self.n_estimators = n_estimators
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed
        self.scalers: dict[str, StandardScaler] = {}
        self.models: dict[tuple[str, tuple[str, ...]], ExtraTreesRegressor] = {}

    @property
    def is_fitted(self) -> bool:
        return bool(self.models)

    def fit(self, train: FeatureSet) -> "ReconstructionEngine":
        for target in MODALITIES:
            scaler = StandardScaler().fit(train.features[target])
            self.scalers[target] = scaler
            # Targets are standardised so large-valued features (Hz) don't dominate tree splits.
            y = scaler.transform(train.features[target])
            for subset in available_subsets(target):
                model = ExtraTreesRegressor(
                    n_estimators=self.n_estimators, min_samples_leaf=self.min_samples_leaf,
                    max_features=self.max_features, n_jobs=-1, random_state=self.seed,
                ).fit(_stack(train.features, subset), y)
                self.models[(target, subset)] = model
                logger.info("  trained %s <- %s", target, "+".join(subset))
        return self

    def predict(self, target: str, features: dict[str, np.ndarray]) -> ReconstructionResult:
        """Reconstruct `target` from whichever OTHER sensors appear in `features`."""
        if target not in MODALITIES:
            raise ValueError(f"Unknown modality '{target}'. Choose from {MODALITIES}")
        if not self.is_fitted:
            raise RuntimeError("Engine is not fitted. Call fit() or load() first.")

        scaler = self.scalers[target]
        usable = tuple(m for m in MODALITIES if m != target and m in features)

        if not usable:
            n = len(next(iter(features.values()))) if features else 1
            return ReconstructionResult(
                target, np.tile(scaler.mean_, (n, 1)), np.tile(scaler.scale_, (n, 1)), (),
                "historical mean (no other sensor available)")

        model = self.models[(target, usable)]
        x = _stack(features, usable)
        per_tree = np.stack([tree.predict(x) for tree in model.estimators_])  # (trees, n, f) standardised
        mean = scaler.inverse_transform(per_tree.mean(axis=0))
        spread = per_tree.std(axis=0) * scaler.scale_
        method = f"Extra-Trees ensemble ({self.n_estimators} trees) from " + " + ".join(usable)
        return ReconstructionResult(target, mean, spread, usable, method)

    def save(self, path: Path = MODEL_PATH) -> None:
        ensure_directories()
        joblib.dump({"scalers": self.scalers, "models": self.models, "n_estimators": self.n_estimators,
                     "min_samples_leaf": self.min_samples_leaf, "max_features": self.max_features,
                     "seed": self.seed}, path, compress=3)

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "ReconstructionEngine":
        if not path.exists():
            raise FileNotFoundError(f"{path} not found. Run 'python -m ml.reconstruction' first.")
        blob = joblib.load(path)
        engine = cls(blob["n_estimators"], blob["min_samples_leaf"], blob["max_features"], blob["seed"])
        engine.scalers, engine.models = blob["scalers"], blob["models"]
        return engine


# ---------------------------------------------------------------------------
# Evaluation on the held-out test split
# ---------------------------------------------------------------------------
def _metrics(y_true: np.ndarray, y_pred: np.ndarray, scale: np.ndarray) -> dict:
    err = y_pred - y_true
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "nmae": float(np.mean(np.abs(err) / scale)),     # MAE relative to each feature's typical spread
        "nrmse": float(np.mean(np.sqrt(np.mean(err ** 2, axis=0)) / scale)),
        "r2_per_feature": [float(v) for v in r2_score(y_true, y_pred, multioutput="raw_values")],
        "mae_per_feature": [float(v) for v in np.mean(np.abs(err), axis=0)],
        "rmse_per_feature": [float(v) for v in np.sqrt(np.mean(err ** 2, axis=0))],
    }


def _spread_error_correlation(spread: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Average Spearman rho between ensemble spread and absolute error, per feature."""
    rhos = []
    for j in range(y_true.shape[1]):
        if np.std(spread[:, j]) > 1e-12:
            rho = sp_stats.spearmanr(spread[:, j], np.abs(y_true[:, j] - y_pred[:, j])).statistic
            if np.isfinite(rho):
                rhos.append(rho)
    return float(np.mean(rhos)) if rhos else 0.0


def evaluate(engine: ReconstructionEngine, train: FeatureSet, test: FeatureSet) -> dict:
    """Compare SENTINEL with two baselines for every missing-sensor case."""
    results: dict = {}
    for target in MODALITIES:
        y_true = test.features[target]
        scaler = engine.scalers[target]
        mean_pred = np.tile(scaler.mean_, (len(y_true), 1))
        baseline = _metrics(y_true, mean_pred, scaler.scale_)
        results[target] = {}
        for subset in available_subsets(target):
            res = engine.predict(target, {m: test.features[m] for m in subset})
            ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(
                _stack(train.features, subset), train.features[target])
            ridge_pred = ridge.predict(_stack(test.features, subset))

            sentinel = _metrics(y_true, res.mean, scaler.scale_)
            sentinel["spread_error_rho"] = _spread_error_correlation(res.spread, y_true, res.mean)
            results[target]["+".join(subset)] = {
                "sentinel": sentinel,
                "ridge": _metrics(y_true, ridge_pred, scaler.scale_),
                "mean_baseline": baseline,
            }
    return results


def _print_report(results: dict) -> None:
    print("\nRECONSTRUCTION ON HELD-OUT TEST RUNS "
          "(R2: 1.0 perfect, 0 = no better than guessing the average)")
    header = (f"{'missing sensor':<15}{'reconstructed from':<24}{'SENTINEL':>9}{'Ridge':>8}{'Mean':>8}"
              f"{'nMAE':>8}{'base nMAE':>10}{'spread~err':>11}")
    print(header)
    for target, cases in results.items():
        for key, r in cases.items():
            weak = "  WEAK" if r["sentinel"]["r2"] < RELIABLE_R2 else ""
            print(f"{target:<15}{key:<24}{r['sentinel']['r2']:>9.2f}{r['ridge']['r2']:>8.2f}"
                  f"{r['mean_baseline']['r2']:>8.2f}{r['sentinel']['nmae']:>8.2f}"
                  f"{r['mean_baseline']['nmae']:>10.2f}{r['sentinel']['spread_error_rho']:>11.2f}{weak}")

    print("\nPER-FEATURE RESULTS when both other sensors are available (test runs):")
    print(f"{'sensor':<13}{'feature':<22}{'R2':>7}{'MAE':>11}{'RMSE':>11}")
    for target, cases in results.items():
        full = next(iter(cases.values()))["sentinel"]
        for j, name in enumerate(FEATURE_NAMES[target]):
            weak = "  weak" if full["r2_per_feature"][j] < RELIABLE_R2 else ""
            print(f"{target:<13}{name:<22}{full['r2_per_feature'][j]:>7.2f}"
                  f"{full['mae_per_feature'][j]:>11.4f}{full['rmse_per_feature'][j]:>11.4f}{weak}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print("SENTINEL AI reconstruction engine (all data is SIMULATED)\n")
    train, test = load_feature_set("train"), load_feature_set("test")
    print(f"Training windows: {train.n_windows} (from {len(np.unique(train.run_ids))} runs) | "
          f"test windows: {test.n_windows} (from {len(np.unique(test.run_ids))} different runs)\n")

    start = time.time()
    engine = ReconstructionEngine().fit(train)
    engine.save()
    size_mb = MODEL_PATH.stat().st_size / 1e6
    print(f"\nTrained {len(engine.models)} models in {time.time() - start:.0f}s | saved {MODEL_PATH.name} ({size_mb:.0f} MB)")

    results = evaluate(engine, train, test)
    _print_report(results)

    ensure_directories()
    METRICS_PATH.write_text(json.dumps({
        "data": "SIMULATED", "train_windows": train.n_windows, "test_windows": test.n_windows,
        "feature_names": {m: list(FEATURE_NAMES[m]) for m in MODALITIES}, "results": results,
    }, indent=2))
    print(f"\nSaved metrics to: {METRICS_PATH}")


if __name__ == "__main__":
    main()