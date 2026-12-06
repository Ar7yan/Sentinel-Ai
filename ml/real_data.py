"""Validate SENTINEL's core idea on REAL recordings (IM-VACD phone dataset).

Dataset: induction motors recorded with smartphones, 10 s per file.
  accelerometer x, y, z   ~99 Hz   (vibration modality, very low sample rate)
  microphone              ~47.6 kHz (acoustic modality)
Temperature does NOT exist in this dataset, so it is NOT tested here.

Questions answered (all on REAL data, nothing simulated):
  1. Can vibration features be reconstructed from sound features, and the reverse,
     better than a mean baseline and a plain ridge regression?
  2. Are the 90% conformal intervals calibrated on recordings the models never saw?
  3. Does reconstructing a missing sensor help a healthy-vs-faulty decision,
     compared with mean imputation and with using the remaining sensor alone?

Two protocols:
  unseen recordings : whole recordings held out (random 60/20/20 by recording)
  unseen phone      : every Galaxy A50 recording held out (harder, cross-device)

Honest limits: only 256 recordings (about 2,560 one-second windows), windows from one
recording are correlated, the accelerometer is only ~99 Hz, hand-held mounting is noisy.
Results are reported exactly as measured, including weak ones.

Run from the project root:  python -m ml.real_data   (add --rebuild to recompute features)
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import signal as sps
from scipy import stats
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ml.config import DATA_DIR, RESULTS_DIR, SEED, ensure_directories
from ml.features import FEATURE_NAMES, extract_features

logger = logging.getLogger(__name__)

REAL_DIR = DATA_DIR / "real"
CACHE_PATH = DATA_DIR / "real_features.npz"
METRICS_PATH = RESULTS_DIR / "real_data_metrics.json"
ACOUSTIC_FS = 8000          # Hz; the acoustic feature extractor is built for 8 kHz, 1 s windows
HELD_OUT_PHONE = "samsung_galaxy_a50"
LEVEL = 0.90

ACCEL_NAMES = ["rms_x", "rms_y", "rms_z", "rms_mag", "peak", "crest_factor", "kurtosis",
               "band_1_10", "band_10_20", "band_20_30", "band_30_40", "band_40_50",
               "dominant_freq", "spectral_centroid"]
ACOUSTIC_NAMES = FEATURE_NAMES["acoustic"]
ACCEL_BANDS = [(1, 10), (10, 20), (20, 30), (30, 40), (40, 50)]


# ---------------------------------------------------------------------------
# Feature extraction for the real recordings
# ---------------------------------------------------------------------------
def accel_features(w: np.ndarray, fs: float) -> np.ndarray:
    """Features of one 1-second tri-axial accelerometer window w of shape (n, 3)."""
    w = w - w.mean(axis=0)                       # remove gravity / DC
    mag = np.sqrt((w ** 2).sum(axis=1))
    rms_axes = np.sqrt((w ** 2).mean(axis=0))
    rms_mag = float(np.sqrt((mag ** 2).mean()))
    peak = float(np.abs(w).max())
    crest = peak / (rms_mag + 1e-12)
    kurt = float(stats.kurtosis(mag)) if mag.std() > 0 else 0.0
    spec = (np.abs(np.fft.rfft(w * np.hanning(len(w))[:, None], axis=0)) ** 2).sum(axis=1) / len(w)
    freqs = np.fft.rfftfreq(len(w), d=1.0 / fs)
    band_power = [math.log10(float(spec[(freqs >= lo) & (freqs < hi)].sum()) + 1e-9) for lo, hi in ACCEL_BANDS]
    valid = freqs >= 1.0
    dominant = float(freqs[valid][np.argmax(spec[valid])])
    centroid = float((freqs[valid] * spec[valid]).sum() / (spec[valid].sum() + 1e-12))
    return np.array([*rms_axes, rms_mag, peak, crest, kurt, *band_power, dominant, centroid], dtype=np.float64)


def parse_meta(path: Path) -> dict:
    parts = path.parts
    tokens = path.stem.split("-")
    fault = (tokens[1] + tokens[2]) if len(tokens) >= 3 else path.stem
    phone = re.sub(r"^\d+_", "", parts[-2]).lower()
    return {"fault": fault, "phone": phone, "mounting": re.sub(r"^\d+_", "", parts[-4]).lower(),
            "load": re.sub(r"^\d+_", "", parts[-3]).lower(), "speed": tokens[3] if len(tokens) >= 4 else "?"}


def process_file(path_str: str, run_id: int) -> dict | None:
    """All 1-second windows of one recording -> feature rows (or None if unusable)."""
    path = Path(path_str)
    try:
        cols = ["x", "y", "z", "acoustic", "accelerometer_sampling_frequency_real",
                "acoustic_sampling_frequency_real"]
        df = pd.read_csv(path, usecols=cols, low_memory=False)
        accel = df[["x", "y", "z"]].dropna().to_numpy(dtype=np.float64)
        acc_fs = float(df["accelerometer_sampling_frequency_real"].dropna().iloc[0])
        ac_fs = float(df["acoustic_sampling_frequency_real"].dropna().iloc[0])
        audio = df["acoustic"].dropna().to_numpy(dtype=np.float64)
        per_acc = int(round(acc_fs))
        n_out = int(round(len(audio) / ac_fs * ACOUSTIC_FS))
        audio8k = sps.resample(audio, n_out)
        n_win = min(len(accel) // per_acc, n_out // ACOUSTIC_FS)
        if n_win < 1:
            return None
        acc_rows, ac_rows = [], []
        for i in range(n_win):
            acc_rows.append(accel_features(accel[i * per_acc:(i + 1) * per_acc], acc_fs))
            ac_rows.append(extract_features("acoustic", audio8k[i * ACOUSTIC_FS:(i + 1) * ACOUSTIC_FS]))
        return {"run": run_id, "meta": parse_meta(path), "accel": np.array(acc_rows), "acoustic": np.array(ac_rows)}
    except Exception as exc:  # keep going; report which files failed
        logger.warning("skipped %s: %s", path.name, exc)
        return None


def build_dataset() -> dict:
    files = sorted(REAL_DIR.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files under {REAL_DIR}")
    print(f"Extracting features from {len(files)} real recordings (a few minutes)...")
    t0 = time.time()
    results = Parallel(n_jobs=6, verbose=5)(delayed(process_file)(str(f), i) for i, f in enumerate(files))
    results = [r for r in results if r is not None]
    print(f"  done in {time.time() - t0:.0f}s, {len(results)}/{len(files)} recordings usable")
    data = {"accel": [], "acoustic": [], "run": [], "fault": [], "phone": [], "mounting": [], "load": [], "speed": []}
    for r in results:
        n = len(r["accel"])
        data["accel"].append(r["accel"]); data["acoustic"].append(r["acoustic"])
        data["run"] += [r["run"]] * n
        for key in ("fault", "phone", "mounting", "load", "speed"):
            data[key] += [r["meta"][key]] * n
    out = {"accel": np.nan_to_num(np.vstack(data["accel"])), "acoustic": np.nan_to_num(np.vstack(data["acoustic"])),
           "run": np.array(data["run"])}
    for key in ("fault", "phone", "mounting", "load", "speed"):
        out[key] = np.array(data[key], dtype=str)
    ensure_directories()
    np.savez_compressed(CACHE_PATH, **out)
    return out


def load_dataset(rebuild: bool) -> dict:
    if CACHE_PATH.exists() and not rebuild:
        raw = np.load(CACHE_PATH, allow_pickle=False)
        return {k: raw[k] for k in raw.files}
    return build_dataset()


# ---------------------------------------------------------------------------
# Protocols (always split by RECORDING, never by window)
# ---------------------------------------------------------------------------
def make_protocols(d: dict) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(SEED)
    runs = np.unique(d["run"])
    shuffled = rng.permutation(runs)
    n = len(shuffled)
    a, b = int(0.6 * n), int(0.8 * n)
    p1 = tuple(np.isin(d["run"], part) for part in (shuffled[:a], shuffled[a:b], shuffled[b:]))

    test_runs = np.unique(d["run"][d["phone"] == HELD_OUT_PHONE])
    rest = rng.permutation(np.setdiff1d(runs, test_runs))
    cut = int(0.75 * len(rest))
    p2 = tuple(np.isin(d["run"], part) for part in (rest[:cut], rest[cut:], test_runs))
    return {"unseen recordings": p1, f"unseen phone ({HELD_OUT_PHONE})": p2}


# ---------------------------------------------------------------------------
# Reconstruction + uncertainty
# ---------------------------------------------------------------------------
def conformal_quantile(scores: np.ndarray, level: float) -> np.ndarray:
    n = scores.shape[0]
    rank = min(math.ceil((n + 1) * level), n)
    return np.sort(scores, axis=0)[rank - 1]


def new_forest() -> ExtraTreesRegressor:
    return ExtraTreesRegressor(n_estimators=150, min_samples_leaf=3, n_jobs=-1, random_state=SEED)


def eval_reconstruction(X: np.ndarray, Y: np.ndarray, runs: np.ndarray, split) -> dict:
    tr, ca, te = split
    sx, sy = StandardScaler().fit(X[tr]), StandardScaler().fit(Y[tr])
    Xs, Ys = sx.transform(X), sy.transform(Y)
    forest = new_forest().fit(Xs[tr], Ys[tr])
    ridge = Ridge(alpha=1.0).fit(Xs[tr], Ys[tr])
    preds = {"SENTINEL (ExtraTrees)": forest.predict(Xs[te]), "Ridge": ridge.predict(Xs[te]),
             "Mean baseline": np.zeros_like(Ys[te])}
    out = {}
    for name, p in preds.items():
        out[name] = {"r2": float(r2_score(Ys[te], p)), "nmae": float(np.mean(np.abs(Ys[te] - p)))}
    q = conformal_quantile(np.abs(Ys[ca] - forest.predict(Xs[ca])), LEVEL)
    inside = np.abs(Ys[te] - preds["SENTINEL (ExtraTrees)"]) <= q
    per_run = [float(inside[runs[te] == r].mean()) for r in np.unique(runs[te])]
    out["interval_coverage"] = float(inside.mean())
    out["interval_coverage_worst_recording"] = float(min(per_run))
    out["interval_coverage_best_recording"] = float(max(per_run))
    out["n_train_windows"], out["n_test_windows"] = int(tr.sum()), int(te.sum())
    out["n_test_recordings"] = int(len(np.unique(runs[te])))
    return out


# ---------------------------------------------------------------------------
# Healthy-vs-faulty decision with a missing sensor
# ---------------------------------------------------------------------------
def make_classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))


def score(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {"balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro"))}


def eval_decision(A: np.ndarray, S: np.ndarray, faulty: np.ndarray, split) -> dict:
    tr, _, te = split
    y_tr, y_te = faulty[tr], faulty[te]
    out = {"majority (always faulty)": score(y_te, np.ones_like(y_te)),
           "both sensors": score(y_te, make_classifier().fit(np.hstack([A[tr], S[tr]]), y_tr).predict(np.hstack([A[te], S[te]])))}
    both = make_classifier().fit(np.hstack([A[tr], S[tr]]), y_tr)

    # Accelerometer (vibration) missing
    out["vibration missing: sound only"] = score(y_te, make_classifier().fit(S[tr], y_tr).predict(S[te]))
    A_mean = np.tile(A[tr].mean(axis=0), (te.sum(), 1))
    out["vibration missing: mean imputation"] = score(y_te, both.predict(np.hstack([A_mean, S[te]])))
    sx, sy = StandardScaler().fit(S[tr]), StandardScaler().fit(A[tr])
    forest = new_forest().fit(sx.transform(S[tr]), sy.transform(A[tr]))
    A_hat = sy.inverse_transform(forest.predict(sx.transform(S[te])))
    out["vibration missing: reconstruct then classify"] = score(y_te, both.predict(np.hstack([A_hat, S[te]])))

    # Microphone (acoustic) missing
    out["sound missing: vibration only"] = score(y_te, make_classifier().fit(A[tr], y_tr).predict(A[te]))
    S_mean = np.tile(S[tr].mean(axis=0), (te.sum(), 1))
    out["sound missing: mean imputation"] = score(y_te, both.predict(np.hstack([A[te], S_mean])))
    sx2, sy2 = StandardScaler().fit(A[tr]), StandardScaler().fit(S[tr])
    forest2 = new_forest().fit(sx2.transform(A[tr]), sy2.transform(S[tr]))
    S_hat = sy2.inverse_transform(forest2.predict(sx2.transform(A[te])))
    out["sound missing: reconstruct then classify"] = score(y_te, both.predict(np.hstack([A[te], S_hat])))
    return out


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def main() -> None:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="recompute features from the raw CSV files")
    args = parser.parse_args()

    print("SENTINEL AI on REAL recordings (IM-VACD phone dataset). Temperature is NOT in this dataset.\n")
    d = load_dataset(args.rebuild)
    A, S, runs = d["accel"], d["acoustic"], d["run"]
    faulty = (d["fault"] != "HH").astype(int)
    n_rec = len(np.unique(runs))
    print(f"{len(runs)} one-second windows from {n_rec} recordings | "
          f"faulty windows {faulty.mean():.0%}, healthy {1 - faulty.mean():.0%} | "
          f"phones: {sorted(set(d['phone']))}\n")

    results: dict = {"data": "REAL (IM-VACD phone recordings, no temperature)", "windows": int(len(runs)),
                     "recordings": int(n_rec), "protocols": {}}
    for pname, split in make_protocols(d).items():
        print("=" * 100)
        print(f"PROTOCOL: {pname}   (train/cal/test windows {split[0].sum()}/{split[1].sum()}/{split[2].sum()})")
        if split[2].sum() == 0:
            print("  no test windows for this protocol, skipped")
            continue
        entry = {"reconstruction": {}, "decision": {}}
        for title, X, Y in (("sound -> vibration features", S, A), ("vibration -> sound features", A, S)):
            res = eval_reconstruction(X, Y, runs, split)
            entry["reconstruction"][title] = res
            print(f"\n  RECONSTRUCTION {title}   ({res['n_test_recordings']} test recordings, {res['n_test_windows']} windows)")
            print(f"    {'model':<24}{'R2':>9}{'NMAE':>9}   (NMAE: mean error in units of natural spread; lower is better)")
            for name in ("SENTINEL (ExtraTrees)", "Ridge", "Mean baseline"):
                print(f"    {name:<24}{res[name]['r2']:>9.3f}{res[name]['nmae']:>9.3f}")
            print(f"    90% interval coverage {res['interval_coverage']:.1%}  "
                  f"(worst recording {res['interval_coverage_worst_recording']:.0%}, "
                  f"best {res['interval_coverage_best_recording']:.0%})")
        dec = eval_decision(A, S, faulty, split)
        entry["decision"] = dec
        print("\n  HEALTHY vs FAULTY decision (balanced accuracy: 0.50 = chance)")
        print(f"    {'setting':<46}{'bal. acc.':>10}{'macro F1':>10}")
        for name, sc in dec.items():
            print(f"    {name:<46}{sc['balanced_accuracy']:>10.3f}{sc['macro_f1']:>10.3f}")
        results["protocols"][pname] = entry

    results["notes"] = [
        "Real data, but only 256 recordings; windows from one recording are correlated.",
        "Accelerometer is about 99 Hz, so it sees shaft-rate motion only, not bearing or gear frequencies.",
        "Temperature is not in this dataset and was not tested.",
        "Reconstruction models are retrained on this data; the simulated-data models are not reused.",
    ]
    ensure_directories()
    METRICS_PATH.write_text(json.dumps(results, indent=2))
    print(f"\nSaved metrics to: {METRICS_PATH}")


if __name__ == "__main__":
    main()