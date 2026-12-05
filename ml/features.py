"""Feature extraction for SENTINEL AI.

Turns each raw sensor window into a short vector of physically meaningful
features. All models downstream (health detection, reconstruction, fusion)
work on these features, not on raw waveforms.

Why features and not waveforms?
    A temperature reading cannot tell us the exact vibration waveform, but it
    can tell us something about vibration LEVEL and spectral SHAPE. So we
    reconstruct features and say so honestly.

Missing data rules
    * A window with up to 50% missing (NaN) samples is repaired by linear
      interpolation and then processed normally.
    * A window that is mostly NaN, or has no signal content at all
      (disconnected or flat-lined vibration/acoustic sensor), returns an
      all-NaN feature vector. NaN means "this modality is unavailable".

All data is SIMULATED.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass

import librosa
import numpy as np
from scipy import signal as sp_signal
from scipy import stats as sp_stats

from ml.config import DATA_DIR, DATASET, MODALITIES, SIGNALS, DatasetConfig, SignalConfig, ensure_directories
from ml.data_generator import iter_split_runs

logger = logging.getLogger(__name__)

# Frequency bands (Hz) used for band-limited RMS features.
VIBRATION_BANDS = ((5, 60), (60, 150), (150, 350), (350, 600), (600, 1000))
ACOUSTIC_BANDS = ((0, 500), (500, 1500), (1500, 3500))
SHAFT_SEARCH_HZ = (15.0, 60.0)  # where the shaft rotation frequency can appear

# Short-time analysis settings for librosa.
N_FFT = 512
HOP = 256

VIBRATION_FEATURES = (
    ("rms", "peak", "crest_factor", "kurtosis")
    + tuple(f"band_{lo}_{hi}" for lo, hi in VIBRATION_BANDS)
    + ("spectral_centroid", "shaft_freq")
)
ACOUSTIC_FEATURES = (
    ("rms", "spectral_centroid", "spectral_bandwidth", "spectral_rolloff",
     "spectral_flatness", "zero_crossing_rate")
    + tuple(f"band_{lo}_{hi}" for lo, hi in ACOUSTIC_BANDS)
    + ("shaft_freq", "mfcc_1", "mfcc_2", "mfcc_3")
)
TEMPERATURE_FEATURES = ("mean", "slope_per_s", "residual_std", "range")

FEATURE_NAMES = {
    "vibration": VIBRATION_FEATURES,
    "acoustic": ACOUSTIC_FEATURES,
    "temperature": TEMPERATURE_FEATURES,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _nan_vector(modality: str) -> np.ndarray:
    return np.full(len(FEATURE_NAMES[modality]), np.nan)


def _repair(x: np.ndarray, max_missing: float = 0.5) -> np.ndarray | None:
    """Interpolate scattered NaNs. Return None if too much data is missing."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or x.size < 2:
        raise ValueError("A sensor window must be a 1-D array with at least 2 samples")
    bad = ~np.isfinite(x)
    if bad.all() or bad.mean() > max_missing:
        return None
    if bad.any():
        idx = np.arange(x.size)
        x = x.copy()
        x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    return x


def _band_rms(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> float:
    """RMS amplitude contained in the band [lo, hi) Hz."""
    mask = (freqs >= lo) & (freqs < hi)
    if mask.sum() < 2:
        return 0.0
    return float(np.sqrt(max(np.trapezoid(psd[mask], freqs[mask]), 0.0)))


def _peak_freq(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> float:
    mask = (freqs >= lo) & (freqs <= hi)
    if not mask.any():
        return float("nan")
    return float(freqs[mask][np.argmax(psd[mask])])


def _spectrum(y: np.ndarray, fs: int, nperseg: int) -> tuple[np.ndarray, np.ndarray]:
    return sp_signal.welch(y, fs=fs, nperseg=min(nperseg, y.size), detrend="constant")


# ---------------------------------------------------------------------------
# Per-modality extractors
# ---------------------------------------------------------------------------
def extract_vibration_features(x: np.ndarray, cfg: SignalConfig = SIGNALS) -> np.ndarray:
    y = _repair(x)
    if y is None or y.std() < 1e-9:
        return _nan_vector("vibration")
    y = y - y.mean()  # accelerometers are AC-coupled: ignore DC offset

    rms = float(np.sqrt(np.mean(y ** 2)))
    peak = float(np.max(np.abs(y)))
    freqs, psd = _spectrum(y, cfg.vibration_fs, 512)
    total = psd.sum()
    centroid = float((freqs * psd).sum() / total) if total > 0 else 0.0

    values = [rms, peak, peak / rms, float(sp_stats.kurtosis(y))]
    values += [_band_rms(freqs, psd, lo, hi) for lo, hi in VIBRATION_BANDS]
    values += [centroid, _peak_freq(freqs, psd, *SHAFT_SEARCH_HZ)]
    return np.array(values, dtype=np.float64)


def extract_acoustic_features(x: np.ndarray, cfg: SignalConfig = SIGNALS) -> np.ndarray:
    y = _repair(x)
    if y is None or y.std() < 1e-9:
        return _nan_vector("acoustic")
    y = (y - y.mean()).astype(np.float32)
    fs = cfg.acoustic_fs
    kw = {"n_fft": N_FFT, "hop_length": HOP}

    rms = librosa.feature.rms(y=y, frame_length=N_FFT, hop_length=HOP).mean()
    centroid = librosa.feature.spectral_centroid(y=y, sr=fs, **kw).mean()
    bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=fs, **kw).mean()
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=fs, roll_percent=0.85, **kw).mean()
    flatness = librosa.feature.spectral_flatness(y=y, **kw).mean()
    zcr = librosa.feature.zero_crossing_rate(y, frame_length=N_FFT, hop_length=HOP).mean()
    mfcc = librosa.feature.mfcc(y=y, sr=fs, n_mfcc=4, n_mels=32, **kw).mean(axis=1)

    freqs, psd = _spectrum(y.astype(np.float64), fs, 2048)
    values = [rms, centroid, bandwidth, rolloff, flatness, zcr]
    values += [_band_rms(freqs, psd, lo, hi) for lo, hi in ACOUSTIC_BANDS]
    values += [_peak_freq(freqs, psd, *SHAFT_SEARCH_HZ), mfcc[1], mfcc[2], mfcc[3]]
    return np.array(values, dtype=np.float64)


def extract_temperature_features(x: np.ndarray, cfg: SignalConfig = SIGNALS) -> np.ndarray:
    y = _repair(x)
    if y is None:
        return _nan_vector("temperature")
    t = np.arange(y.size) / cfg.temperature_fs
    slope, intercept = np.polyfit(t, y, 1)
    residual = y - (slope * t + intercept)
    return np.array([y.mean(), slope, residual.std(), np.ptp(y)], dtype=np.float64)


_EXTRACTORS = {
    "vibration": extract_vibration_features,
    "acoustic": extract_acoustic_features,
    "temperature": extract_temperature_features,
}


def extract_features(modality: str, window: np.ndarray, cfg: SignalConfig = SIGNALS) -> np.ndarray:
    """Feature vector for one modality (ordered as FEATURE_NAMES[modality])."""
    if modality not in _EXTRACTORS:
        raise ValueError(f"Unknown modality '{modality}'. Choose from {MODALITIES}")
    return _EXTRACTORS[modality](window, cfg)


def extract_window_features(window: dict[str, np.ndarray],
                            cfg: SignalConfig = SIGNALS) -> dict[str, np.ndarray]:
    """Features for all three modalities of one synchronized window."""
    return {m: extract_features(m, window[m], cfg) for m in MODALITIES}


# ---------------------------------------------------------------------------
# Feature datasets (one row per window)
# ---------------------------------------------------------------------------
@dataclass
class FeatureSet:
    split: str
    run_ids: np.ndarray
    window_ids: np.ndarray
    severity: np.ndarray
    rpm: np.ndarray
    load: np.ndarray
    condition: np.ndarray            # 0 normal, 1 warning, 2 critical
    features: dict[str, np.ndarray]  # modality -> (n_windows, n_features)

    @property
    def n_windows(self) -> int:
        return len(self.run_ids)


def feature_path(split: str):
    return DATA_DIR / f"features_{split}.npz"


def build_feature_set(split: str, dataset: DatasetConfig = DATASET,
                      signals: SignalConfig = SIGNALS) -> FeatureSet:
    """Generate every run of a split and extract features window by window."""
    cols: dict[str, list] = {k: [] for k in ("run", "win", "sev", "rpm", "load", "cond")}
    feats: dict[str, list] = {m: [] for m in MODALITIES}

    for run in iter_split_runs(split, dataset, signals):
        for i in range(run.n_windows):
            for modality, vector in extract_window_features(run.window(i), signals).items():
                feats[modality].append(vector)
        n = run.n_windows
        cols["run"].append(np.full(n, run.run_id))
        cols["win"].append(np.arange(n))
        cols["sev"].append(run.severity)
        cols["rpm"].append(run.rpm)
        cols["load"].append(run.load)
        cols["cond"].append(run.condition_index)
        if (run.run_id + 1) % 10 == 0:
            logger.info("  %s: %d runs done", split, run.run_id + 1)

    return FeatureSet(
        split=split,
        run_ids=np.concatenate(cols["run"]),
        window_ids=np.concatenate(cols["win"]),
        severity=np.concatenate(cols["sev"]),
        rpm=np.concatenate(cols["rpm"]),
        load=np.concatenate(cols["load"]),
        condition=np.concatenate(cols["cond"]),
        features={m: np.vstack(v) for m, v in feats.items()},
    )


def save_feature_set(fs: FeatureSet) -> None:
    ensure_directories()
    np.savez_compressed(
        feature_path(fs.split), run_ids=fs.run_ids, window_ids=fs.window_ids,
        severity=fs.severity, rpm=fs.rpm, load=fs.load, condition=fs.condition,
        **{f"feat_{m}": v for m, v in fs.features.items()},
    )


def load_feature_set(split: str) -> FeatureSet:
    path = feature_path(split)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run 'python -m ml.features' first.")
    with np.load(path) as z:
        return FeatureSet(
            split=split, run_ids=z["run_ids"], window_ids=z["window_ids"],
            severity=z["severity"], rpm=z["rpm"], load=z["load"], condition=z["condition"],
            features={m: z[f"feat_{m}"] for m in MODALITIES},
        )


# ---------------------------------------------------------------------------
# Build all splits: python -m ml.features
# ---------------------------------------------------------------------------
def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print("SENTINEL AI feature extraction (all data is SIMULATED)")
    print("The first run can take a minute while librosa compiles its code. Later runs are faster.\n")

    sets = {}
    for split in ("train", "calibration", "test"):
        start = time.time()
        sets[split] = build_feature_set(split)
        save_feature_set(sets[split])
        fs = sets[split]
        shapes = ", ".join(f"{m}={fs.features[m].shape[1]}" for m in MODALITIES)
        print(f"{split:<12}{fs.n_windows:>5} windows | features per modality: {shapes} "
              f"| {time.time() - start:.0f}s")
        for m in MODALITIES:
            if not np.isfinite(fs.features[m]).all():
                raise RuntimeError(f"Non-finite features found in {split}/{m}")

    train = sets["train"]
    print(f"\nWindows per class in train (normal/warning/critical): "
          f"{np.bincount(train.condition, minlength=3).tolist()}")
    print("\nCorrelation of each feature with the hidden state (train split):")
    print(f"{'modality':<13}{'feature':<22}{'vs severity':>12}{'vs load':>10}")
    for m in MODALITIES:
        for j, name in enumerate(FEATURE_NAMES[m]):
            col = train.features[m][:, j]
            print(f"{m:<13}{name:<22}{_corr(col, train.severity):>+12.2f}{_corr(col, train.load):>+10.2f}")

    gone = extract_features("vibration", np.full(SIGNALS.vibration_samples, np.nan))
    print(f"\nDisconnected vibration sensor gives all-NaN features: {bool(np.isnan(gone).all())}")
    print(f"Saved feature files to: {DATA_DIR}")


if __name__ == "__main__":
    main()