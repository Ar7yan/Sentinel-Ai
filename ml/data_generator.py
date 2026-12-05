"""Synthetic (SIMULATED) industrial motor data generator for SENTINEL AI.

Every signal produced here is SIMULATED. No real machine data is used.

Design idea
-----------
Three hidden quantities drive all three sensors at the same time:

    rpm, load, fault severity (0 = healthy, 1 = failing)

Vibration, acoustic and temperature each respond to these hidden quantities
in a physically motivated way and each has its own independent noise and
sensor gain. Because the sensors share the same hidden causes, one sensor
carries partial information about the others. That shared information is
what later makes missing-sensor reconstruction possible, and the independent
noise is what keeps it imperfect (and therefore honest).

The module also provides sensor-fault injection (disconnect, flatline,
noise, drift, dropout) that is applied AFTER signals are generated, so the
fault-free ground truth is always available for evaluation.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Iterator

import numpy as np
from scipy import signal as sp_signal

from ml.config import (
    CONDITIONS,
    CRITICAL_SEVERITY,
    DATASET,
    MODALITIES,
    SEED,
    SIGNALS,
    WARNING_SEVERITY,
    DatasetConfig,
    SignalConfig,
)

logger = logging.getLogger(__name__)

# Run profiles. Runs are assigned round-robin so every split contains
# healthy, degrading, faulty and intermittent machines.
PROFILES = ("healthy", "degrading", "faulty", "intermittent")
SPLIT_IDS = {"train": 0, "calibration": 1, "test": 2}

# Fraction of the gap to the target temperature closed per window.
THERMAL_ALPHA = 0.08

# Typical size of each modality's signal (used to scale injected faults).
REFERENCE_SCALE = {"vibration": 0.30, "acoustic": 0.07, "temperature": 3.0}


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------
@dataclass
class RunData:
    """One simulated machine session of consecutive 1-second windows."""

    run_id: int
    profile: str
    vibration: np.ndarray      # (n_windows, vibration_samples)
    acoustic: np.ndarray       # (n_windows, acoustic_samples)
    temperature: np.ndarray    # (n_windows, temperature_samples)
    severity: np.ndarray       # hidden fault severity per window
    rpm: np.ndarray            # hidden shaft speed per window
    load: np.ndarray           # hidden load fraction per window
    ambient: float             # ambient temperature for the run (deg C)

    @property
    def n_windows(self) -> int:
        return self.vibration.shape[0]

    @property
    def condition_index(self) -> np.ndarray:
        """Ground-truth class per window: 0 normal, 1 warning, 2 critical."""
        return (self.severity >= WARNING_SEVERITY).astype(int) + (
            self.severity >= CRITICAL_SEVERITY
        ).astype(int)

    def condition_name(self, window_index: int) -> str:
        return CONDITIONS[int(self.condition_index[window_index])]

    def window(self, window_index: int) -> dict[str, np.ndarray]:
        """Return the three raw signals of one synchronized window."""
        return {
            "vibration": self.vibration[window_index],
            "acoustic": self.acoustic[window_index],
            "temperature": self.temperature[window_index],
        }


# ---------------------------------------------------------------------------
# Hidden-state simulation
# ---------------------------------------------------------------------------
def _severity_profile(profile: str, n: int, rng: np.random.Generator) -> np.ndarray:
    """Fault severity over time for one run, clipped to [0, 1]."""
    t = np.linspace(0.0, 1.0, n)
    if profile == "healthy":
        base = np.full(n, rng.uniform(0.02, 0.20))
    elif profile == "degrading":
        start, end = rng.uniform(0.0, 0.2), rng.uniform(0.7, 1.0)
        base = start + (end - start) * t ** rng.uniform(0.8, 1.6)
    elif profile == "faulty":
        base = np.full(n, rng.uniform(0.60, 0.95))
    elif profile == "intermittent":
        phase = rng.uniform(0.0, 2.0 * np.pi)
        base = rng.uniform(0.20, 0.45) + rng.uniform(0.20, 0.40) * np.sin(
            2.0 * np.pi * rng.uniform(1.0, 3.0) * t + phase
        )
    else:
        raise ValueError(f"Unknown profile '{profile}'. Choose from {PROFILES}")
    return np.clip(base + rng.normal(0.0, 0.015, n), 0.0, 1.0)


def _slow_walk(start: float, low: float, high: float, n: int, step: float,
               rng: np.random.Generator) -> np.ndarray:
    """A bounded random walk used for slowly varying rpm and load."""
    return np.clip(start + np.cumsum(rng.normal(0.0, step, n)), low, high)


def _thermal_state(ambient: float, load: np.ndarray, severity: np.ndarray) -> np.ndarray:
    """Motor temperature with thermal inertia (first-order lag)."""
    target = ambient + 15.0 * load ** 1.5 + 22.0 * severity * (0.5 + 0.5 * load)
    state = np.empty_like(target)
    state[0] = target[0]
    for i in range(1, len(target)):
        state[i] = state[i - 1] + THERMAL_ALPHA * (target[i] - state[i - 1])
    return state


# ---------------------------------------------------------------------------
# Per-window signal synthesis
# ---------------------------------------------------------------------------
def _impulse_times(shaft_hz: float, window_seconds: float,
                   rng: np.random.Generator) -> np.ndarray:
    """Bearing-defect impact times inside one window (with small slip jitter)."""
    defect_hz = 3.6 * shaft_hz
    count = int(defect_hz * window_seconds) + 1
    times = rng.uniform(0.0, 1.0 / defect_hz) + np.arange(count) / defect_hz
    times = times + rng.normal(0.0, 0.03 / defect_hz, count)
    return times[(times >= 0.0) & (times < window_seconds)]


def _ringing_impulses(times: np.ndarray, amplitude: float, resonance_hz: float,
                      decay_s: float, fs: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Decaying resonance burst at every impact time."""
    train = np.zeros(n)
    idx = (times * fs).astype(int)
    idx = idx[(idx >= 0) & (idx < n)]
    if idx.size == 0 or amplitude <= 0.0:
        return train
    train[idx] = amplitude * (1.0 + 0.3 * rng.normal(size=idx.size))
    k = np.arange(int(fs * 5.0 * decay_s))
    kernel = np.exp(-k / (fs * decay_s)) * np.sin(2.0 * np.pi * resonance_hz * k / fs)
    return np.convolve(train, kernel)[:n]


def _vibration_window(rpm: float, load: float, severity: float, impact_times: np.ndarray,
                      gain: float, cfg: SignalConfig, rng: np.random.Generator) -> np.ndarray:
    n, fs = cfg.vibration_samples, cfg.vibration_fs
    t = np.arange(n) / fs
    f = rpm / 60.0
    ph = rng.uniform(0.0, 2.0 * np.pi)

    a1 = (0.15 + 0.35 * load) * (1.0 + 0.8 * severity)   # 1x: unbalance, load
    a2 = 0.05 * (1.0 + 6.0 * severity)                   # 2x: misalignment
    a3 = 0.02 * (1.0 + 3.0 * severity)                   # 3x: looseness
    x = (a1 * np.sin(2 * np.pi * f * t + ph)
         + a2 * np.sin(2 * np.pi * 2 * f * t + 2 * ph + 0.6)
         + a3 * np.sin(2 * np.pi * 3 * f * t + 3 * ph + 1.1))
    x += _ringing_impulses(impact_times, 0.9 * severity ** 1.5, 450.0, 0.004, fs, n, rng)
    x += rng.normal(0.0, 0.05 * (1.0 + 0.5 * severity), n)
    return gain * x


def _acoustic_window(rpm: float, load: float, severity: float, impact_times: np.ndarray,
                     gain: float, hf_sos: np.ndarray, cfg: SignalConfig,
                     rng: np.random.Generator) -> np.ndarray:
    n, fs = cfg.acoustic_samples, cfg.acoustic_fs
    t = np.arange(n) / fs
    f = rpm / 60.0
    ph = rng.uniform(0.0, 2.0 * np.pi)

    tones = np.zeros(n)
    for h, amp in enumerate((0.05, 0.03, 0.02, 0.01), start=1):
        tones += amp * (0.8 + 0.6 * load) * np.sin(2 * np.pi * h * f * t + h * ph)
    tones += 0.03 * np.sin(2 * np.pi * 100.0 * t + rng.uniform(0.0, 2.0 * np.pi))  # mains hum

    warmup = 256
    hf_noise = sp_signal.sosfilt(hf_sos, rng.normal(size=n + warmup))[warmup:]
    x = (tones
         + rng.normal(0.0, 0.03 * (1.0 + 0.8 * load) * (1.0 + 0.4 * severity), n)
         + 0.12 * severity ** 1.2 * hf_noise)
    x += _ringing_impulses(impact_times, 0.5 * severity ** 1.5, 2500.0, 0.002, fs, n, rng)
    return gain * x


def _temperature_window(previous: float, current: float, cfg: SignalConfig,
                        rng: np.random.Generator) -> np.ndarray:
    base = np.linspace(previous, current, cfg.temperature_samples)
    return base + rng.normal(0.0, 0.05, cfg.temperature_samples)


# ---------------------------------------------------------------------------
# Public generation API
# ---------------------------------------------------------------------------
def generate_run(run_id: int, profile: str, rng: np.random.Generator,
                 signals: SignalConfig = SIGNALS,
                 dataset: DatasetConfig = DATASET) -> RunData:
    """Simulate one machine session of synchronized sensor windows."""
    n = dataset.windows_per_run
    severity = _severity_profile(profile, n, rng)

    rpm_lo, rpm_hi = dataset.rpm_range
    load_lo, load_hi = dataset.load_range
    rpm = _slow_walk(rng.uniform(rpm_lo, rpm_hi), rpm_lo, rpm_hi, n, 8.0, rng)
    load = _slow_walk(rng.uniform(load_lo, load_hi), load_lo, load_hi, n, 0.01, rng)
    ambient = float(rng.uniform(*dataset.ambient_temp_range))

    temp_state = _thermal_state(ambient, load, severity)

    # Per-run sensor gain: a nuisance factor so the sensors are never perfectly calibrated.
    vib_gain, ac_gain = rng.lognormal(0.0, 0.05, 2)

    nyquist_band = [0.375, 0.875]  # fractions of Nyquist (1.5-3.5 kHz at 8 kHz sampling)
    hf_sos = sp_signal.butter(4, nyquist_band, btype="band", output="sos")

    vibration = np.empty((n, signals.vibration_samples), dtype=np.float32)
    acoustic = np.empty((n, signals.acoustic_samples), dtype=np.float32)
    temperature = np.empty((n, signals.temperature_samples), dtype=np.float32)

    for i in range(n):
        impacts = _impulse_times(rpm[i] / 60.0, signals.window_seconds, rng)
        vibration[i] = _vibration_window(rpm[i], load[i], severity[i], impacts,
                                         vib_gain, signals, rng)
        acoustic[i] = _acoustic_window(rpm[i], load[i], severity[i], impacts,
                                       ac_gain, hf_sos, signals, rng)
        previous = temp_state[i - 1] if i > 0 else temp_state[i]
        temperature[i] = _temperature_window(previous, temp_state[i], signals, rng)

    logger.debug("Generated run %d (%s): %d windows", run_id, profile, n)
    return RunData(run_id, profile, vibration, acoustic, temperature,
                   severity.astype(np.float32), rpm.astype(np.float32),
                   load.astype(np.float32), ambient)


def iter_split_runs(split: str, dataset: DatasetConfig = DATASET,
                    signals: SignalConfig = SIGNALS) -> Iterator[RunData]:
    """Yield the runs of 'train', 'calibration' or 'test'.

    Runs are generated one at a time so memory stays small. Each run has its
    own deterministic random seed, so results are reproducible and the three
    splits never share a run.
    """
    counts = {"train": dataset.train_runs, "calibration": dataset.calibration_runs,
              "test": dataset.test_runs}
    if split not in counts:
        raise ValueError(f"Unknown split '{split}'. Choose from {tuple(counts)}")
    for run_index in range(counts[split]):
        rng = np.random.default_rng([SEED, SPLIT_IDS[split], run_index])
        yield generate_run(run_index, PROFILES[run_index % len(PROFILES)], rng, signals, dataset)


# ---------------------------------------------------------------------------
# Sensor fault injection (applied on top of fault-free signals)
# ---------------------------------------------------------------------------
FAULT_KINDS = ("none", "disconnect", "flatline", "noise", "drift", "dropout")


@dataclass(frozen=True)
class SensorFault:
    """A fault on one sensor.

    kind       magnitude meaning
    ---------  -----------------------------------------------------------
    none       ignored
    disconnect ignored (every sample becomes NaN)
    flatline   ignored (sensor stuck at one value)
    noise      extra noise std, in units of the modality's reference scale
    drift      offset growth PER WINDOW, in units of the reference scale
    dropout    fraction of samples lost (0..1), lost samples become NaN
    """

    kind: str = "none"
    magnitude: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in FAULT_KINDS:
            raise ValueError(f"Unknown fault kind '{self.kind}'. Choose from {FAULT_KINDS}")
        if self.magnitude < 0:
            raise ValueError("Fault magnitude must be non-negative")
        if self.kind == "dropout" and self.magnitude > 1:
            raise ValueError("Dropout magnitude is a fraction and must be <= 1")


def apply_fault(window_signal: np.ndarray, modality: str, fault: SensorFault,
                rng: np.random.Generator, elapsed_windows: int = 0) -> np.ndarray:
    """Return a faulty copy of one window of one sensor. Input is never modified."""
    if modality not in MODALITIES:
        raise ValueError(f"Unknown modality '{modality}'. Choose from {MODALITIES}")
    scale = REFERENCE_SCALE[modality]
    out = np.array(window_signal, dtype=np.float32, copy=True)

    if fault.kind == "none":
        return out
    if fault.kind == "disconnect":
        out[:] = np.nan
    elif fault.kind == "flatline":
        out[:] = out[0]
    elif fault.kind == "noise":
        out += rng.normal(0.0, fault.magnitude * scale, out.shape).astype(np.float32)
    elif fault.kind == "drift":
        out += np.float32(fault.magnitude * scale * elapsed_windows)
    elif fault.kind == "dropout":
        out[rng.random(out.shape) < fault.magnitude] = np.nan
    return out


# ---------------------------------------------------------------------------
# Demo: python -m ml.data_generator
# ---------------------------------------------------------------------------
def _rms(x: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=1))


def _demo() -> None:
    print("SENTINEL AI data generator (all data is SIMULATED)\n")
    print(f"{'profile':<13}{'severity first->last':<22}{'vib RMS first->last':<22}"
          f"{'acoustic RMS':<18}{'temp (C)'}")

    pooled = {"sev": [], "vib": [], "ac": [], "temp": []}
    for i, profile in enumerate(PROFILES):
        run = generate_run(i, profile, np.random.default_rng([SEED, 99, i]))
        vib, ac = _rms(run.vibration), _rms(run.acoustic)
        temp = run.temperature.mean(axis=1)
        print(f"{profile:<13}{run.severity[0]:.2f} -> {run.severity[-1]:.2f}{'':<9}"
              f"{vib[0]:.3f} -> {vib[-1]:.3f}{'':<8}"
              f"{ac[0]:.3f} -> {ac[-1]:.3f}{'':<5}{temp[0]:.1f} -> {temp[-1]:.1f}")
        for key, val in (("sev", run.severity), ("vib", vib), ("ac", ac), ("temp", temp)):
            pooled[key].append(val)

    sev, vib, ac, temp = (np.concatenate(pooled[k]) for k in ("sev", "vib", "ac", "temp"))
    print("\nCorrelations over all demo windows (shows the sensors share hidden causes):")
    print(f"  severity vs vibration RMS : {np.corrcoef(sev, vib)[0, 1]:+.2f}")
    print(f"  severity vs acoustic RMS  : {np.corrcoef(sev, ac)[0, 1]:+.2f}")
    print(f"  severity vs temperature   : {np.corrcoef(sev, temp)[0, 1]:+.2f}")
    print(f"  vibration vs acoustic RMS : {np.corrcoef(vib, ac)[0, 1]:+.2f}")
    print(f"  vibration RMS typical size: {vib.mean():.3f}   acoustic: {ac.mean():.3f}   "
          f"temperature spread (std): {temp.std():.2f}")

    print("\nFault injection on one vibration window:")
    rng = np.random.default_rng(0)
    clean = generate_run(0, "healthy", np.random.default_rng(1)).vibration[0]
    for fault in (SensorFault("none"), SensorFault("disconnect"), SensorFault("flatline"),
                  SensorFault("noise", 2.0), SensorFault("drift", 0.05),
                  SensorFault("dropout", 0.3)):
        faulty = apply_fault(clean, "vibration", fault, rng, elapsed_windows=20)
        valid = faulty[~np.isnan(faulty)]
        stats = (f"std: {valid.std():.3f}   mean: {valid.mean():+.3f}"
                 if valid.size else "no valid samples")
        print(f"  {fault.kind:<11} NaN samples: {int(np.isnan(faulty).sum()):>5}   {stats}")

    first_train = next(iter_split_runs("train"))
    print(f"\nFirst training run: {first_train.n_windows} windows, "
          f"vibration {first_train.vibration.shape}, acoustic {first_train.acoustic.shape}, "
          f"temperature {first_train.temperature.shape}")


if __name__ == "__main__":
    _demo()