"""Central configuration for SENTINEL AI.

All data produced from this configuration is SIMULATED. No real machine
data is used anywhere in this project.
"""

from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "evaluation" / "results"


def ensure_directories() -> None:
    """Create output folders if they do not exist yet."""
    for folder in (DATA_DIR, MODELS_DIR, RESULTS_DIR):
        folder.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Global constants
# ---------------------------------------------------------------------------
SEED = 42

MODALITIES = ("vibration", "acoustic", "temperature")

# Sensor status values used by the health engine and the API.
STATUS_ONLINE = "online"
STATUS_DEGRADED = "degraded"
STATUS_OFFLINE = "offline"

# Machine operating conditions (class labels, in increasing severity).
CONDITIONS = ("normal", "warning", "critical")

# Hidden "fault severity" (0 = healthy, 1 = failing) drives all three sensors.
# Ground-truth condition labels are derived from it using these thresholds.
WARNING_SEVERITY = 0.30
CRITICAL_SEVERITY = 0.65


# ---------------------------------------------------------------------------
# Signal configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SignalConfig:
    """Sampling setup. One 'window' is one synchronized time slice."""

    window_seconds: float = 1.0
    vibration_fs: int = 2000   # Hz
    acoustic_fs: int = 8000    # Hz
    temperature_fs: int = 10   # Hz

    def __post_init__(self) -> None:
        for name in ("window_seconds", "vibration_fs", "acoustic_fs", "temperature_fs"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")

    @property
    def vibration_samples(self) -> int:
        return int(self.vibration_fs * self.window_seconds)

    @property
    def acoustic_samples(self) -> int:
        return int(self.acoustic_fs * self.window_seconds)

    @property
    def temperature_samples(self) -> int:
        return int(self.temperature_fs * self.window_seconds)


# ---------------------------------------------------------------------------
# Dataset configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DatasetConfig:
    """Each 'run' is one simulated machine session.

    Splits are made BY RUN so that training, calibration and test data never
    share a session. This prevents data leakage.
    """

    train_runs: int = 40
    calibration_runs: int = 10
    test_runs: int = 20
    windows_per_run: int = 120

    # Operating ranges (randomly chosen per run)
    rpm_range: tuple = (1200.0, 3000.0)
    load_range: tuple = (0.3, 1.0)           # fraction of rated load
    ambient_temp_range: tuple = (20.0, 35.0)  # degrees Celsius

    def __post_init__(self) -> None:
        counts = (self.train_runs, self.calibration_runs, self.test_runs, self.windows_per_run)
        if any(c <= 0 for c in counts):
            raise ValueError("Run and window counts must be positive")
        if not 0 < WARNING_SEVERITY < CRITICAL_SEVERITY < 1:
            raise ValueError("Severity thresholds must satisfy 0 < warning < critical < 1")


SIGNALS = SignalConfig()
DATASET = DatasetConfig()


def severity_to_condition(severity: float) -> str:
    """Map hidden fault severity (0..1) to a condition label."""
    if severity >= CRITICAL_SEVERITY:
        return "critical"
    if severity >= WARNING_SEVERITY:
        return "warning"
    return "normal"


if __name__ == "__main__":
    ensure_directories()
    print("SENTINEL AI configuration (all data is SIMULATED)")
    print(f"Project root     : {PROJECT_ROOT}")
    print(f"Modalities       : {MODALITIES}")
    print(f"Samples/window   : vib={SIGNALS.vibration_samples}, "
          f"acoustic={SIGNALS.acoustic_samples}, temp={SIGNALS.temperature_samples}")
    total = DATASET.train_runs + DATASET.calibration_runs + DATASET.test_runs
    print(f"Total windows    : {total * DATASET.windows_per_run}")
    print(f"Severity 0.10 -> {severity_to_condition(0.10)}")
    print(f"Severity 0.45 -> {severity_to_condition(0.45)}")
    print(f"Severity 0.80 -> {severity_to_condition(0.80)}")