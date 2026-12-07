"""Analyse a user-supplied CSV with the real SENTINEL pipeline (no retraining).

CSV format: columns 'vibration', 'acoustic', 'temperature' (any subset). Each column holds
consecutive samples; one window is 2000 / 8000 / 10 samples (1 second at the simulator's rates).
Empty or NaN cells count as lost samples; a missing column is a disconnected sensor.
"""

from __future__ import annotations

import io
import math

import numpy as np
import pandas as pd

from backend.app.simulation import KEY_TRACE
from ml.config import MODALITIES, SIGNALS
from ml.data_generator import PROFILES, generate_run
from ml.features import FEATURE_NAMES

SAMPLES = {"vibration": SIGNALS.vibration_samples, "acoustic": SIGNALS.acoustic_samples,
           "temperature": SIGNALS.temperature_samples}
MAX_WINDOWS = 30


def _num(x) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def sample_csv(profile: str = "degrading", windows: int = 12) -> str:
    if profile not in PROFILES:
        raise ValueError(f"Unknown profile '{profile}'. Choose from {PROFILES}")
    windows = max(1, min(int(windows), MAX_WINDOWS))
    run = generate_run(0, profile, np.random.default_rng(7))
    idx = np.linspace(0, run.n_windows - 1, min(windows, run.n_windows)).astype(int)
    cols = {m: np.concatenate([run.window(int(i))[m] for i in idx]) for m in MODALITIES}
    df = pd.DataFrame({m: pd.Series(v) for m, v in cols.items()})
    return df.to_csv(index=False, float_format="%.5g")


def analyze_csv(text: str, fusion, estimator) -> dict:
    df = pd.read_csv(io.StringIO(text))
    df.columns = [str(c).strip().lower() for c in df.columns]
    present = [m for m in MODALITIES if m in df.columns and df[m].notna().any()]
    if not present:
        raise ValueError("No data found. The CSV needs at least one column named vibration, acoustic or temperature.")
    arrays = {m: df[m].to_numpy(dtype=float) for m in present}
    counts = {m: (int(df[m].last_valid_index()) + 1) // SAMPLES[m] for m in present}
    n_win = min(max(counts.values()), MAX_WINDOWS)
    if n_win < 1:
        raise ValueError("Not enough samples for one full window. Needed per column: "
                         + ", ".join(f"{m} {SAMPLES[m]}" for m in MODALITIES))

    windows, errors = [], []
    for w in range(n_win):
        win = {}
        for m in MODALITIES:
            n = SAMPLES[m]
            seg = np.full(n, np.nan)
            if m in arrays:
                part = arrays[m][w * n:(w + 1) * n]
                seg[:len(part)] = part
            win[m] = seg
        try:
            res = fusion.analyze(win)
            health = estimator.assess(res)
        except Exception as exc:  # report and continue
            errors.append(f"window {w}: {exc}")
            continue
        sensors = {}
        for m in MODALITIES:
            h = res.health[m]
            kidx = FEATURE_NAMES[m].index(KEY_TRACE[m])
            rec = res.reconstructions.get(m)
            observed = _num(res.features[m][kidx]) if m in res.features else None
            recon = lower = upper = conf = None
            if observed is None and rec is not None and rec.available:
                recon, lower, upper = _num(rec.mean[0][kidx]), _num(rec.lower[0][kidx]), _num(rec.upper[0][kidx])
                conf = _num(rec.confidence)
            source = "observed" if observed is not None else ("reconstructed" if recon is not None else "unavailable")
            sensors[m] = {"status": h.status, "reliability": _num(h.reliability), "reasons": list(h.reasons),
                          "source": source, "key_feature": KEY_TRACE[m], "observed": observed,
                          "reconstructed": recon, "lower": lower, "upper": upper, "confidence": conf}
        windows.append({"t": w, "condition": health.condition if health.available else None,
                        "health_score": _num(health.health_score) if health.available else None,
                        "certainty": _num(health.certainty) if health.available else None,
                        "sensors_used": list(health.sensors_used) if health.available else [],
                        "sensors": sensors})

    conds = [w["condition"] for w in windows if w["condition"]]
    summary = {
        "windows": len(windows),
        "conditions": {c: conds.count(c) for c in ("normal", "warning", "critical")},
        "not_assessed": len(windows) - len(conds),
        "reconstructed_windows": {m: sum(1 for w in windows if w["sensors"][m]["source"] == "reconstructed")
                                  for m in MODALITIES},
        "columns_found": present,
        "columns_missing": [m for m in MODALITIES if m not in present],
    }
    notes = [
        "SENTINEL's models were trained on SIMULATED signals (vibration 2000 Hz, acoustic 8000 Hz, temperature 10 Hz, simulator units).",
        "Data from a different machine, sensor or scale will usually be flagged as unreliable or misjudged until the models are retrained on that machine.",
        "Reconstructed values are estimates, never measurements, and are not used as evidence for the machine condition.",
    ]
    return {"data": "USER-SUPPLIED", "windows": windows, "summary": summary, "notes": notes + errors}