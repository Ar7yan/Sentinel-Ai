"""Sensor recovery engine for SENTINEL AI.

Tracks every sensor through a simple life cycle, window by window:

    online --(sensor lost)--> outage --(sensor returns)--> probation --> online
                                                              |
                                                  (sensor lost again) -> outage

While a sensor is in OUTAGE the fusion layer reconstructs it. When it comes
back, this engine answers three questions:

  1. How wrong were we?   The returned sensor is compared with what the other
                          sensors predict for the same window ("shadow
                          reconstruction"): error in each feature, and whether
                          the true value fell inside the stated interval.
  2. Is it really back?   A sensor must stay healthy for PROBATION windows
                          (reliability >= 0.75) before it is declared recovered.
                          A sensor that returns noisy stays under probation.
  3. Should we adapt?     If the probation errors were LARGER than the stated
                          intervals promised, the intervals for that sensor are
                          widened (never narrowed) for the rest of the run.

Why widen-only? In testing, letting intervals shrink from a handful of windows
lowered coverage; widening raised it, most for the hard-to-predict sensors.
The evaluation below re-checks this on fresh simulated runs.

A note on what can be compared: during the outage there are no true values, so
the comparison happens AFTER reconnection. The shadow reconstruction uses the
same models that were running during the outage, so it estimates how good the
outage reconstructions were. The evaluation checks that claim.

All data is SIMULATED.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np

from ml.config import MODALITIES, SEED, STATUS_ONLINE
from ml.data_generator import PROFILES, SensorFault, apply_fault, generate_run, iter_split_runs
from ml.features import FEATURE_NAMES, extract_window_features
from ml.fusion import MIN_INPUT_RELIABILITY, FusionResult, SensorFusion
from ml.uncertainty import UncertainReconstruction, UncertaintyEngine

logger = logging.getLogger(__name__)

PROBATION_WINDOWS = 5
HEALTHY_RELIABILITY = 0.75
SCALE_QUANTILE = 0.9
SCALE_MIN, SCALE_MAX = 1.0, 2.0     # intervals may widen up to 2x, never narrow

# Features shown to the user when comparing actual with inferred values.
KEY_FEATURES = {
    "vibration": ("rms", "peak", "kurtosis", "band_350_600"),
    "acoustic": ("rms", "spectral_centroid", "zero_crossing_rate", "band_1500_3500"),
    "temperature": ("mean",),
}


def interval_scale_from_ratios(ratios: np.ndarray) -> float:
    """Interval widening factor from |error| / interval-half-width ratios (<=1 means inside)."""
    ratios = np.asarray(ratios, dtype=float).ravel()
    if ratios.size == 0:
        return 1.0
    return float(np.clip(np.quantile(ratios, SCALE_QUANTILE), SCALE_MIN, SCALE_MAX))


@dataclass
class RecoveryReport:
    modality: str
    status: str                       # outage_started | outage_resumed | reconnected | recovered | reconnected_degraded
    window: int
    outage_windows: int = 0
    message: str = ""
    comparison: list[dict] = field(default_factory=list)   # actual vs inferred, key features
    nmae: float | None = None         # mean |error| in units of each feature's natural spread
    coverage: float | None = None     # share of true feature values inside the stated intervals
    interval_scale: float = 1.0

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("modality", "status", "window", "outage_windows", "message",
                                               "comparison", "nmae", "coverage", "interval_scale")}


class RecoveryEngine:
    def __init__(self, uncertainty: UncertaintyEngine, probation: int = PROBATION_WINDOWS,
                 healthy_reliability: float = HEALTHY_RELIABILITY) -> None:
        if probation < 1:
            raise ValueError("probation must be at least 1 window")
        self.uncertainty = uncertainty
        self.probation = probation
        self.healthy = healthy_reliability
        self.reset()

    def reset(self) -> None:
        self.interval_scale = {m: 1.0 for m in MODALITIES}
        self._state = {m: self._fresh_state() for m in MODALITIES}
        self.latest_reports: dict[str, RecoveryReport] = {}

    @staticmethod
    def _fresh_state() -> dict:
        return {"phase": "online", "outage_len": 0, "records": [], "reconnect_window": None,
                "first_comparison": None, "degraded_reported": False}

    # -- comparing a returned sensor with its shadow reconstruction ------------
    def _compare(self, modality: str, fusion: FusionResult) -> dict | None:
        if modality not in fusion.features:
            return None
        others = {m: v[None, :] for m, v in fusion.features.items()
                  if m != modality and fusion.health[m].reliability >= MIN_INPUT_RELIABILITY}
        if not others:
            return None
        rec = self.uncertainty.reconstruct(modality, others, {m: fusion.health[m].reliability for m in others})
        actual = fusion.features[modality]
        mean, lower, upper = rec.mean[0], rec.lower[0], rec.upper[0]
        half = np.maximum((upper - lower) / 2.0, 1e-12)
        err = np.abs(actual - mean)
        scale = self.uncertainty.engine.scalers[modality].scale_
        return {"actual": actual, "inferred": mean, "lower": lower, "upper": upper,
                "err_std": err / scale, "inside": err <= half, "ratio": err / half,
                "inputs": rec.inputs, "reliability": fusion.health[modality].reliability}

    def _table(self, modality: str, cmp: dict) -> list[dict]:
        names = FEATURE_NAMES[modality]
        rows = []
        for name in KEY_FEATURES[modality]:
            j = names.index(name)
            rows.append({"feature": name, "actual": float(cmp["actual"][j]), "inferred": float(cmp["inferred"][j]),
                         "lower": float(cmp["lower"][j]), "upper": float(cmp["upper"][j]),
                         "inside": bool(cmp["inside"][j])})
        return rows

    # -- main entry point ------------------------------------------------------
    def observe(self, window_index: int, fusion: FusionResult) -> list[RecoveryReport]:
        """Feed one window's fusion result. Returns the events (if any) that happened in this window."""
        events: list[RecoveryReport] = []
        for m in MODALITIES:
            st = self._state[m]
            available = fusion.health[m].available and m in fusion.features
            if st["phase"] == "online":
                if not available:
                    st.update(phase="outage", outage_len=1)
                    events.append(RecoveryReport(m, "outage_started", window_index, 1,
                                                 f"{m} sensor lost. Reconstructing from the remaining sensors."))
            elif st["phase"] == "outage":
                if not available:
                    st["outage_len"] += 1
                else:
                    cmp = self._compare(m, fusion)
                    st.update(phase="probation", reconnect_window=window_index, records=[], degraded_reported=False,
                              first_comparison=cmp)
                    if cmp is not None:
                        st["records"].append(cmp)
                    events.append(RecoveryReport(
                        m, "reconnected", window_index, st["outage_len"],
                        f"{m} sensor is back after {st['outage_len']} window(s). Verifying it over the next "
                        f"{self.probation} windows.",
                        self._table(m, cmp) if cmp else [],
                        float(cmp["err_std"].mean()) if cmp else None,
                        float(cmp["inside"].mean()) if cmp else None, self.interval_scale[m]))
            else:  # probation
                if not available:
                    st.update(phase="outage", outage_len=st["outage_len"] + 1, records=[])
                    events.append(RecoveryReport(m, "outage_resumed", window_index, st["outage_len"],
                                                 f"{m} sensor lost again during verification."))
                    continue
                cmp = self._compare(m, fusion)
                if cmp is not None:
                    st["records"].append(cmp)
                st.setdefault("health", []).append(fusion.health[m].reliability)
                events.extend(self._maybe_finish(m, window_index, fusion))
        for e in events:
            self.latest_reports[e.modality] = e
        return events

    def _maybe_finish(self, m: str, window_index: int, fusion: FusionResult) -> list[RecoveryReport]:
        st = self._state[m]
        window_reliab = st["health"][-self.probation:]
        if len(window_reliab) < self.probation:
            return []
        healthy = float(np.mean(window_reliab)) >= self.healthy and fusion.health[m].status == STATUS_ONLINE
        if not healthy:
            if st["degraded_reported"]:
                return []
            st["degraded_reported"] = True
            return [RecoveryReport(m, "reconnected_degraded", window_index, st["outage_len"],
                                   f"{m} sensor is back but still unreliable (mean reliability "
                                   f"{np.mean(window_reliab):.2f}). Not recovered; continuing verification.")]
        recent = st["records"][-self.probation:]
        nmae = float(np.mean([r["err_std"].mean() for r in recent])) if recent else None
        coverage = float(np.mean([r["inside"].mean() for r in recent])) if recent else None
        if recent:
            self.interval_scale[m] = interval_scale_from_ratios(np.concatenate([r["ratio"] for r in recent]))
        scale = self.interval_scale[m]
        msg = f"{m} sensor recovered after {st['outage_len']} window(s) of outage."
        if nmae is not None:
            msg += (f" During verification the true values fell inside the stated intervals "
                    f"{coverage:.0%} of the time (typical error {nmae:.2f} of natural variation).")
            msg += (f" Intervals widened {scale:.2f}x because errors exceeded what they promised." if scale > 1.0001
                    else " Intervals kept as is.")
        else:
            msg += " No other sensor was available to compare against, so intervals were not adjusted."
        report = RecoveryReport(m, "recovered", window_index, st["outage_len"], msg,
                                self._table(m, st["first_comparison"]) if st["first_comparison"] else [],
                                nmae, coverage, scale)
        self._state[m] = self._fresh_state()
        return [report]

    # -- using the learned adjustment ------------------------------------------
    def adjust(self, rec: UncertainReconstruction) -> UncertainReconstruction:
        """Widen a reconstruction's intervals by this sensor's learned factor (a copy; the input is untouched)."""
        s = self.interval_scale.get(rec.target, 1.0)
        if not rec.available or s <= 1.0:
            return rec
        half = (rec.upper - rec.lower) / 2.0
        return UncertainReconstruction(
            rec.target, True, rec.inputs, rec.method, rec.mean, rec.mean - half * s, rec.mean + half * s,
            float(min(rec.uncertainty * s, 1.0)), rec.confidence, False,
            rec.notes + [f"intervals widened {s:.2f}x after the last sensor recovery"])

    def state(self) -> dict:
        return {m: {"phase": self._state[m]["phase"], "outage_windows": self._state[m]["outage_len"],
                    "probation_progress": min(len(self._state[m].get("health", [])), self.probation),
                    "interval_scale": self.interval_scale[m]} for m in MODALITIES}


# ---------------------------------------------------------------------------
# Evaluation: python -m ml.recovery
# ---------------------------------------------------------------------------
def _demo(fusion: SensorFusion) -> None:
    """Scenario E on one held-out test run: the vibration sensor drops out for 20 windows, then returns."""
    run = list(iter_split_runs("test"))[1]
    engine = RecoveryEngine(fusion.uncertainty)
    rng = np.random.default_rng(5)
    outage = range(10, 30)
    print(f"SCENARIO E on one held-out test run ({run.profile} machine): vibration sensor lost in windows "
          f"{outage.start}-{outage.stop - 1}, returns at window {outage.stop}\n")
    confidences = []
    for w in range(0, 45):
        raw = run.window(w)
        faults = {"vibration": SensorFault("disconnect")} if w in outage else {}
        faulty = {m: apply_fault(raw[m], m, faults.get(m, SensorFault()), rng) for m in MODALITIES}
        res = fusion.analyze(faulty)
        if w in outage and res.reconstructions["vibration"].available:
            confidences.append(res.reconstructions["vibration"].confidence)
        for ev in engine.observe(w, res):
            print(f"[window {ev.window:>2}] {ev.status.upper():<22} {ev.message}")
            if ev.status == "reconnected" and ev.comparison:
                print(f"{'':12}{'feature':<16}{'actual':>10}{'inferred':>11}{'interval':>24}  inside")
                for r in ev.comparison:
                    print(f"{'':12}{r['feature']:<16}{r['actual']:>10.3f}{r['inferred']:>11.3f}"
                          f"{'[%.3f, %.3f]' % (r['lower'], r['upper']):>24}  {'yes' if r['inside'] else 'NO'}")
    print(f"\nDuring the outage the reconstruction confidence averaged {np.mean(confidences):.2f}.")


def _fresh_runs(n: int) -> list[dict[str, np.ndarray]]:
    """Features of brand-new simulated runs (a seed family no earlier step used)."""
    out = []
    for i in range(n):
        run = generate_run(i, PROFILES[i % len(PROFILES)], np.random.default_rng([SEED, 3, i]))
        feats = {m: [] for m in MODALITIES}
        for w in range(run.n_windows):
            for m, v in extract_window_features(run.window(w)).items():
                feats[m].append(v)
        out.append({m: np.vstack(v) for m, v in feats.items()})
    return out


def _protocol(uncertainty: UncertaintyEngine, runs: list[dict[str, np.ndarray]]) -> dict:
    """Outage in windows 10-39, return at 40, probation 40-44, then check windows 45+ of the same run."""
    results = {}
    for target in MODALITIES:
        inputs = tuple(m for m in MODALITIES if m != target)
        scale_ref = uncertainty.engine.scalers[target].scale_
        outage_err, probation_err, cov0, cov1, factors = [], [], [], [], []
        for f in runs:
            def rec(sl):
                return uncertainty.reconstruct(target, {m: f[m][sl] for m in inputs})
            out_s, pro_s, fut_s = slice(10, 40), slice(40, 40 + PROBATION_WINDOWS), slice(40 + PROBATION_WINDOWS, None)
            r_out, r_pro, r_fut = rec(out_s), rec(pro_s), rec(fut_s)
            outage_err.append(np.mean(np.abs(f[target][out_s] - r_out.mean) / scale_ref))
            probation_err.append(np.mean(np.abs(f[target][pro_s] - r_pro.mean) / scale_ref))
            half_p = np.maximum((r_pro.upper - r_pro.lower) / 2.0, 1e-12)
            s = interval_scale_from_ratios(np.abs(f[target][pro_s] - r_pro.mean) / half_p)
            half_f = (r_fut.upper - r_fut.lower) / 2.0
            err_f = np.abs(f[target][fut_s] - r_fut.mean)
            cov0.append(np.mean(err_f <= half_f))
            cov1.append(np.mean(err_f <= half_f * s))
            factors.append(s)
        cov0, cov1, factors = np.array(cov0), np.array(cov1), np.array(factors)
        results[target] = {"outage_nmae": float(np.mean(outage_err)), "probation_nmae": float(np.mean(probation_err)),
                           "coverage_before": float(cov0.mean()), "coverage_after": float(cov1.mean()),
                           "worst_before": float(cov0.min()), "worst_after": float(cov1.min()),
                           "mean_scale": float(factors.mean()), "runs_widened": int(np.sum(factors > 1.0001)),
                           "runs": len(runs)}
    return results


def _print_protocol(res: dict) -> None:
    n = next(iter(res.values()))["runs"]
    print(f"\nRECOVERY STATISTICS on {n} fresh simulated runs (no earlier step used these runs)")
    print("Outage in windows 10-39, return at window 40, 5 verification windows, then coverage of the 90% "
          "intervals on windows 45-119 of the same run.\n")
    print(f"{'sensor':<13}{'outage error':>13}{'verification':>14}{'coverage before':>17}{'after':>8}"
          f"{'worst run before':>18}{'after':>7}{'runs widened':>14}{'mean factor':>13}")
    for m, r in res.items():
        print(f"{m:<13}{r['outage_nmae']:>13.3f}{r['probation_nmae']:>14.3f}{r['coverage_before']:>17.3f}"
              f"{r['coverage_after']:>8.3f}{r['worst_before']:>18.2f}{r['worst_after']:>7.2f}"
              f"{r['runs_widened']:>10}/{r['runs']}{r['mean_scale']:>13.2f}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print("SENTINEL AI recovery engine (all data is SIMULATED)\n")
    fusion = SensorFusion.load()
    _demo(fusion)

    start = time.time()
    print("\nGenerating 20 fresh runs for the statistics (about a minute)...")
    runs = _fresh_runs(20)
    res = _protocol(fusion.uncertainty, runs)
    print(f"(took {time.time() - start:.0f}s)")
    _print_protocol(res)

    import json
    from ml.config import RESULTS_DIR, ensure_directories
    ensure_directories()
    (RESULTS_DIR / "recovery_metrics.json").write_text(json.dumps({"data": "SIMULATED", "results": res}, indent=2))
    print(f"\nSaved metrics to: {RESULTS_DIR / 'recovery_metrics.json'}")


if __name__ == "__main__":
    main()