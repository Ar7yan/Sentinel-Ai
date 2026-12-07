# SENTINEL AI — When Sensors Fail, Intelligence Doesn't.

Hackathon project for **SNH-AI-04 SenseFusion: AI for Missing-Sensor Intelligence**.

SENTINEL AI monitors an industrial motor with three sensors (vibration, acoustic, temperature).
When a sensor fails, gets noisy or drifts, it:

1. **detects** the problem and scores each sensor's reliability,
2. **reconstructs** the missing sensor's information from the others (real ML, never presented as a measurement),
3. **quantifies uncertainty** (90% prediction intervals and a confidence score),
4. **keeps classifying machine condition** (normal / warning / critical), and
5. **recovers** when the sensor reconnects, with a probation period and widened intervals where needed.

> **All data is SIMULATED.** A hidden machine state (rpm, load, fault severity) generates all three sensors with independent noise. Clean ground truth exists only because it is a simulation, and the UI labels it as such.

## Architecture

```
simulated machine -> fault injection -> features (SciPy / librosa)
   -> sensor health engine (online / degraded / offline + reliability)
   -> reconstruction (ExtraTrees per missing sensor and available subset)
   -> uncertainty (split conformal intervals, confidence)
   -> adaptive fusion (reliability x informativeness weights, consistency checks)
   -> machine health (logistic regression + ridge severity, "gated" strategy)
   -> recovery engine (outage -> probation -> online, interval recalibration)
   -> FastAPI (REST + WebSocket, 1 Hz) -> React dashboard
```

| Folder | Contents |
|---|---|
| `ml/` | The ML pipeline (one module per stage, each runnable with `python -m ml.<name>`) |
| `backend/app/` | FastAPI app, live simulation engine, rule-based explanations |
| `frontend/` | React + Vite + Tailwind + Recharts dashboard |
| `evaluation/results/` | Measured metrics (JSON) shown on the Analytics page |

## Run it (Windows, PowerShell)

Requirements: Python 3.13, Node 22.

```powershell
# 1. Backend environment (project root)
py -3.13 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r backend\requirements.txt

# 2. Build data features and train models (one-off, about 10 minutes in total)
python -m ml.features
python -m ml.sensor_health
python -m ml.reconstruction
python -m ml.uncertainty
python -m ml.fusion
python -m ml.health_classifier
python -m ml.recovery

# 3. Start the API (keep this terminal open)
python -m uvicorn backend.app.main:app --port 8000

# 4. Dashboard (new terminal)
cd frontend
npm.cmd install
npm.cmd run dev
```

Open http://localhost:5173. API docs: http://127.0.0.1:8000/docs.
Trained models and generated data are not committed (see `.gitignore`); step 2 recreates them deterministically (SEED = 42).

## Demo scenarios (Reconstruction Lab)

| | Scenario | What happens |
|---|---|---|
| A | Normal operation | All sensors online |
| B | Vibration failure | Vibration disconnects; reconstructed from acoustic + temperature |
| C | Noisy acoustic | Acoustic gets 4x noise; it is down-weighted / excluded |
| D | Multiple failure | Vibration disconnects, temperature flatlines; acoustic only |
| E | Recovery | Vibration lost for 12 s, then reconnects; probation, then back online |

## Measured results (held-out test runs, SIMULATED data)

Numbers come from `evaluation/results/*.json` and the Analytics page.

- **Reconstruction:** NMAE about 0.19-0.21 for vibration and acoustic (vs 0.86-0.87 for a mean baseline).
  Temperature reconstruction is weak (R2 about 0.13-0.32).
- **Honest comparison:** a plain Ridge regression is about as accurate as our ExtraTrees reconstruction in several cases.
- **Condition accuracy with only vibration available:** 93.3% (SENTINEL) vs 52.8% (mean imputation) vs 45.2% (majority class).
- **Acoustic sensor at 2x noise:** 94.6% with sensor-health gating vs 46.3% when all sensors are trusted blindly.
- **Uncertainty:** 90% intervals reach about 92-95% average coverage for vibration and acoustic, but individual runs vary (worst run about 73%).

## Real-data check (IM-VACD phone recordings)

To test the core idea outside the simulator, I ran it on the public IM-VACD dataset: 256 real induction-motor recordings made with smartphones (3-axis accelerometer at about 99 Hz as the vibration sensor, microphone as the acoustic sensor). Temperature is not in this dataset, so it was not tested. Models were retrained on this data, and recordings (not windows) were split into train/calibration/test. Reproduce with `python -m ml.real_data`. Results are in `evaluation/results/real_data_metrics.json`.

**Recordings the model had not seen (same phones, 52 test recordings)**

| Task | SENTINEL (ExtraTrees) | Ridge | Mean baseline |
|---|---|---|---|
| Sound to vibration features, R² | 0.64 | 0.29 | -0.04 |
| Vibration to sound features, R² | 0.60 | 0.40 | -0.08 |

- 90% interval coverage: 89.3% and 93.1% on average, but as low as 48% on the worst single recording.
- Healthy vs faulty with vibration missing (balanced accuracy): sound only 95.2%, reconstruct-then-classify 79.7%, mean imputation 69.1%.
- Healthy vs faulty with sound missing: reconstruct-then-classify 99.3%, mean imputation 94.1%, vibration only 92.2%.

**A phone the model had never seen (Galaxy A50, 96 test recordings)**

- Sound to vibration reconstruction did **not** transfer: R² -0.65, no better than the mean baseline (-0.65); interval coverage 51.6%.
- Vibration to sound was modest: R² 0.27 (mean baseline -0.23); Ridge failed (-2.94).
- Reconstruct-then-classify did not beat simply using the remaining sensor (vibration missing: 89.9% vs 92.6% sound only; sound missing: 86.6% vs 88.1% vibration only), though both beat mean imputation.

**What this means.** Reconstruction beats a mean baseline on real recordings similar to the training data, and falling back to the remaining sensor is the robust choice. Reconstruction does not transfer across devices without retraining or recalibration. Caveats: only 256 recordings, test recordings are repeats of the same conditions as training ones (so same-phone numbers are optimistic), 88% of windows are faulty, and the 99 Hz accelerometer cannot see bearing or gear frequencies.

## Path to real machines

SENTINEL's pipeline is sensor-agnostic after feature extraction. Connecting a real motor would need:

1. An ingestion endpoint (for example MQTT or HTTP) that delivers one synchronized window per sensor per second in place of the simulator.
2. Collecting healthy and faulty recordings from that specific machine, then retraining the reconstruction, uncertainty and health models on them. The real-data check above shows models do not transfer between devices as they are.
3. Re-validating interval coverage on held-out recordings from that machine before trusting the confidence numbers.

None of this is built yet. The hosted demo runs only on simulated data.

## How it works

```mermaid
flowchart LR
  S["Sensors<br/>vibration, sound, temperature<br/>(simulated or uploaded CSV)"] --> H["Sensor health monitor<br/>online / degraded / offline<br/>checks missing, flat, noisy, offset"]
  H --> F["Feature extraction<br/>from trusted sensors only"]
  H -->|"sensor missing or unreliable"| R["Reconstruction<br/>ExtraTrees per missing sensor"]
  F --> R
  R --> U["Uncertainty<br/>90% conformal interval + confidence"]
  F --> X["Adaptive fusion<br/>trust weights per sensor"]
  U --> X
  X --> E["Condition estimator<br/>normal / warning / critical<br/>uses measured values only"]
  H --> V["Recovery engine<br/>probation after reconnect<br/>widen-only recalibration"]
  V --> X
  E --> A["FastAPI + WebSocket"]
  X --> A
  A --> D["React dashboard<br/>observed vs reconstructed, always labelled"]
```

Reconstructed values are shown as estimates with intervals and are never used as evidence for the machine condition.

## Limitations

- Simulated data is cleaner than real machinery; real-world accuracy would be lower.
- Temperature is a weak predictor of the other sensors, so reconstructing it is low-confidence (and flagged as such).
- Slow drift on temperature alone is not detectable.
- Weak acoustic noise (about 1x the healthy level) goes undetected.
- Two noisy sensors at once reduce the health estimate to temperature only (about 72% accuracy).
- Reconstructed sensors add no new evidence to the health estimate; they complete the picture and explain it.
- Interval coverage is an average over runs, not a guarantee for one machine.

## Tech stack

Python, FastAPI, Uvicorn, NumPy, Pandas, SciPy, scikit-learn, librosa, joblib, Pydantic. React, Vite, Tailwind CSS, Recharts, Lucide, Axios.