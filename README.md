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