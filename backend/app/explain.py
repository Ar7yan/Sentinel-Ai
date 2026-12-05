"""Plain-language explanations for the dashboard's Intelligence panel.

Rule-based: every sentence is generated from the numbers in the frame (sensor
status, reconstruction confidence, health estimate). Nothing is invented and no
language model is involved. The panel should say so ("basis" field).
"""

from __future__ import annotations

from ml.config import MODALITIES
from ml.recovery import PROBATION_WINDOWS


def explain(frame: dict) -> dict:
    sensors, health = frame["sensors"], frame["health"]
    recovery_state = frame["recovery"]["state"]

    observed = [m for m in MODALITIES if sensors[m]["source"] == "observed"]
    missing = [m for m in MODALITIES if m not in observed]
    degraded = [m for m in observed if sensors[m]["status"] != "online"]
    details: list[str] = []
    recommendations: list[str] = []
    reconstruction: list[dict] = []

    # ---- headline -----------------------------------------------------------
    if health["available"]:
        level = health["condition"]
        headline = (f"Machine condition is {level.upper()} (health score {health['health_score']:.0f}/100, "
                    f"model certainty {health['certainty']:.0%}), based on "
                    f"{len(health['sensors_used'])} of 3 sensors.")
    else:
        level = "unknown"
        headline = "Machine condition cannot be assessed: no trusted sensor is available."

    # ---- missing sensors ----------------------------------------------------
    for m in missing:
        s = sensors[m]
        why = "; ".join(s["reasons"]) or s["status"]
        rec = s["reconstruction"]
        if rec and rec.get("available"):
            weak = rec["confidence"] < 0.5
            reconstruction.append({"sensor": m, "method": rec["method"], "inputs": rec["inputs"],
                                   "confidence": rec["confidence"], "uncertainty": rec["uncertainty"],
                                   "weak": weak, "is_observed": False, "notes": rec["notes"]})
            details.append(f"{m.capitalize()} sensor is {s['status']} ({why}). Its values are ESTIMATES inferred from "
                           f"{' + '.join(rec['inputs'])} using {rec['method']}. Confidence {rec['confidence']:.2f}, "
                           f"uncertainty {rec['uncertainty']:.2f}. These are not measurements.")
            if weak:
                details.append(f"The {m} reconstruction is weak: this combination of remaining sensors explains "
                               f"little of its variation, so the estimated values should not be relied on.")
                recommendations.append(f"Do not rely on the estimated {m} values; restore the {m} sensor as soon as possible.")
        else:
            details.append(f"{m.capitalize()} sensor is {s['status']} ({why}) and cannot be estimated because no "
                           f"other sensor is available.")
        recommendations.append(f"Inspect cabling, power and mounting of the {m} sensor.")

    # ---- degraded sensors ---------------------------------------------------
    for m in degraded:
        s = sensors[m]
        why = "; ".join(s["reasons"]) or "reduced reliability"
        details.append(f"{m.capitalize()} sensor is degraded ({why}). Reliability {s['reliability']:.2f}, "
                       f"fusion weight {s['weight']:.2f}.")
        recommendations.append(f"Check the {m} sensor for interference, damage or a loose mounting.")

    # ---- sensors under verification after reconnecting ---------------------------
    for m in MODALITIES:
        st = recovery_state[m]
        if st["phase"] == "probation":
            details.append(f"{m.capitalize()} sensor has reconnected and is being verified "
                           f"({st['probation_progress']}/{PROBATION_WINDOWS} windows).")

    # ---- recovery events in this window -------------------------------------
    for e in frame["recovery"]["events"]:
        details.append(e["message"])

    # ---- notes from the health estimator ------------------------------------
    details.extend(health.get("notes") or [])

    # ---- machine-level recommendations --------------------------------------
    if health["available"]:
        if level == "critical":
            recommendations.insert(0, "Condition is critical: inspect the machine promptly and consider reducing "
                                      "load. (Rule-based recommendation, not a diagnosis.)")
        elif level == "warning":
            recommendations.insert(0, "Condition is in the warning range: plan an inspection soon and keep watching the trend.")
        if len(health["sensors_used"]) == 1:
            recommendations.append("The assessment relies on a single sensor; treat it as low reliability.")
    if not recommendations:
        recommendations.append("No action needed. Continue monitoring.")

    return {"level": level, "headline": headline,
            "available_modalities": observed, "missing_modalities": missing, "degraded_modalities": degraded,
            "reconstruction": reconstruction, "details": details, "recommendations": recommendations,
            "basis": "Rule-based summary generated from this window's actual backend results (no language model)."}