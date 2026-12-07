"""Automated checks for SENTINEL AI. Run from the project root: python -m pytest -q

They use the real trained models (committed in /models) and SIMULATED data only.
"""

import io

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.app.analyze import SAMPLES, analyze_csv, sample_csv
from backend.app.main import app, sessions
from backend.app.simulation import Simulation


@pytest.fixture(scope="module")
def sim_template():
    return Simulation()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


# ------------------------------------------------------------ CSV analysis
def test_sample_csv_has_expected_shape():
    df = pd.read_csv(io.StringIO(sample_csv("degrading", 6)))
    assert list(df.columns) == ["vibration", "acoustic", "temperature"]
    assert df["vibration"].notna().sum() == 6 * SAMPLES["vibration"]
    assert df["acoustic"].notna().sum() == 6 * SAMPLES["acoustic"]
    assert df["temperature"].notna().sum() == 6 * SAMPLES["temperature"]


def test_sample_csv_rejects_unknown_profile():
    with pytest.raises(ValueError):
        sample_csv("not-a-profile", 4)


def test_full_csv_is_analysed_without_reconstruction(sim_template):
    out = analyze_csv(sample_csv("degrading", 8), sim_template.fusion, sim_template.estimator)
    assert out["summary"]["windows"] == 8
    assert out["summary"]["columns_missing"] == []
    assert all(v == 0 for v in out["summary"]["reconstructed_windows"].values())
    assert any(w["condition"] for w in out["windows"])


def test_missing_vibration_column_is_reconstructed(sim_template):
    df = pd.read_csv(io.StringIO(sample_csv("degrading", 8))).drop(columns=["vibration"])
    out = analyze_csv(df.to_csv(index=False), sim_template.fusion, sim_template.estimator)
    assert out["summary"]["columns_missing"] == ["vibration"]
    assert out["summary"]["reconstructed_windows"]["vibration"] == 8
    for w in out["windows"]:
        s = w["sensors"]["vibration"]
        assert s["source"] == "reconstructed"
        assert s["observed"] is None
        assert s["lower"] <= s["reconstructed"] <= s["upper"]
        assert w["condition"] is not None          # still judged from the remaining sensors


def test_csv_without_usable_columns_is_rejected(sim_template):
    with pytest.raises(ValueError):
        analyze_csv("a,b\n1,2\n3,4\n", sim_template.fusion, sim_template.estimator)


def test_csv_too_short_for_one_window_is_rejected(sim_template):
    with pytest.raises(ValueError):
        analyze_csv("vibration\n0.1\n0.2\n0.3\n", sim_template.fusion, sim_template.estimator)


# ------------------------------------------------------------- simulation
def test_disconnected_sensor_is_flagged_and_reconstructed(sim_template):
    sim = Simulation()
    sim.set_profile("degrading")
    sim.inject("vibration", "disconnect", None)
    frame = sim.tick()
    v = frame["sensors"]["vibration"]
    assert v["status"] == "offline"
    assert v["source"] == "reconstructed"
    assert v["reconstruction"]["is_observed"] is False   # reconstructions are never measurements
    assert frame["health"]["available"] is True          # machine still judged from the other sensors


def test_healthy_run_keeps_all_sensors_observed():
    sim = Simulation()
    frame = sim.tick()
    assert all(frame["sensors"][m]["source"] == "observed" for m in ("vibration", "acoustic", "temperature"))


# ---------------------------------------------------------------- API
def test_status_and_evaluation_endpoints(client):
    r = client.get("/api/status", headers={"X-Session-Id": "test-session-status"})
    assert r.status_code == 200 and r.json()["status"] == "ok"
    ev = client.get("/api/evaluation").json()
    assert ev["data"] == "SIMULATED" and ev["results"]["reconstruction"] is not None


def test_sessions_are_isolated(client):
    a = {"X-Session-Id": "test-session-aaaa"}
    b = {"X-Session-Id": "test-session-bbbb"}
    client.post("/api/control/reset", headers=a)
    client.post("/api/control/reset", headers=b)
    assert client.post("/api/step", headers=a).status_code == 200
    assert client.get("/api/status", headers=a).json()["window"] == 1
    assert client.get("/api/status", headers=b).json()["window"] == 0
    assert "test-session-aaaa" in sessions.sessions and "test-session-bbbb" in sessions.sessions


def test_csv_endpoints(client):
    r = client.get("/api/sample-csv?profile=healthy&windows=4")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    out = client.post("/api/analyze-csv", content=r.text, headers={"Content-Type": "text/csv"})
    assert out.status_code == 200 and out.json()["summary"]["windows"] == 4
    bad = client.post("/api/analyze-csv", content="x,y\n1,2\n", headers={"Content-Type": "text/csv"})
    assert bad.status_code == 422