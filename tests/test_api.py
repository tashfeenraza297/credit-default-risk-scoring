"""API smoke tests.

These run against the FastAPI app via TestClient. The /predict tests are
skipped automatically if no trained model is present in models/ (e.g. before
you've run the Kaggle notebook and downloaded the artifacts).
"""

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))

from app.main import app, MODELS_DIR  # noqa: E402


@pytest.fixture(scope="module")
def client():
    # Context-managing the client triggers FastAPI's lifespan (model loading).
    with TestClient(app) as c:
        yield c


MODEL_PRESENT = (MODELS_DIR / "xgb_model.json").exists()
needs_model = pytest.mark.skipif(not MODEL_PRESENT, reason="trained model not present")

SAMPLE = {
    "revolving_utilization": 0.35,
    "age": 45,
    "num_30_59_days_past_due": 0,
    "debt_ratio": 0.2,
    "monthly_income": 6000,
    "num_open_credit_lines": 8,
    "num_90_days_late": 0,
    "num_real_estate_loans": 1,
    "num_60_89_days_past_due": 0,
    "num_dependents": 2,
}


def test_health_ok(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"


def test_validation_rejects_bad_age(client):
    bad = {**SAMPLE, "age": 5}
    res = client.post("/predict", json=bad)
    assert res.status_code == 422


@needs_model
def test_predict_shape(client):
    res = client.post("/predict", json=SAMPLE)
    assert res.status_code == 200
    body = res.json()
    assert 0.0 <= body["default_probability"] <= 1.0
    assert body["risk_band"] in {"Low", "Medium", "High"}
    assert len(body["top_factors"]) >= 1
    factor = body["top_factors"][0]
    assert {"feature", "label", "value", "shap_value", "direction"} <= factor.keys()


@needs_model
def test_missing_income_allowed(client):
    payload = {**SAMPLE, "monthly_income": None, "num_dependents": None}
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
