"""FastAPI service: credit default scoring + SHAP explanations + dashboard."""

from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

# Make the shared src/ package importable.
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "src"))

from data import CreditPreprocessor, FEATURE_ORDER  # noqa: E402
from explain import CreditExplainer  # noqa: E402
from schema import (  # noqa: E402
    ApplicantData,
    HealthResponse,
    PredictionResponse,
)

MODELS_DIR = ROOT / "models"
STATIC_DIR = Path(__file__).resolve().parent / "static"

# Default risk-band cut points; overridable via metadata.json.
DEFAULT_BANDS = {"low": 0.10, "medium": 0.30}


class Artifacts:
    """Holds everything loaded once at startup."""

    model = None
    preprocessor: CreditPreprocessor | None = None
    explainer: CreditExplainer | None = None
    metadata: dict = {}
    bands: dict = DEFAULT_BANDS

    @property
    def loaded(self) -> bool:
        return self.model is not None


state = Artifacts()


def load_artifacts() -> None:
    import xgboost as xgb

    model_path = MODELS_DIR / "xgb_model.json"
    prep_path = MODELS_DIR / "preprocessor.json"
    meta_path = MODELS_DIR / "metadata.json"

    if not model_path.exists():
        # Allow the API to boot without a model so /health reports cleanly.
        print(f"[startup] No model found at {model_path}. Train on Kaggle first.")
        return

    model = xgb.XGBClassifier()
    model.load_model(str(model_path))
    state.model = model

    state.preprocessor = CreditPreprocessor.load(str(prep_path))
    state.explainer = CreditExplainer(model)

    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as fh:
            state.metadata = json.load(fh)
        state.bands = state.metadata.get("risk_bands", DEFAULT_BANDS)

    print("[startup] Artifacts loaded successfully.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="Credit Default Risk Scoring API",
    description=(
        "XGBoost + Optuna credit-risk model with SHAP explanations, trained on "
        "the Kaggle 'Give Me Some Credit' dataset."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


def risk_band(prob: float) -> str:
    if prob < state.bands["low"]:
        return "Low"
    if prob < state.bands["medium"]:
        return "Medium"
    return "High"


def calibrate(prob: float) -> float:
    """Apply Platt scaling (if present) to turn the model's raw probability into
    a calibrated one: sigmoid(a * logit(prob) + b)."""
    cal = state.metadata.get("calibration")
    if not cal or cal.get("method") != "platt":
        return prob
    import math

    p = min(max(prob, 1e-6), 1 - 1e-6)
    margin = math.log(p / (1 - p))
    z = cal["a"] * margin + cal["b"]
    return 1.0 / (1.0 + math.exp(-z))


@app.get("/", include_in_schema=False)
def dashboard():
    index = STATIC_DIR / "index.html"
    if index.exists():
        return FileResponse(str(index))
    return {"message": "Dashboard not found. See /docs for the API."}


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        model_loaded=state.loaded,
        model_trained_at=state.metadata.get("trained_at"),
        test_auc_roc=state.metadata.get("metrics", {}).get("auc_roc"),
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(applicant: ApplicantData):
    if not state.loaded:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Train on Kaggle and place artifacts in models/.",
        )

    raw = pd.DataFrame([applicant.to_original_row()])
    features = state.preprocessor.transform(raw)
    features = features.reindex(columns=FEATURE_ORDER)

    raw_prob = float(state.model.predict_proba(features)[0, 1])
    prob = calibrate(raw_prob)
    threshold = float(state.metadata.get("threshold", 0.5))
    top_factors = state.explainer.explain_row(features, top_k=6)

    return PredictionResponse(
        default_probability=round(prob, 4),
        risk_band=risk_band(prob),
        threshold=threshold,
        prediction=int(prob >= threshold),
        base_value=round(state.explainer.base_value, 4),
        top_factors=top_factors,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)
