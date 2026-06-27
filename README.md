# Credit Default Risk Scoring — Explainable ML

An end-to-end machine-learning system that predicts the probability a loan
applicant will default, **and explains why** for every individual decision.

Built on the Kaggle [*Give Me Some Credit*](https://www.kaggle.com/c/GiveMeSomeCredit)
dataset (150,000 borrowers). The model is trained on a GPU Kaggle kernel and
served locally through a FastAPI endpoint with an interactive dashboard.

```
EDA → cleaning + feature engineering → XGBoost (Optuna-tuned)
    → evaluation (AUC-ROC / AUC-PR / KS / calibration)
    → SHAP explanations → FastAPI → HTML dashboard
```

---

## Dashboard

![Dashboard screenshot](assets/dashboard.png)

*Enter applicant details → get a calibrated default probability, a Low / Medium /
High risk band, and the top SHAP factors driving the score (red = increases risk,
green = decreases).*

---

## Highlights

- **Gradient-boosted classifier** (XGBoost) tuned with **Optuna** (50-trial TPE
  search, GPU-accelerated, cross-validated AUC objective).
- **Handles real-world data issues**: ~20% missing income, sentinel-coded
  past-due fields (`96`/`98`), heavy-tailed ratios, and 6.7% class imbalance.
- **Explainability**: SHAP / TreeSHAP for both global feature importance and
  per-applicant factor breakdowns (which features pushed the risk up vs. down).
- **Production-style serving**: FastAPI `/predict` endpoint with Pydantic
  validation, a graceful no-model state, and a single-page dashboard.
- **Trustworthy probabilities**: reported with AUC-PR, the KS statistic, a
  reliability/calibration curve, and Brier score — not just accuracy.
- **Containerized** with Docker; covered by API tests.

---

## Architecture

| Layer | What it does | Files |
|-------|--------------|-------|
| Training | EDA, tuning, training, evaluation, export — runs on Kaggle GPU | [`notebooks/credit_risk.ipynb`](notebooks/credit_risk.ipynb) |
| Preprocessing | Learns imputation + outlier caps on train, applies identically at serving | [`src/data.py`](src/data.py) |
| Explainability | Per-applicant TreeSHAP contributions | [`src/explain.py`](src/explain.py) |
| API contract | Request/response schemas | [`src/schema.py`](src/schema.py) |
| Serving | FastAPI app: `/predict`, `/health`, dashboard | [`app/main.py`](app/main.py) |
| Dashboard | Risk gauge + SHAP factor chart | [`app/static/index.html`](app/static/index.html) |

The cleaning/feature-engineering logic lives in one place (`CreditPreprocessor`)
and is reused by both the notebook and the API, so **training and serving can't
drift apart**. Learned statistics are serialized to `models/preprocessor.json`.

---

## How to run

### 1. Train on Kaggle (GPU)
1. Open [`notebooks/credit_risk.ipynb`](notebooks/credit_risk.ipynb) in a Kaggle kernel.
2. **+ Add Input** → the *Give Me Some Credit* dataset.
3. **Settings → Accelerator → GPU**.
4. Run all cells. The last cell writes three files to `/kaggle/working/`.
5. Download `xgb_model.json`, `preprocessor.json`, `metadata.json` into [`models/`](models/).

### 2. Serve locally
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Open <http://localhost:8000> for the dashboard, or <http://localhost:8000/docs>
for the interactive API. (If port 8000 is busy on your machine, add `--port 8050`.)

### 3. Or run with Docker
```bash
docker build -t credit-risk .
docker run -p 8000:8000 credit-risk
```

### 4. Run the tests
```bash
pytest
```

---

## API

`POST /predict`
```json
{
  "revolving_utilization": 0.35, "age": 45, "num_30_59_days_past_due": 0,
  "debt_ratio": 0.2, "monthly_income": 6000, "num_open_credit_lines": 8,
  "num_90_days_late": 0, "num_real_estate_loans": 1,
  "num_60_89_days_past_due": 0, "num_dependents": 2
}
```
Response:
```json
{
  "default_probability": 0.0412,
  "risk_band": "Low",
  "threshold": 0.21,
  "prediction": 0,
  "base_value": 0.39,
  "top_factors": [
    {"feature": "RevolvingUtilizationOfUnsecuredLines",
     "label": "Credit utilization ratio", "value": 0.35,
     "shap_value": -0.42, "direction": "decreases"}
  ]
}
```
`monthly_income` and `num_dependents` may be `null` (the model handles missing
income explicitly via an `IncomeMissing` flag).

---

## Results

Evaluated on a held-out 20% test set (30,000 applicants):

| Metric | Test value | Notes |
|--------|-----------|-------|
| **AUC-ROC** | **0.868** | Ties the original Kaggle competition winner (~0.870) |
| **KS statistic** | **0.583** | Strong separation (>0.5 is excellent in credit scoring) |
| **AUC-PR** | **0.401** | ~6× better than the 0.067 random baseline under 6.7% imbalance |
| **Brier score** | **0.049** | After Platt calibration (raw 0.061 → 0.049); mean predicted prob 0.067 = true default rate |
| **Decision threshold (max-F1)** | **0.190** | Sensible value near the base rate after calibration |

**Probability calibration:** the ranking model uses `scale_pos_weight` to handle
imbalance, which inflates raw probabilities. **Platt scaling** (a 2-parameter
logistic fit on a held-out validation split) corrects them so the output is a
trustworthy probability — verified by the Brier score and the reliability curve.
AUC/KS are unchanged by calibration (it rescales without re-ranking).

### Evaluation curves

ROC, Precision–Recall, and the post-calibration reliability curve (the green line
hugging the diagonal is the proof the probabilities are trustworthy):

![Evaluation curves](assets/evaluation_curves.png)

### Feature importance (SHAP)

Global drivers of predicted risk. Note that an engineered feature, `TotalPastDue`,
ranks second:

![SHAP feature importance](assets/shap_importance.png)

The beeswarm view and a single-applicant explanation are in
[`assets/`](assets/) and reproduced in the notebook.

---

## Model Card

- **Intended use** — Educational / portfolio demonstration of an explainable
  credit-risk scoring pipeline. **Not** for real lending decisions.
- **Training data** — Kaggle *Give Me Some Credit* (2011); historical US consumer
  credit data. It reflects the population and economic conditions of that period.
- **Target** — `SeriousDlqin2yrs`: serious delinquency (90+ days past due) within
  two years.
- **Inputs** — 10 borrower features (utilization, age, debt ratio, income,
  past-due counts, open lines, dependents) plus 4 engineered features.
- **Performance** — See the Results table; evaluated on a held-out 20% test split.
- **Limitations & fairness** — The dataset contains `age`, a protected attribute;
  using age in a lending model can raise legal/ethical concerns and is included
  here only for fidelity to the benchmark. The data may encode historical biases.
  Probabilities are calibration-checked but should not be treated as ground truth.
  No fairness mitigation (e.g. reweighing, equalized odds) is applied.
- **Explainability** — Every prediction ships with SHAP contributions so a
  reviewer can see the drivers behind a score.

---

## Tech stack
Python · XGBoost · Optuna · SHAP / TreeSHAP · scikit-learn · pandas ·
FastAPI · Pydantic · Uvicorn · Chart.js · Docker · pytest
