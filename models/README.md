# Model artifacts

Run [`notebooks/credit_risk_kaggle.ipynb`](../notebooks/credit_risk_kaggle.ipynb)
on Kaggle (GPU), then download these three files from `/kaggle/working/` into
this folder:

| File | What it is |
|------|------------|
| `xgb_model.json` | The trained XGBoost booster |
| `preprocessor.json` | Learned imputation values + outlier caps |
| `metadata.json` | Feature order, decision threshold, risk bands, and test metrics |

The API (`app/main.py`) loads all three at startup. Until they exist,
`/health` reports `model_loaded: false` and `/predict` returns HTTP 503.
