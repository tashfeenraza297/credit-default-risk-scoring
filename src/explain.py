"""Per-applicant explanations via XGBoost's native TreeSHAP (`pred_contribs`).

We deliberately do NOT use the `shap` package at serving time. XGBoost computes
exact TreeSHAP values itself through ``Booster.predict(..., pred_contribs=True)``,
which returns one signed contribution per feature plus a bias (base) term — in
log-odds space. This avoids brittle shap/xgboost version coupling in the API
and keeps the serving image lean. (The training notebook still uses `shap` for
the global summary plots, where Kaggle's versions are aligned.)
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from data import FEATURE_LABELS, FEATURE_ORDER  # noqa: E402


class CreditExplainer:
    """Produces per-applicant factor breakdowns using XGBoost TreeSHAP."""

    def __init__(self, model):
        self.booster = model.get_booster()
        self._base_value = 0.0

    def _pred_contribs(self, features: pd.DataFrame) -> np.ndarray:
        """Return TreeSHAP contributions, shape (n_rows, n_features + 1)."""
        import xgboost as xgb

        dmatrix = xgb.DMatrix(features, feature_names=list(features.columns))
        # pred_contribs gives margin-space contributions; last column is the bias.
        return np.asarray(self.booster.predict(dmatrix, pred_contribs=True))

    @property
    def base_value(self) -> float:
        """Expected (base) log-odds. Populated after the first explain_row call."""
        return float(self._base_value)

    def explain_row(self, features: pd.DataFrame, top_k: int = 6) -> List[dict]:
        """Return the top_k largest-magnitude contributions for one applicant.

        ``features`` must be a single-row DataFrame ordered by FEATURE_ORDER.
        """
        contribs = self._pred_contribs(features)[0]
        self._base_value = float(contribs[-1])
        shap_row = contribs[: len(FEATURE_ORDER)]

        row = features.iloc[0]
        contributions = [
            {
                "feature": name,
                "label": FEATURE_LABELS.get(name, name),
                "value": float(row[name]),
                "shap_value": float(sv),
                "direction": "increases" if sv >= 0 else "decreases",
            }
            for name, sv in zip(FEATURE_ORDER, shap_row)
        ]

        contributions.sort(key=lambda c: abs(c["shap_value"]), reverse=True)
        return contributions[:top_k]
