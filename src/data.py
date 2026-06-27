"""Data cleaning + feature engineering for the Give Me Some Credit dataset.

This module is the single source of truth for how raw applicant data is turned
into model features. The Kaggle training notebook inlines the same
``CreditPreprocessor`` logic so that training and serving stay consistent.

The preprocessor is *fit* on the training split (it learns medians and outlier
caps) and then *applied* unchanged at serving time. The learned statistics are
saved to ``models/preprocessor.json`` so the API never has to recompute them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Column definitions (must match the Kaggle CSV header exactly)
# ---------------------------------------------------------------------------
TARGET = "SeriousDlqin2yrs"

ORIGINAL_FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines",
    "age",
    "NumberOfTime30-59DaysPastDueNotWorse",
    "DebtRatio",
    "MonthlyIncome",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate",
    "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfDependents",
]

PAST_DUE_COLS = [
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
    "NumberOfTime60-89DaysPastDueNotWorse",
]

# Engineered features, in the order they are appended.
ENGINEERED_FEATURES = [
    "IncomeMissing",
    "TotalPastDue",
    "IncomePerDependent",
    "MonthlyDebtPayment",
]

# Final feature order fed to the model. Persisted in metadata.json too.
FEATURE_ORDER = ORIGINAL_FEATURES + ENGINEERED_FEATURES

# Human-readable labels for SHAP output / dashboard.
FEATURE_LABELS = {
    "RevolvingUtilizationOfUnsecuredLines": "Credit utilization ratio",
    "age": "Age",
    "NumberOfTime30-59DaysPastDueNotWorse": "Times 30-59 days past due",
    "DebtRatio": "Debt ratio",
    "MonthlyIncome": "Monthly income",
    "NumberOfOpenCreditLinesAndLoans": "Open credit lines & loans",
    "NumberOfTimes90DaysLate": "Times 90+ days late",
    "NumberRealEstateLoansOrLines": "Real-estate loans/lines",
    "NumberOfTime60-89DaysPastDueNotWorse": "Times 60-89 days past due",
    "NumberOfDependents": "Number of dependents",
    "IncomeMissing": "Income not reported",
    "TotalPastDue": "Total past-due events",
    "IncomePerDependent": "Income per dependent",
    "MonthlyDebtPayment": "Estimated monthly debt payment",
}

# Sentinel values that appear in the past-due columns and mean "unknown".
_PAST_DUE_SENTINELS = (96, 98)


@dataclass
class CreditPreprocessor:
    """Learns imputation values + outlier caps on train data, applies them anywhere."""

    age_median: float = 38.0
    income_median: float = 5400.0
    dependents_median: float = 0.0
    past_due_fill: float = 0.0
    revolving_util_cap: float = 10.0
    debt_ratio_cap: float = 5000.0
    fitted: bool = field(default=False)

    # -- fitting -----------------------------------------------------------
    def fit(self, df: pd.DataFrame) -> "CreditPreprocessor":
        valid_age = df["age"].where((df["age"] >= 18) & (df["age"] <= 100))
        self.age_median = float(valid_age.median())

        income = df["MonthlyIncome"].where(df["MonthlyIncome"] > 0)
        self.income_median = float(income.median())

        self.dependents_median = float(df["NumberOfDependents"].median())

        # Median of the realistic past-due counts (sentinels excluded).
        clean_pd = df[PAST_DUE_COLS].where(
            ~df[PAST_DUE_COLS].isin(_PAST_DUE_SENTINELS)
        )
        self.past_due_fill = float(np.nanmedian(clean_pd.values))

        self.revolving_util_cap = float(
            df["RevolvingUtilizationOfUnsecuredLines"].quantile(0.99)
        )
        self.debt_ratio_cap = float(df["DebtRatio"].quantile(0.99))
        self.fitted = True
        return self

    # -- transform ---------------------------------------------------------
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a DataFrame with exactly FEATURE_ORDER columns."""
        out = df.copy()

        # Income-missing flag must be computed *before* imputation.
        income_missing = (
            out["MonthlyIncome"].isna() | (out["MonthlyIncome"] <= 0)
        ).astype(int)

        # Age: clamp implausible values, then fill blanks with the median.
        out["age"] = out["age"].where((out["age"] >= 18) & (out["age"] <= 100))
        out["age"] = out["age"].fillna(self.age_median).clip(18, 100)

        # Monthly income.
        out["MonthlyIncome"] = out["MonthlyIncome"].where(out["MonthlyIncome"] > 0)
        out["MonthlyIncome"] = out["MonthlyIncome"].fillna(self.income_median)

        # Dependents.
        out["NumberOfDependents"] = (
            out["NumberOfDependents"].fillna(self.dependents_median).round()
        )

        # Past-due columns: replace sentinels then impute.
        for col in PAST_DUE_COLS:
            out[col] = out[col].where(~out[col].isin(_PAST_DUE_SENTINELS))
            out[col] = out[col].fillna(self.past_due_fill)

        # Cap heavy-tailed ratios.
        out["RevolvingUtilizationOfUnsecuredLines"] = out[
            "RevolvingUtilizationOfUnsecuredLines"
        ].clip(upper=self.revolving_util_cap)
        out["DebtRatio"] = out["DebtRatio"].clip(upper=self.debt_ratio_cap)

        # Engineered features.
        out["IncomeMissing"] = income_missing
        out["TotalPastDue"] = out[PAST_DUE_COLS].sum(axis=1)
        out["IncomePerDependent"] = out["MonthlyIncome"] / (
            out["NumberOfDependents"] + 1.0
        )
        out["MonthlyDebtPayment"] = out["DebtRatio"] * out["MonthlyIncome"]

        return out[FEATURE_ORDER].astype(float)

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self.fit(df).transform(df)

    # -- persistence -------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "age_median": self.age_median,
            "income_median": self.income_median,
            "dependents_median": self.dependents_median,
            "past_due_fill": self.past_due_fill,
            "revolving_util_cap": self.revolving_util_cap,
            "debt_ratio_cap": self.debt_ratio_cap,
            "fitted": self.fitted,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "CreditPreprocessor":
        return cls(**data)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=2)

    @classmethod
    def load(cls, path: str) -> "CreditPreprocessor":
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))


def load_raw(csv_path: str) -> pd.DataFrame:
    """Load the Kaggle CSV, dropping its unnamed index column if present."""
    df = pd.read_csv(csv_path)
    if df.columns[0].lower().startswith("unnamed"):
        df = df.drop(columns=df.columns[0])
    return df
