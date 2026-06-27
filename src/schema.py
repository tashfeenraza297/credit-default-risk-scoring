"""Pydantic request/response models for the scoring API.

The API accepts friendly snake_case field names from the applicant and maps
them to the original Kaggle column names used by the preprocessor.
"""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field

import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent))
from data import (  # noqa: E402
    ORIGINAL_FEATURES,
)


class ApplicantData(BaseModel):
    """Raw applicant features as a lender would collect them."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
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
        }
    )

    revolving_utilization: float = Field(
        ..., ge=0, description="Total balance on credit cards / credit limits"
    )
    age: int = Field(..., ge=18, le=110, description="Age in years")
    num_30_59_days_past_due: int = Field(
        ..., ge=0, description="# times 30-59 days past due in last 2 years"
    )
    debt_ratio: float = Field(
        ..., ge=0, description="Monthly debt payments / monthly income"
    )
    monthly_income: Optional[float] = Field(
        None, ge=0, description="Monthly income (leave null if unknown)"
    )
    num_open_credit_lines: int = Field(
        ..., ge=0, description="# open loans and lines of credit"
    )
    num_90_days_late: int = Field(
        ..., ge=0, description="# times 90+ days late"
    )
    num_real_estate_loans: int = Field(
        ..., ge=0, description="# real-estate loans or lines"
    )
    num_60_89_days_past_due: int = Field(
        ..., ge=0, description="# times 60-89 days past due in last 2 years"
    )
    num_dependents: Optional[int] = Field(
        None, ge=0, description="# dependents (leave null if unknown)"
    )

    def to_original_row(self) -> dict:
        """Map to a single-row dict keyed by the original Kaggle column names."""
        mapping = {
            "RevolvingUtilizationOfUnsecuredLines": self.revolving_utilization,
            "age": self.age,
            "NumberOfTime30-59DaysPastDueNotWorse": self.num_30_59_days_past_due,
            "DebtRatio": self.debt_ratio,
            "MonthlyIncome": self.monthly_income,
            "NumberOfOpenCreditLinesAndLoans": self.num_open_credit_lines,
            "NumberOfTimes90DaysLate": self.num_90_days_late,
            "NumberRealEstateLoansOrLines": self.num_real_estate_loans,
            "NumberOfTime60-89DaysPastDueNotWorse": self.num_60_89_days_past_due,
            "NumberOfDependents": self.num_dependents,
        }
        return {col: mapping[col] for col in ORIGINAL_FEATURES}


class FactorContribution(BaseModel):
    feature: str = Field(..., description="Internal feature name")
    label: str = Field(..., description="Human-readable feature label")
    value: float = Field(..., description="Feature value used by the model")
    shap_value: float = Field(
        ..., description="Signed contribution to log-odds; + pushes risk up"
    )
    direction: str = Field(..., description="'increases' or 'decreases' risk")


class PredictionResponse(BaseModel):
    default_probability: float = Field(..., description="P(default) in [0, 1]")
    risk_band: str = Field(..., description="Low / Medium / High")
    threshold: float = Field(..., description="Decision threshold for 'will default'")
    prediction: int = Field(..., description="1 if probability >= threshold else 0")
    base_value: float = Field(..., description="SHAP base (expected) log-odds")
    top_factors: List[FactorContribution] = Field(
        ..., description="Largest-magnitude contributors for this applicant"
    )


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_trained_at: Optional[str] = None
    test_auc_roc: Optional[float] = None
