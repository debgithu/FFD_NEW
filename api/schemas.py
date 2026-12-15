from typing import List, Optional

from pydantic import BaseModel, Field


class TransactionRequest(BaseModel):
    """
    Matches the ULB-style schema (V1..V28, Amount, Time) by default.
    Extra fields (user_id, merchant_id, device_id) are accepted and used
    by the feature-engineering stage if your dataset provides them —
    Pydantic's `extra = "allow"` lets the same endpoint work whether
    those optional relational columns are present or not.
    """
    Amount: float = Field(..., example=4523.10)
    Time: float = Field(..., example=54321)

    class Config:
        extra = "allow"


class PredictionReason(BaseModel):
    feature: str
    shap_value: float
    direction: str


class PredictionResponse(BaseModel):
    fraud_probability: float
    is_fraud: bool
    risk_level: str
    top_reasons: List[str]
    explanation: List[PredictionReason]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
