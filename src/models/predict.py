"""
Stage 5b — Prediction helper.

Loads the trained XGBoost model, anomaly model, scaler and feature list,
and exposes a single `predict_transaction()` function that the FastAPI
layer calls. Keeping this logic out of api/main.py means the same
function can be unit-tested without spinning up the web server.
"""
import json

import joblib
import pandas as pd

from src import config
from src.features.build_features import build_features
from src.models.explain import explain_prediction


def _risk_level(probability: float) -> str:
    if probability >= config.RISK_THRESHOLDS["HIGH"]:
        return "HIGH"
    if probability >= config.RISK_THRESHOLDS["MEDIUM"]:
        return "MEDIUM"
    return "LOW"


class FraudPredictor:
    """Loads all artefacts once (at API startup) and serves predictions."""

    def __init__(self):
        self.model = joblib.load(config.MODEL_FILE)
        self.anomaly_model = joblib.load(config.ANOMALY_MODEL_FILE)
        self.scaler = joblib.load(config.SCALER_FILE)
        with open(config.FEATURE_LIST_FILE) as f:
            self.feature_list = json.load(f)

    def _prepare_row(self, raw_transaction: dict) -> pd.DataFrame:
        df = pd.DataFrame([raw_transaction])
        df = build_features(df)

        cols_to_scale = [c for c in [config.AMOUNT_COL, config.TIME_COL] if c in df.columns]
        if cols_to_scale:
            df[cols_to_scale] = self.scaler.transform(df[cols_to_scale])

        # anomaly score feature
        feature_cols_for_iso = [c for c in self.feature_list if c != "anomaly_score" and c in df.columns]
        df["anomaly_score"] = -self.anomaly_model.decision_function(df[feature_cols_for_iso])

        # align to the exact training feature order/columns; fill anything missing with 0
        for col in self.feature_list:
            if col not in df.columns:
                df[col] = 0
        df = df[self.feature_list]
        return df

    def predict(self, raw_transaction: dict) -> dict:
        X_row = self._prepare_row(raw_transaction)
        probability = float(self.model.predict_proba(X_row)[0, 1])
        reasons = explain_prediction(self.model, X_row, top_n=3)

        return {
            "fraud_probability": round(probability, 4),
            "is_fraud": probability >= 0.5,
            "risk_level": _risk_level(probability),
            "top_reasons": [r["feature"] for r in reasons],
            "explanation": reasons,
        }
