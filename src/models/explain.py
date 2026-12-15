"""
Stage 5a — Explainability.

SHAP is treated as a core pipeline stage, not an optional add-on:
  - global_feature_importance() -> for the report (Chapter 7 results / figures)
  - explain_prediction()        -> per-transaction "top reasons", for the API
"""
import numpy as np
import pandas as pd
import shap


def global_feature_importance(model, X_sample: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
    """Mean absolute SHAP value per feature, across a sample of rows (for speed)."""
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    importance = np.abs(shap_values).mean(axis=0)
    result = (
        pd.DataFrame({"feature": X_sample.columns, "mean_abs_shap": importance})
        .sort_values("mean_abs_shap", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    return result


def explain_prediction(model, X_row: pd.DataFrame, top_n: int = 3) -> list:
    """
    Return the top_n features driving this single prediction, as a list of
    {"feature": ..., "shap_value": ..., "direction": "increases"/"decreases"}.
    X_row must be a single-row DataFrame with the model's exact feature columns.
    """
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_row)[0]

    order = np.argsort(-np.abs(shap_values))[:top_n]
    reasons = []
    for idx in order:
        reasons.append({
            "feature": X_row.columns[idx],
            "shap_value": float(shap_values[idx]),
            "direction": "increases_fraud_risk" if shap_values[idx] > 0 else "decreases_fraud_risk",
        })
    return reasons
