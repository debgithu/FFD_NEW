"""
Stage 4 — Evaluation.

Reports Precision, Recall, F1, AUC-PR (not plain accuracy, which is
misleading at <1% fraud rates) plus a cost-sensitive score that weighs a
missed fraud more heavily than a wrongly blocked legitimate transaction.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src import config


def cost_sensitive_score(y_true, y_pred) -> float:
    """Lower is better. Total business cost of a model's predictions."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return fn * config.COST_FALSE_NEGATIVE + fp * config.COST_FALSE_POSITIVE


def evaluate_model(model, X_test, y_test, model_name: str = "model") -> dict:
    """Compute the full metric set for one trained model."""
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= 0.5).astype(int)

    metrics = {
        "model": model_name,
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "auc_pr": average_precision_score(y_test, y_proba),
        "auc_roc": roc_auc_score(y_test, y_proba),
        "cost_score": cost_sensitive_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }
    return metrics


def evaluate_all(models: dict, X_test, y_test) -> pd.DataFrame:
    """Evaluate every trained model and return a comparison table."""
    rows = [evaluate_model(m, X_test, y_test, name) for name, m in models.items()]
    df = pd.DataFrame(rows).drop(columns=["confusion_matrix"])
    return df.sort_values("auc_pr", ascending=False).reset_index(drop=True)


if __name__ == "__main__":
    print(
        "Run this via pipeline.py — it needs trained models and a held-out "
        "test set produced by the earlier pipeline stages."
    )
