"""
FastAPI serving layer — /predict, /health, /metrics, matching the roadmap's
API design. Run with:

    uvicorn api.main:app --reload --port 8000

Then open http://localhost:8000/docs for interactive Swagger docs.
"""
from fastapi import FastAPI, HTTPException

from api.schemas import HealthResponse, PredictionResponse, TransactionRequest
from src.models.predict import FraudPredictor

app = FastAPI(
    title="Financial Fraud Detection API",
    description="Real-time fraud scoring with SHAP-based explanations.",
    version="1.0.0",
)

_predictor = None
_recent_predictions = []  # in-memory ring buffer backing /metrics; swap for a DB in production


def get_predictor() -> FraudPredictor:
    global _predictor
    if _predictor is None:
        _predictor = FraudPredictor()
    return _predictor


@app.get("/health", response_model=HealthResponse)
def health():
    try:
        get_predictor()
        return {"status": "ok", "model_loaded": True}
    except FileNotFoundError:
        return {"status": "degraded", "model_loaded": False}


@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: TransactionRequest):
    try:
        predictor = get_predictor()
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Model artefacts not found. Run `python pipeline.py` to train first.",
        )

    result = predictor.predict(transaction.dict())
    _recent_predictions.append(result)
    if len(_recent_predictions) > 1000:
        _recent_predictions.pop(0)

    return result


@app.get("/metrics")
def metrics():
    """Rolling performance snapshot for the dashboard (based on recent
    predictions' fraud-probability distribution, not ground-truth labels —
    real labelled feedback should be logged separately as it arrives)."""
    if not _recent_predictions:
        return {"predictions_served": 0}

    flagged = [p for p in _recent_predictions if p["is_fraud"]]
    return {
        "predictions_served": len(_recent_predictions),
        "flagged_as_fraud": len(flagged),
        "flag_rate": round(len(flagged) / len(_recent_predictions), 4),
    }
