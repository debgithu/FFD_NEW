# Financial Fraud Detection System

A hybrid machine-learning pipeline for real-time financial fraud detection,
combining a supervised gradient-boosted classifier, an unsupervised anomaly
signal, lightweight relational features, hybrid imbalance handling, and
SHAP-based explainability — served through a FastAPI + Docker stack.

This code implements the methodology described in the project's report
(Literature Review & Methodology chapters).

## Pipeline stages

1. **Load** (`src/data/load_data.py`) — reads the raw transactions CSV, or
   generates a synthetic demo dataset if none is present yet.
2. **Feature engineering** (`src/features/build_features.py`) — time-based,
   behavioural, and lightweight relational features.
3. **Preprocess** (`src/data/preprocess.py`) — missing-value handling,
   RobustScaler, stratified train/test split.
4. **Imbalance handling + training** (`src/models/train.py`) — SMOTE/ADASYN
   resampling, an Isolation Forest anomaly-score feature, and four trained
   models (Logistic Regression, Random Forest, XGBoost, and the anomaly
   detector feeding into XGBoost).
5. **Evaluation** (`src/models/evaluate.py`) — Precision/Recall/F1/AUC-PR and
   a cost-sensitive score (missed fraud weighted more heavily than a
   wrongly-blocked legitimate transaction).
6. **Explainability** (`src/models/explain.py`) — global SHAP feature
   importance for the report, and per-transaction "top reasons" for the API.

## Quickstart

```bash
python -m venv venv && source venv/bin/activate      # optional but recommended
pip install -r requirements.txt

# Run the full pipeline (auto-generates a synthetic dataset for a first run)
python pipeline.py

# Serve the trained model
uvicorn api.main:app --reload
# then open http://localhost:8000/docs
```

## Using a real dataset

Download the ULB Credit Card Fraud dataset (or PaySim / IEEE-CIS) and place
it at `data/raw/transactions.csv`, matching the `Time, V1..V28, Amount,
Class` schema (or update the column names in `src/config.py`). Delete any
previously generated synthetic file first, then re-run `python pipeline.py`.

## Docker

```bash
docker-compose -f docker/docker-compose.yml up --build
```

## Tests

```bash
pytest tests/
```

## Project structure

```
financial-fraud-detection/
├── data/
│   ├── raw/                  # original dataset (gitignored)
│   └── processed/            # optional cache for engineered features
├── src/
│   ├── config.py             # paths, constants, hyperparameters
│   ├── data/
│   │   ├── load_data.py
│   │   └── preprocess.py
│   ├── features/
│   │   └── build_features.py
│   └── models/
│       ├── train.py
│       ├── evaluate.py
│       ├── explain.py
│       └── predict.py
├── api/
│   ├── main.py                # FastAPI app: /predict, /health, /metrics
│   └── schemas.py
├── models/                    # trained artefacts (created by pipeline.py)
├── docker/
│   ├── Dockerfile.api
│   └── docker-compose.yml
├── tests/
│   └── test_pipeline.py
├── pipeline.py                 # end-to-end runner
└── requirements.txt
```

## Notes for the report / viva

- The synthetic data generator in `load_data.py` is only for smoke-testing
  the pipeline before the real dataset is downloaded — results from it are
  not meaningful and should never be quoted in the report.
- `RESAMPLING_STRATEGY` and `SMOTE_SAMPLING_RATIO` in `config.py` are the
  first things to tune once real data is loaded — see the report's
  discussion of imbalance handling for the reasoning behind the default
  10% ratio rather than fully balancing the classes.
- The `/predict` response schema matches the one drafted in the project
  roadmap (`fraud_probability`, `is_fraud`, `risk_level`, `top_reasons`).
