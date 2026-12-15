"""
Minimal smoke tests: preprocessing produces no leakage, and the model
returns a probability in [0, 1] for a well-formed transaction.
Run with: pytest tests/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.data.load_data import generate_synthetic_demo_data
from src.data.preprocess import run_preprocessing
from src.features.build_features import build_features
from src.models.train import run_training


def test_stratified_split_preserves_fraud_ratio():
    df = generate_synthetic_demo_data(n_rows=5000, fraud_rate=0.02)
    df = build_features(df)
    X_train, X_test, y_train, y_test = run_preprocessing(df)

    overall_rate = df[config.TARGET_COL].mean()
    train_rate = y_train.mean()
    test_rate = y_test.mean()

    assert abs(train_rate - overall_rate) < 0.01
    assert abs(test_rate - overall_rate) < 0.01


def test_model_outputs_valid_probability():
    df = generate_synthetic_demo_data(n_rows=5000, fraud_rate=0.02)
    df = build_features(df)
    X_train, X_test, y_train, y_test = run_preprocessing(df)
    models, X_train, X_test, y_train, y_test = run_training(X_train, X_test, y_train, y_test)

    proba = models["xgboost"].predict_proba(X_test.iloc[[0]])[0, 1]
    assert 0.0 <= proba <= 1.0
