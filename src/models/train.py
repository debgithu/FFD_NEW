"""
Stage 3 — Imbalance handling + model training.

Trains:
  1. An Isolation Forest on legitimate transactions only (unsupervised
     anomaly signal), whose anomaly score is fed back in as an extra
     feature for the supervised model.
  2. A supervised XGBoost classifier on SMOTE/ADASYN-resampled,
     class-weighted training data.

Also trains Logistic Regression and Random Forest baselines so the final
model choice has a clear, reportable justification.
"""
import json

import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src import config


def add_anomaly_score(X_train: pd.DataFrame, X_test: pd.DataFrame, y_train: pd.Series):
    """
    Fit an Isolation Forest on legitimate (y==0) training rows only, then
    add its anomaly score as a feature to both train and test sets.
    """
    legit_mask = (y_train == 0)
    iso = IsolationForest(**config.ISOLATION_FOREST_PARAMS)
    iso.fit(X_train.loc[legit_mask])

    # decision_function: higher = more normal, lower/negative = more anomalous.
    # We flip the sign so higher = more suspicious, which is more intuitive
    # as a model input and in SHAP explanations.
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train["anomaly_score"] = -iso.decision_function(X_train.drop(columns=["anomaly_score"], errors="ignore"))
    X_test["anomaly_score"] = -iso.decision_function(X_test.drop(columns=["anomaly_score"], errors="ignore"))

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(iso, config.ANOMALY_MODEL_FILE)
    return X_train, X_test, iso


def resample_training_data(X_train: pd.DataFrame, y_train: pd.Series):
    """Apply SMOTE/ADASYN oversampling to the training set only (never the test set)."""
    strategy = config.RESAMPLING_STRATEGY
    if strategy == "none":
        return X_train, y_train

    sampling_strategy = config.SMOTE_SAMPLING_RATIO
    if strategy == "smote":
        sampler = SMOTE(sampling_strategy=sampling_strategy, random_state=config.RANDOM_STATE)
    elif strategy == "adasyn":
        sampler = ADASYN(sampling_strategy=sampling_strategy, random_state=config.RANDOM_STATE)
    else:
        raise ValueError(f"Unknown RESAMPLING_STRATEGY: {strategy}")

    X_res, y_res = sampler.fit_resample(X_train, y_train)
    return X_res, y_res


def train_baselines(X_train, y_train):
    """Train the interpretable baselines used for comparison in the report."""
    log_reg = LogisticRegression(max_iter=1000, class_weight="balanced")
    log_reg.fit(X_train, y_train)

    rf = RandomForestClassifier(
        n_estimators=200, class_weight="balanced",
        random_state=config.RANDOM_STATE, n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    return {"logistic_regression": log_reg, "random_forest": rf}


def train_xgboost(X_train, y_train):
    """Train the primary XGBoost classifier with a scale_pos_weight adjustment
    on top of the already-resampled data, for an extra imbalance safety margin."""
    fraud_ratio = y_train.mean()
    scale_pos_weight = max(1.0, (1 - fraud_ratio) / max(fraud_ratio, 1e-6) * 0.3)

    model = XGBClassifier(**config.XGB_PARAMS, scale_pos_weight=scale_pos_weight)
    model.fit(X_train, y_train)
    return model


def run_training(X_train, X_test, y_train, y_test):
    """Full training stage: anomaly feature -> resampling -> baselines + XGBoost."""
    X_train, X_test, iso_model = add_anomaly_score(X_train, X_test, y_train)

    X_train_res, y_train_res = resample_training_data(X_train, y_train)

    baselines = train_baselines(X_train_res, y_train_res)
    xgb_model = train_xgboost(X_train_res, y_train_res)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(xgb_model, config.MODEL_FILE)
    with open(config.FEATURE_LIST_FILE, "w") as f:
        json.dump(list(X_train.columns), f, indent=2)

    models = {**baselines, "xgboost": xgb_model}
    return models, X_train, X_test, y_train, y_test
