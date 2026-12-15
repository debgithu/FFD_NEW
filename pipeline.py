"""
End-to-end pipeline runner.

    python pipeline.py                 # generates synthetic demo data if
                                        # data/raw/transactions.csv is missing,
                                        # then runs the full 5-stage pipeline

Stages: load -> preprocess -> feature engineering -> imbalance handling +
train -> evaluate -> explain. Prints a model comparison table and saves the
trained artefacts to models/, ready for api/main.py to serve.
"""
import pandas as pd

from src import config
from src.data.load_data import generate_synthetic_demo_data, load_raw_data
from src.data.preprocess import run_preprocessing
from src.features.build_features import build_features
from src.models.evaluate import evaluate_all
from src.models.explain import global_feature_importance
from src.models.train import run_training


def main():
    # ---- Stage 1: Load -----------------------------------------------------
    if not config.RAW_DATA_FILE.exists():
        print("No raw dataset found — generating a synthetic demo dataset "
              "for a pipeline smoke test. Replace data/raw/transactions.csv "
              "with the ULB / PaySim / IEEE-CIS export for real training.")
        config.DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
        df = generate_synthetic_demo_data()
        df.to_csv(config.RAW_DATA_FILE, index=False)
    else:
        df = load_raw_data()

    print(f"Loaded {len(df)} rows, fraud rate = {df[config.TARGET_COL].mean():.4%}")

    # ---- Stage 2: Feature engineering (before the split, since features
    #      here are per-row and don't leak label information) -------------
    df = build_features(df)

    # ---- Stage 3: Preprocessing (split + scale) ----------------------------
    X_train, X_test, y_train, y_test = run_preprocessing(df)
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")

    # ---- Stage 4: Imbalance handling + training -----------------------------
    models, X_train, X_test, y_train, y_test = run_training(X_train, X_test, y_train, y_test)
    print(f"Trained models: {list(models.keys())}")

    # ---- Stage 5: Evaluation -------------------------------------------------
    results = evaluate_all(models, X_test, y_test)
    pd.set_option("display.width", 120)
    print("\n=== Model comparison (sorted by AUC-PR) ===")
    print(results.to_string(index=False))

    # ---- Stage 6: Explainability ---------------------------------------------
    best_model = models["xgboost"]
    sample = X_test.sample(min(500, len(X_test)), random_state=config.RANDOM_STATE)
    importance = global_feature_importance(best_model, sample)
    print("\n=== Top global SHAP feature importances (XGBoost) ===")
    print(importance.to_string(index=False))

    print(f"\nArtefacts saved to {config.MODELS_DIR} — start the API with:\n"
          f"  uvicorn api.main:app --reload")


if __name__ == "__main__":
    main()
