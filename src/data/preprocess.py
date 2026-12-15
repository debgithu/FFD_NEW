"""
Stage 1b — Preprocessing.

Missing-value handling, scaling, and the stratified train/test split.
RobustScaler is used (not StandardScaler) because transaction amounts in
fraud data are heavily skewed with extreme outliers.
"""
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from src import config


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute numeric NaNs with the column median; drop rows with a missing label."""
    df = df.dropna(subset=[config.TARGET_COL]).copy()
    numeric_cols = df.select_dtypes(include="number").columns.drop(
        config.TARGET_COL, errors="ignore"
    )
    df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
    return df


def scale_features(df: pd.DataFrame, fit: bool, scaler_path=None) -> pd.DataFrame:
    """
    Scale the Amount (and Time) columns with RobustScaler.
    The PCA-derived V1..V28 columns from the ULB dataset are already
    roughly standardised, so only Amount/Time are rescaled here — adjust
    `cols_to_scale` if your dataset's raw features aren't pre-transformed.
    """
    scaler_path = scaler_path or config.SCALER_FILE
    cols_to_scale = [c for c in [config.AMOUNT_COL, config.TIME_COL] if c in df.columns]

    if fit:
        scaler = RobustScaler()
        df[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
        config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(scaler, scaler_path)
    else:
        scaler = joblib.load(scaler_path)
        df[cols_to_scale] = scaler.transform(df[cols_to_scale])

    return df


def stratified_split(df: pd.DataFrame):
    """Stratified train/test split on the fraud label to preserve the fraud ratio."""
    X = df.drop(columns=[config.TARGET_COL])
    y = df[config.TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )
    return X_train, X_test, y_train, y_test


def run_preprocessing(df: pd.DataFrame):
    """Full preprocessing stage: clean -> split -> scale (fit on train only)."""
    df = handle_missing_values(df)
    X_train, X_test, y_train, y_test = stratified_split(df)

    # Fit the scaler on train only, to avoid leaking test-set statistics.
    X_train = scale_features(X_train, fit=True)
    X_test = scale_features(X_test, fit=False)

    return X_train, X_test, y_train, y_test
