"""
Stage 2 — Feature engineering.

This is the differentiator stage described in the project's methodology:
time-based features, behavioural/aggregate features, and lightweight
relational features that approximate a graph signal without training an
actual graph neural network.

All functions are written to degrade gracefully when optional columns
(e.g. a user/card id) aren't present in a given dataset, so the same code
works on the ULB dataset (no id column) and on richer datasets like
IEEE-CIS or PaySim that do have one.
"""
import numpy as np
import pandas as pd

from src import config


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Hour-of-day / day-of-week / weekend flag derived from a seconds-elapsed Time column."""
    if config.TIME_COL not in df.columns:
        return df
    df = df.copy()
    seconds_in_day = 24 * 3600
    df["hour_of_day"] = (df[config.TIME_COL] % seconds_in_day) // 3600
    df["day_index"] = (df[config.TIME_COL] // seconds_in_day).astype(int)
    df["is_weekend"] = (df["day_index"] % 7 >= 5).astype(int)
    return df


def add_amount_features(df: pd.DataFrame) -> pd.DataFrame:
    """Log-transform of amount, and — if a user id is available — deviation from
    that user's historical average spend."""
    if config.AMOUNT_COL not in df.columns:
        return df
    df = df.copy()
    df["amount_log"] = np.log1p(df[config.AMOUNT_COL])

    if config.ID_COL in df.columns:
        user_avg = df.groupby(config.ID_COL)[config.AMOUNT_COL].transform("mean")
        user_std = df.groupby(config.ID_COL)[config.AMOUNT_COL].transform("std").replace(0, 1)
        df["amount_deviation"] = (df[config.AMOUNT_COL] - user_avg) / user_std
        df["amount_deviation"] = df["amount_deviation"].fillna(0)
    return df


def add_velocity_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Behavioural/velocity features: transaction count and time-since-previous
    transaction per user, within the dataset's time ordering.
    Requires config.ID_COL and config.TIME_COL to be present.
    """
    if config.ID_COL not in df.columns or config.TIME_COL not in df.columns:
        return df
    df = df.copy()
    df = df.sort_values(config.TIME_COL)

    df["time_since_prev_txn"] = (
        df.groupby(config.ID_COL)[config.TIME_COL].diff().fillna(-1)
    )
    # rolling count of transactions by the same user in a trailing 1-hour window
    df["txn_count_1h"] = (
        df.groupby(config.ID_COL)[config.TIME_COL]
        .transform(lambda s: s.rolling(window=5, min_periods=1).count())
    )
    return df.sort_index()


def add_relational_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Lightweight relational / graph-style features — a lower-cost stand-in for
    a trained GNN. If a merchant/device column exists, count how many other
    accounts transacted with the same merchant/device within the dataset —
    a simple proxy for "shared node" fraud rings.
    Silently skipped if no relational column exists in the current dataset.
    """
    df = df.copy()
    relational_cols = [c for c in ["merchant_id", "device_id"] if c in df.columns]
    for col in relational_cols:
        counts = df.groupby(col)[col].transform("count")
        df[f"{col}_shared_count"] = counts
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full feature-engineering stage in order."""
    df = add_time_features(df)
    df = add_amount_features(df)
    df = add_velocity_features(df)
    df = add_relational_features(df)
    return df
