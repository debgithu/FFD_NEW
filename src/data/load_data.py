"""
Stage 1a — Data loading.

Reads the raw transactions CSV. Works as-is with the ULB Credit Card
dataset's column layout (Time, V1..V28, Amount, Class); point RAW_DATA_FILE
at a PaySim or IEEE-CIS export later and adjust `config.py`'s column
names — the rest of the pipeline does not hard-code column names beyond
what's in config.py.
"""
import pandas as pd
from src import config


def load_raw_data(path=None) -> pd.DataFrame:
    """Load the raw transactions CSV into a DataFrame."""
    path = path or config.RAW_DATA_FILE
    df = pd.read_csv(path)
    return df


def generate_synthetic_demo_data(n_rows: int = 20000, fraud_rate: float = 0.006,
                                  seed: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic dataset that mimics the ULB Credit Card schema,
    for developing and testing the pipeline before the real dataset is
    downloaded, or for a quick offline demo.

    NOT a substitute for training on real data — use only for smoke-testing
    the pipeline end to end.
    """
    import numpy as np
    rng = np.random.default_rng(seed)

    n_fraud = int(n_rows * fraud_rate)
    n_legit = n_rows - n_fraud

    def make_block(n, fraud: bool):
        # Fraudulent transactions get shifted PCA features and higher amounts
        # so the synthetic data is learnable end-to-end.
        shift = 1.5 if fraud else 0.0
        v_features = rng.normal(loc=shift, scale=1.0, size=(n, 28))
        amount = rng.gamma(shape=2.0, scale=120 if fraud else 60, size=n)
        time = rng.uniform(0, 172792, size=n)  # ~2 days, matching ULB's Time range
        label = np.ones(n, dtype=int) if fraud else np.zeros(n, dtype=int)
        return v_features, amount, time, label

    v_f, amt_f, t_f, y_f = make_block(n_fraud, fraud=True)
    v_l, amt_l, t_l, y_l = make_block(n_legit, fraud=False)

    v_all = np.vstack([v_f, v_l])
    amt_all = np.concatenate([amt_f, amt_l])
    t_all = np.concatenate([t_f, t_l])
    y_all = np.concatenate([y_f, y_l])

    cols = {f"V{i+1}": v_all[:, i] for i in range(28)}
    df = pd.DataFrame(cols)
    df[config.AMOUNT_COL] = amt_all
    df[config.TIME_COL] = t_all
    df[config.TARGET_COL] = y_all

    # shuffle rows
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


if __name__ == "__main__":
    # Quick smoke test: generate synthetic data and save it as the raw file
    # so the rest of the pipeline has something to run against.
    config.DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_synthetic_demo_data()
    df.to_csv(config.RAW_DATA_FILE, index=False)
    print(f"Synthetic demo dataset written to {config.RAW_DATA_FILE} "
          f"({len(df)} rows, {df[config.TARGET_COL].mean():.4%} fraud rate)")
