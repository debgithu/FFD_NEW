"""
Central configuration: paths, constants, hyperparameters.
Keeping every tunable in one place makes the pipeline easy to re-run
with a different dataset (ULB / PaySim / IEEE-CIS) without touching
the logic in the other modules.
"""
from pathlib import Path

# ---- Paths -----------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"

RAW_DATA_FILE = DATA_RAW_DIR / "transactions.csv"
MODEL_FILE = MODELS_DIR / "best_model.pkl"
ANOMALY_MODEL_FILE = MODELS_DIR / "anomaly_model.pkl"
SCALER_FILE = MODELS_DIR / "scaler.pkl"
FEATURE_LIST_FILE = MODELS_DIR / "feature_list.json"

# ---- Data schema -------------------------------------------------------------
# Expected raw columns. The ULB Credit Card dataset ships as:
# Time, V1..V28 (PCA-anonymised features), Amount, Class (1 = fraud)
TARGET_COL = "Class"
AMOUNT_COL = "Amount"
TIME_COL = "Time"          # seconds elapsed since the first transaction in the dataset
ID_COL = "user_id"         # optional; used for behavioural/relational features if present

# ---- Train/test split --------------------------------------------------------
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ---- Class imbalance handling -------------------------------------------------
RESAMPLING_STRATEGY = "smote"      # one of: "smote", "adasyn", "none"
SMOTE_SAMPLING_RATIO = 0.10        # bring minority class up to 10% of majority (not full 1:1 —
                                   # avoids over-synthesizing an already rare, noisy class)

# ---- Model hyperparameters ----------------------------------------------------
XGB_PARAMS = dict(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.08,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="aucpr",
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

ISOLATION_FOREST_PARAMS = dict(
    n_estimators=200,
    contamination=0.01,   # rough prior on fraud rate; tune per-dataset
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

# ---- Risk thresholds (used by the API to map probability -> risk band) -------
RISK_THRESHOLDS = {
    "HIGH": 0.75,
    "MEDIUM": 0.35,
    # anything below MEDIUM -> "LOW"
}

# ---- Cost-sensitive evaluation -------------------------------------------------
# Relative cost of a missed fraud (false negative) vs. a wrongly blocked
# legitimate transaction (false positive). Tune to your report's assumptions.
COST_FALSE_NEGATIVE = 25
COST_FALSE_POSITIVE = 1
