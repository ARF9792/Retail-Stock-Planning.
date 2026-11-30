from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "favorita_stores_1D.parquet"
PROCESSED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "modeling_table.parquet"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
RESULTS_DIR = ARTIFACTS_DIR / "results"
PLOTS_DIR = ARTIFACTS_DIR / "plots"

RANDOM_STATE = 42
TEST_FRACTION = 0.10
VALIDATION_FRACTION_OF_DEVELOPMENT = 0.15
DEFAULT_MAX_TRAIN_ROWS = 150_000

UNDERSTOCK_COST = 2.0
OVERSTOCK_COST = 1.0

CATEGORICAL_FEATURES = [
    "series_id",
    "family",
    "city",
    "state",
    "store_type",
    "holiday",
]

NUMERIC_FEATURES = [
    "store_nbr",
    "cluster",
    "onpromotion",
    "oil_price_lag14",
    "day_of_week",
    "month",
    "day_of_month",
    "week_of_year",
    "is_weekend",
    "lag_14",
    "lag_21",
    "lag_28",
    "lag_35",
    "lag_42",
    "rolling_mean_7_at_cutoff",
    "rolling_std_7_at_cutoff",
    "rolling_mean_28_at_cutoff",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

MODEL_ORDER = [
    "Decision Tree",
    "Random Forest",
    "AdaBoost",
    "Gradient Boosting",
    "XGBoost",
    "PCA + Random Forest",
]


def ensure_directories() -> None:
    for path in (MODELS_DIR, RESULTS_DIR, PLOTS_DIR, PROCESSED_DATA_PATH.parent):
        path.mkdir(parents=True, exist_ok=True)
