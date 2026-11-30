from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    RESULTS_DIR,
    TEST_FRACTION,
    VALIDATION_FRACTION_OF_DEVELOPMENT,
)


SEQUENCE_COLUMNS = ["timestamp", "sales", "onpromotion", "oil_price", "holiday"]


def load_nested_dataset(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. See README.md for the download command."
        )
    return pd.read_parquet(path)


def to_long_panel(nested: pd.DataFrame) -> pd.DataFrame:
    """Convert one nested row per series into one row per series-date."""
    panel = nested.rename(columns={"id": "series_id", "type": "store_type"}).copy()
    panel = panel.explode(SEQUENCE_COLUMNS, ignore_index=True)
    panel["date"] = pd.to_datetime(panel.pop("timestamp"))
    for column in ["sales", "onpromotion", "oil_price", "store_nbr", "cluster"]:
        panel[column] = pd.to_numeric(panel[column], errors="coerce").astype("float32")
    panel["holiday"] = panel["holiday"].fillna("None").astype(str)
    panel = panel.sort_values(["series_id", "date"], kind="stable").reset_index(drop=True)
    return panel


def add_leakage_safe_features(panel: pd.DataFrame) -> pd.DataFrame:
    """Create features available at the end of day t-14.

    Current-day calendar, holiday, and planned promotion fields are treated as
    known in advance. Sales and oil price are only used at lag 14 or older.
    """
    df = panel.copy()
    sales_group = df.groupby("series_id", sort=False)["sales"]
    oil_group = df.groupby("series_id", sort=False)["oil_price"]

    for lag in (14, 21, 28, 35, 42):
        df[f"lag_{lag}"] = sales_group.shift(lag).astype("float32")

    cutoff_sales = sales_group.shift(14)
    grouped_cutoff = cutoff_sales.groupby(df["series_id"], sort=False)
    df["rolling_mean_7_at_cutoff"] = (
        grouped_cutoff.rolling(7).mean().reset_index(level=0, drop=True).astype("float32")
    )
    df["rolling_std_7_at_cutoff"] = (
        grouped_cutoff.rolling(7).std().reset_index(level=0, drop=True).astype("float32")
    )
    df["rolling_mean_28_at_cutoff"] = (
        grouped_cutoff.rolling(28).mean().reset_index(level=0, drop=True).astype("float32")
    )
    df["oil_price_lag14"] = oil_group.shift(14).astype("float32")

    df["day_of_week"] = df["date"].dt.dayofweek.astype("int8")
    df["month"] = df["date"].dt.month.astype("int8")
    df["day_of_month"] = df["date"].dt.day.astype("int8")
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype("int16")
    df["is_weekend"] = (df["day_of_week"] >= 5).astype("int8")

    df = df.dropna(subset=["sales", "lag_42", "rolling_mean_28_at_cutoff"])
    return df.reset_index(drop=True)


def assign_time_splits(
    df: pd.DataFrame,
    test_fraction: float = TEST_FRACTION,
    validation_fraction: float = VALIDATION_FRACTION_OF_DEVELOPMENT,
    timeline_dates: np.ndarray | None = None,
) -> tuple[pd.DataFrame, dict]:
    # The brief defines D from the original dataset timeline. Feature warm-up rows
    # must not shorten D or move the final 10% test boundary.
    dates = (
        np.sort(np.asarray(timeline_dates))
        if timeline_dates is not None
        else np.sort(df["date"].drop_duplicates().to_numpy())
    )
    n_days = len(dates)
    n_test = int(round(test_fraction * n_days))
    n_test = max(1, n_test)
    test_start = pd.Timestamp(dates[-n_test])

    development_dates = dates[:-n_test]
    n_validation = max(1, int(round(validation_fraction * len(development_dates))))
    validation_start = pd.Timestamp(development_dates[-n_validation])

    result = df.copy()
    result["split"] = "train"
    result.loc[result["date"] >= validation_start, "split"] = "validation"
    result.loc[result["date"] >= test_start, "split"] = "test"

    series_with_development = set(
        result.loc[result["date"] < test_start, "series_id"].dropna().unique()
    )
    all_series = set(result["series_id"].dropna().unique())
    excluded = sorted(all_series - series_with_development)
    result = result[result["series_id"].isin(series_with_development)].reset_index(drop=True)

    protocol = {
        "total_timeline_days": int(n_days),
        "test_days": int(n_test),
        "test_start": str(test_start.date()),
        "test_end": str(pd.Timestamp(dates[-1]).date()),
        "validation_days": int(n_validation),
        "validation_start": str(validation_start.date()),
        "series_total": int(len(all_series)),
        "series_evaluated": int(len(series_with_development)),
        "series_excluded": int(len(excluded)),
        "excluded_series_ids": excluded,
    }
    return result, protocol


def build_or_load_modeling_table(
    force_rebuild: bool = False,
    raw_path: Path = RAW_DATA_PATH,
    processed_path: Path = PROCESSED_DATA_PATH,
) -> tuple[pd.DataFrame, dict]:
    protocol_path = RESULTS_DIR / "holdout_protocol.json"
    if processed_path.exists() and protocol_path.exists() and not force_rebuild:
        return pd.read_parquet(processed_path), json.loads(protocol_path.read_text())

    nested = load_nested_dataset(raw_path)
    panel = to_long_panel(nested)
    original_timeline_dates = panel["date"].drop_duplicates().to_numpy()
    featured = add_leakage_safe_features(panel)
    modeling_table, protocol = assign_time_splits(
        featured, timeline_dates=original_timeline_dates
    )

    processed_path.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    modeling_table.to_parquet(processed_path, index=False, compression="zstd")
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
    return modeling_table, protocol
