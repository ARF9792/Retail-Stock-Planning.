import numpy as np
import pandas as pd

from src.data import add_leakage_safe_features, assign_time_splits


def synthetic_panel(days=80):
    dates = pd.date_range("2025-01-01", periods=days, freq="D")
    return pd.DataFrame(
        {
            "series_id": ["s1"] * days,
            "date": dates,
            "sales": np.arange(days, dtype="float32"),
            "onpromotion": np.zeros(days, dtype="float32"),
            "oil_price": np.arange(days, dtype="float32") + 100,
            "holiday": ["None"] * days,
            "store_nbr": np.ones(days, dtype="float32"),
            "family": ["A"] * days,
            "city": ["X"] * days,
            "state": ["Y"] * days,
            "store_type": ["C"] * days,
            "cluster": np.ones(days, dtype="float32"),
        }
    )


def test_lag_14_obeys_cutoff():
    featured = add_leakage_safe_features(synthetic_panel())
    row = featured.iloc[0]
    day_index = (row["date"] - pd.Timestamp("2025-01-01")).days
    assert row["lag_14"] == day_index - 14
    assert row["oil_price_lag14"] == 100 + day_index - 14


def test_rolling_window_ends_at_cutoff():
    featured = add_leakage_safe_features(synthetic_panel())
    row = featured.iloc[0]
    day_index = (row["date"] - pd.Timestamp("2025-01-01")).days
    expected = np.mean(np.arange(day_index - 20, day_index - 13))
    assert np.isclose(row["rolling_mean_7_at_cutoff"], expected)


def test_time_splits_do_not_overlap():
    featured = add_leakage_safe_features(synthetic_panel(days=120))
    split, protocol = assign_time_splits(featured, test_fraction=0.10, validation_fraction=0.20)
    train_max = split.loc[split["split"] == "train", "date"].max()
    validation_min = split.loc[split["split"] == "validation", "date"].min()
    validation_max = split.loc[split["split"] == "validation", "date"].max()
    test_min = split.loc[split["split"] == "test", "date"].min()
    assert train_max < validation_min <= validation_max < test_min
    assert protocol["series_excluded"] == 0
