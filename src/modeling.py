from __future__ import annotations

import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    AdaBoostRegressor,
    GradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBRegressor

from .config import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    MODEL_ORDER,
    NUMERIC_FEATURES,
    OVERSTOCK_COST,
    RANDOM_STATE,
    UNDERSTOCK_COST,
)
from .metrics import nonnegative, normalized_stocking_cost, row_stocking_cost, wape


def make_preprocessor() -> ColumnTransformer:
    numeric = Pipeline([("imputer", SimpleImputer(strategy="median"))])
    categorical = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric, NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def model_templates() -> dict[str, Pipeline]:
    estimators = {
        "Decision Tree": DecisionTreeRegressor(
            max_depth=14, min_samples_leaf=20, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=60,
            max_depth=16,
            min_samples_leaf=10,
            max_features=0.8,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "AdaBoost": AdaBoostRegressor(
            estimator=DecisionTreeRegressor(
                max_depth=4, min_samples_leaf=20, random_state=RANDOM_STATE
            ),
            n_estimators=80,
            learning_rate=0.05,
            loss="square",
            random_state=RANDOM_STATE,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            min_samples_leaf=20,
            subsample=0.8,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=220,
            learning_rate=0.05,
            max_depth=7,
            min_child_weight=10,
            subsample=0.8,
            colsample_bytree=0.85,
            objective="reg:squarederror",
            tree_method="hist",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }
    pipelines = {
        name: Pipeline([("preprocessor", make_preprocessor()), ("model", estimator)])
        for name, estimator in estimators.items()
    }
    pipelines["PCA + Random Forest"] = Pipeline(
        [
            ("preprocessor", make_preprocessor()),
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=0.95, random_state=RANDOM_STATE)),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=60,
                    max_depth=16,
                    min_samples_leaf=10,
                    max_features=0.8,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    return {name: pipelines[name] for name in MODEL_ORDER}


def sample_training_rows(df: pd.DataFrame, max_rows: int, seed: int = RANDOM_STATE) -> pd.DataFrame:
    if len(df) <= max_rows:
        return df.copy()
    return df.sample(n=max_rows, random_state=seed).sort_values("date", kind="stable")


def evaluate_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    pred = nonnegative(y_pred)
    return {
        "WAPE": wape(y_true, pred),
        "NSC": normalized_stocking_cost(
            y_true, pred, UNDERSTOCK_COST, OVERSTOCK_COST
        ),
        "MAE": float(mean_absolute_error(y_true, pred)),
        "RMSE": float(mean_squared_error(y_true, pred) ** 0.5),
        "R2": float(r2_score(y_true, pred)),
        "Mean Error (Bias)": float(np.mean(pred - y_true)),
    }


def fit_and_predict(
    template: Pipeline,
    training: pd.DataFrame,
    evaluation: pd.DataFrame,
    model_path: Path | None = None,
) -> tuple[Pipeline, np.ndarray, dict[str, float]]:
    model = clone(template)
    start = time.perf_counter()
    model.fit(training[FEATURE_COLUMNS], training["sales"])
    train_seconds = time.perf_counter() - start

    start = time.perf_counter()
    predictions = nonnegative(model.predict(evaluation[FEATURE_COLUMNS]))
    inference_seconds = time.perf_counter() - start

    stats = {
        "train_seconds": float(train_seconds),
        "inference_seconds": float(inference_seconds),
        "inference_rows": int(len(evaluation)),
        "milliseconds_per_1000_predictions": float(
            1000 * inference_seconds / max(1, len(evaluation)) * 1000
        ),
    }
    if model_path is not None:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, model_path, compress=3)
        stats["model_size_mb"] = float(model_path.stat().st_size / (1024**2))
    return model, predictions, stats


def make_prediction_frame(
    evaluation: pd.DataFrame, model_name: str, predictions: np.ndarray
) -> pd.DataFrame:
    keep = ["date", "series_id", "family", "store_nbr", "sales"]
    result = evaluation[keep].copy().rename(columns={"sales": "actual"})
    result["model"] = model_name
    result["y_hat"] = nonnegative(predictions).astype("float32")
    result["stock_q"] = result["y_hat"]
    result["error"] = result["y_hat"] - result["actual"]
    result["absolute_error"] = result["error"].abs()
    result["understock_units"] = np.clip(
        result["actual"] - result["stock_q"], 0.0, None
    )
    result["overstock_units"] = np.clip(
        result["stock_q"] - result["actual"], 0.0, None
    )
    result["stocking_cost"] = row_stocking_cost(
        result["actual"].to_numpy(),
        result["stock_q"].to_numpy(),
        UNDERSTOCK_COST,
        OVERSTOCK_COST,
    )
    return result


def fitted_feature_names(model: Pipeline) -> list[str]:
    preprocessor = model.named_steps["preprocessor"]
    return list(preprocessor.get_feature_names_out())


def native_feature_importance(model: Pipeline) -> pd.DataFrame:
    estimator = model.named_steps["model"]
    if "pca" in model.named_steps:
        names = [f"PCA component {i + 1}" for i in range(estimator.n_features_in_)]
    else:
        names = fitted_feature_names(model)
    values = getattr(estimator, "feature_importances_", None)
    if values is None:
        return pd.DataFrame(columns=["feature", "importance"])
    return (
        pd.DataFrame({"feature": names, "importance": np.asarray(values, dtype=float)})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
