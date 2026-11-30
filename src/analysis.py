from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns
import shap

from .config import FEATURE_COLUMNS, PLOTS_DIR, RANDOM_STATE, RESULTS_DIR
from .modeling import fitted_feature_names, native_feature_importance


COLORS = ["#2563EB", "#0F766E", "#D97706", "#DC2626", "#7C3AED", "#475569"]


def create_eda_outputs(table: pd.DataFrame) -> dict:
    summary = {
        "rows_after_feature_warmup": int(len(table)),
        "series": int(table["series_id"].nunique()),
        "start_date_after_feature_warmup": str(table["date"].min().date()),
        "end_date": str(table["date"].max().date()),
        "mean_daily_sales_per_series_row": float(table["sales"].mean()),
        "median_daily_sales_per_series_row": float(table["sales"].median()),
        "zero_sales_rate": float((table["sales"] == 0).mean()),
        "promotion_row_rate": float((table["onpromotion"] > 0).mean()),
        "families": int(table["family"].nunique()),
        "stores": int(table["store_nbr"].nunique()),
    }
    (RESULTS_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    sample = table["sales"].sample(min(100_000, len(table)), random_state=42)
    daily = table.groupby("date", as_index=False)["sales"].sum()
    weekday = table.groupby("day_of_week", as_index=False)["sales"].mean()
    weekday["weekday"] = weekday["day_of_week"].map(
        {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
    )
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    sns.histplot(np.log1p(sample), bins=70, ax=axes[0], color=COLORS[0])
    axes[0].set_title("Sales Distribution")
    axes[0].set_xlabel("log(1 + daily units)")
    axes[1].plot(daily["date"], daily["sales"], color=COLORS[1], linewidth=0.9)
    axes[1].set_title("Total Sales over Time")
    axes[1].set_xlabel("Date")
    axes[1].set_ylabel("Units")
    locator = mdates.AutoDateLocator(minticks=4, maxticks=7)
    axes[1].xaxis.set_major_locator(locator)
    axes[1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    sns.barplot(data=weekday, x="weekday", y="sales", ax=axes[2], color=COLORS[2])
    axes[2].set_title("Average Sales by Weekday")
    axes[2].set_xlabel("")
    axes[2].set_ylabel("Mean units per series row")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "eda_overview.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return summary


def save_benchmark_plot(metrics: pd.DataFrame) -> None:
    ordered = metrics.sort_values("WAPE")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    sns.barplot(data=ordered, x="WAPE", y="model", ax=axes[0], color=COLORS[0])
    sns.barplot(data=ordered, x="NSC", y="model", ax=axes[1], color=COLORS[1])
    axes[0].set_title("Forecast Accuracy (lower WAPE is better)")
    axes[1].set_title("Stocking Decision Cost (lower NSC is better)")
    for ax in axes:
        ax.grid(axis="x", alpha=0.25)
        ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "model_benchmark.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_efficiency_plot(efficiency: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    sizes = 90 + 16 * np.sqrt(efficiency["model_size_mb"].clip(lower=0))
    ax.scatter(
        efficiency["train_seconds"],
        efficiency["WAPE"],
        s=sizes,
        c=COLORS[: len(efficiency)],
        alpha=0.8,
        edgecolor="white",
        linewidth=1,
    )
    for _, row in efficiency.iterrows():
        ax.annotate(
            row["model"],
            (row["train_seconds"], row["WAPE"]),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=9,
        )
    ax.set_title("Analysis C: Accuracy-Efficiency Trade-off")
    ax.set_xlabel("Training time (seconds)")
    ax.set_ylabel("WAPE (lower is better)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "efficiency_tradeoff.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def create_error_analysis(predictions: pd.DataFrame, best_model: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    summary = (
        predictions.groupby("model", as_index=False)
        .agg(
            mean_error=("error", "mean"),
            median_absolute_error=("absolute_error", "median"),
            mean_absolute_error=("absolute_error", "mean"),
            understock_rate=("understock_units", lambda s: float((s > 0).mean())),
            overstock_rate=("overstock_units", lambda s: float((s > 0).mean())),
            total_understock_units=("understock_units", "sum"),
            total_overstock_units=("overstock_units", "sum"),
        )
        .sort_values("mean_absolute_error")
    )
    best = predictions[predictions["model"] == best_model]
    family = (
        best.groupby("family", as_index=False)
        .agg(
            rows=("actual", "size"),
            actual_units=("actual", "sum"),
            MAE=("absolute_error", "mean"),
            mean_error=("error", "mean"),
            stocking_cost=("stocking_cost", "sum"),
        )
        .sort_values("MAE", ascending=False)
    )
    summary.to_csv(RESULTS_DIR / "error_analysis_by_model.csv", index=False)
    family.to_csv(RESULTS_DIR / "error_analysis_by_family.csv", index=False)

    plot_sample = best.sample(min(50_000, len(best)), random_state=42)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    lower, upper = plot_sample["error"].quantile([0.005, 0.995])
    display_errors = plot_sample["error"].clip(lower=lower, upper=upper)
    sns.histplot(display_errors, bins=80, ax=axes[0], color=COLORS[3])
    axes[0].axvline(0, color="black", linestyle="--", linewidth=1)
    axes[0].set_title(f"Analysis E: Error Distribution - {best_model}")
    axes[0].set_xlabel("Forecast error (prediction - actual; display clipped at 0.5%-99.5%)")
    hardest = family.head(10).sort_values("MAE")
    sns.barplot(data=hardest, x="MAE", y="family", ax=axes[1], color=COLORS[2])
    axes[1].set_title("Ten Product Families with Highest MAE")
    axes[1].set_ylabel("")
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "error_analysis.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return summary, family


def create_interpretability_outputs(fitted_models: dict, best_model: str) -> pd.DataFrame:
    model = fitted_models[best_model]
    importance = native_feature_importance(model)
    importance.insert(0, "model", best_model)
    importance.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)

    top = importance.head(15).sort_values("importance")
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(data=top, x="importance", y="feature", ax=ax, color=COLORS[4])
    ax.set_title(f"Analysis F: Feature Importance - {best_model}")
    ax.set_xlabel("Native tree importance")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "feature_importance.png", dpi=180, bbox_inches="tight")
    plt.close(fig)
    return importance


def create_shap_outputs(model, evaluation: pd.DataFrame, best_model: str) -> pd.DataFrame:
    """Explain a small, reproducible sample of predictions with TreeSHAP."""
    sample = evaluation.sample(min(500, len(evaluation)), random_state=RANDOM_STATE)
    transformed = model.named_steps["preprocessor"].transform(sample[FEATURE_COLUMNS])
    if "scaler" in model.named_steps:
        transformed = model.named_steps["scaler"].transform(transformed)
    if "pca" in model.named_steps:
        transformed = model.named_steps["pca"].transform(transformed)
        feature_names = [f"PCA component {i + 1}" for i in range(transformed.shape[1])]
    else:
        feature_names = fitted_feature_names(model)

    explainer = shap.TreeExplainer(model.named_steps["model"])
    shap_values = np.asarray(explainer.shap_values(transformed))
    mean_abs = np.abs(shap_values).mean(axis=0)
    summary = (
        pd.DataFrame({"model": best_model, "feature": feature_names, "mean_abs_SHAP": mean_abs})
        .sort_values("mean_abs_SHAP", ascending=False)
        .reset_index(drop=True)
    )
    summary.to_csv(RESULTS_DIR / "shap_importance.csv", index=False)

    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_values,
        transformed,
        feature_names=feature_names,
        max_display=15,
        show=False,
    )
    plt.title(f"Analysis F: SHAP Summary - {best_model}")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "shap_summary.png", dpi=180, bbox_inches="tight")
    plt.close()
    return summary


def write_run_summary(
    protocol: dict,
    validation_metrics: pd.DataFrame,
    test_metrics: pd.DataFrame,
    best_model: str,
    train_rows: int,
    development_rows: int,
    test_rows: int,
) -> None:
    best_test = test_metrics.loc[test_metrics["model"] == best_model].iloc[0]
    summary = {
        "best_model_selected_on_validation": best_model,
        "best_model_test_WAPE": float(best_test["WAPE"]),
        "best_model_test_NSC": float(best_test["NSC"]),
        "sampled_training_rows_per_model": int(train_rows),
        "development_rows_available": int(development_rows),
        "test_rows_evaluated_per_model": int(test_rows),
        "holdout_protocol": protocol,
        "validation_metrics": validation_metrics.to_dict(orient="records"),
        "test_metrics": test_metrics.to_dict(orient="records"),
    }
    (RESULTS_DIR / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
