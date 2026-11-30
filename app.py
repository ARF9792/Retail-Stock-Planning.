from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "artifacts" / "results"
PLOTS = ROOT / "artifacts" / "plots"

st.set_page_config(
    page_title="Retail Stock Planner",
    page_icon="📦",
    layout="wide",
)


@st.cache_data
def load_outputs():
    required = [
        RESULTS / "test_metrics.csv",
        RESULTS / "test_predictions.parquet",
        RESULTS / "run_summary.json",
    ]
    missing = [p.name for p in required if not p.exists()]
    if missing:
        return None, missing
    metrics = pd.read_csv(RESULTS / "test_metrics.csv")
    predictions = pd.read_parquet(RESULTS / "test_predictions.parquet")
    predictions["date"] = pd.to_datetime(predictions["date"])
    summary = json.loads((RESULTS / "run_summary.json").read_text())
    return {"metrics": metrics, "predictions": predictions, "summary": summary}, []


def format_pct(value: float) -> str:
    return f"{100 * value:.2f}%"


outputs, missing = load_outputs()
if outputs is None:
    st.error(
        "Training outputs are missing. Run `python train.py` from the project folder first. "
        f"Missing: {', '.join(missing)}"
    )
    st.stop()

metrics = outputs["metrics"]
predictions = outputs["predictions"]
summary = outputs["summary"]
best_model = summary["best_model_selected_on_validation"]

st.sidebar.title("Retail Stock Planner")
page = st.sidebar.radio(
    "Navigate",
    [
        "Project Overview",
        "EDA & Data Quality",
        "Forecast Explorer",
        "C - Model Efficiency",
        "E - Error Analysis",
        "F - Explainability",
        "Stock What-if Tool",
        "Methodology",
    ],
)
st.sidebar.caption("All displayed test results use the untouched final 10% time window.")

if page == "Project Overview":
    st.title("Retail Demand Forecasting & Stock Planning")
    st.write(
        "A leakage-safe machine-learning system that predicts daily sales and converts "
        "each forecast into a stock decision."
    )
    best_row = metrics.loc[metrics["model"] == best_model].iloc[0]
    protocol = summary["holdout_protocol"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected model", best_model)
    c2.metric("Test WAPE", format_pct(best_row["WAPE"]))
    c3.metric("Test NSC", f"{best_row['NSC']:.3f}")
    c4.metric("Evaluated series", f"{protocol['series_evaluated']:,}")

    st.subheader("Final model benchmark")
    display = metrics[["model", "WAPE", "NSC", "MAE", "RMSE", "R2"]].copy()
    display["WAPE"] = display["WAPE"].map(format_pct)
    st.dataframe(display, width="stretch", hide_index=True)
    if (PLOTS / "model_benchmark.png").exists():
        st.image(PLOTS / "model_benchmark.png", width="stretch")

elif page == "EDA & Data Quality":
    st.title("Exploratory Data Analysis & Data Quality")
    eda = json.loads((RESULTS / "eda_summary.json").read_text())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Series", f"{eda['series']:,}")
    c2.metric("Stores", f"{eda['stores']:,}")
    c3.metric("Product families", f"{eda['families']:,}")
    c4.metric("Zero-sales rows", format_pct(eda["zero_sales_rate"]))
    st.write(
        f"After the 42-day feature warm-up, the modeling table contains "
        f"{eda['rows_after_feature_warmup']:,} rows from "
        f"{eda['start_date_after_feature_warmup']} to {eda['end_date']}."
    )
    st.json(eda)
    if (PLOTS / "eda_overview.png").exists():
        st.image(PLOTS / "eda_overview.png", width="stretch")

elif page == "Forecast Explorer":
    st.title("Forecast Explorer")
    model = st.selectbox("Model", metrics["model"].tolist(), index=metrics["model"].tolist().index(best_model))
    model_data = predictions[predictions["model"] == model]
    series = st.selectbox("Store-product series", sorted(model_data["series_id"].unique()))
    view = model_data[model_data["series_id"] == series].sort_values("date")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=view["date"], y=view["actual"], name="Actual sales", mode="lines"))
    fig.add_trace(go.Scatter(x=view["date"], y=view["y_hat"], name="Forecast y_hat", mode="lines"))
    fig.add_trace(go.Scatter(x=view["date"], y=view["stock_q"], name="Stock q", mode="lines", line={"dash": "dot"}))
    fig.update_layout(xaxis_title="Date", yaxis_title="Units", hovermode="x unified")
    st.plotly_chart(fig, width="stretch")
    st.dataframe(
        view[["date", "actual", "y_hat", "stock_q", "absolute_error", "stocking_cost"]],
        width="stretch",
        hide_index=True,
    )
    st.download_button(
        "Download displayed predictions (CSV)",
        view.to_csv(index=False).encode("utf-8"),
        file_name=f"{series}_{model.replace(' ', '_')}_predictions.csv",
        mime="text/csv",
    )

elif page == "C - Model Efficiency":
    st.title("Analysis C: Model Efficiency")
    efficiency = pd.read_csv(RESULTS / "efficiency_analysis.csv")
    st.write(
        "This compares predictive accuracy against training time, inference time, and saved model size."
    )
    st.dataframe(efficiency, width="stretch", hide_index=True)
    if (PLOTS / "efficiency_tradeoff.png").exists():
        st.image(PLOTS / "efficiency_tradeoff.png", width="stretch")

elif page == "E - Error Analysis":
    st.title("Analysis E: Error Analysis")
    error_models = pd.read_csv(RESULTS / "error_analysis_by_model.csv")
    error_family = pd.read_csv(RESULTS / "error_analysis_by_family.csv")
    st.subheader("Patterns across models")
    st.dataframe(error_models, width="stretch", hide_index=True)
    st.subheader(f"Hardest product families for {best_model}")
    st.dataframe(error_family.head(15), width="stretch", hide_index=True)
    if (PLOTS / "error_analysis.png").exists():
        st.image(PLOTS / "error_analysis.png", width="stretch")

elif page == "F - Explainability":
    st.title("Analysis F: Model Interpretability & Explainability")
    importance = pd.read_csv(RESULTS / "feature_importance.csv")
    st.write(
        "Tree-based feature importance shows which inputs most strongly influenced the selected model. "
        "It indicates contribution strength, not causation."
    )
    st.dataframe(importance.head(20), width="stretch", hide_index=True)
    if (PLOTS / "feature_importance.png").exists():
        st.image(PLOTS / "feature_importance.png", width="stretch")
    if (RESULTS / "shap_importance.csv").exists():
        st.subheader("SHAP contribution analysis")
        st.write(
            "SHAP estimates how each feature pushed individual predictions higher or lower. "
            "The plot uses a reproducible sample of 500 test rows."
        )
        shap_importance = pd.read_csv(RESULTS / "shap_importance.csv")
        st.dataframe(shap_importance.head(15), width="stretch", hide_index=True)
    if (PLOTS / "shap_summary.png").exists():
        st.image(PLOTS / "shap_summary.png", width="stretch")

elif page == "Stock What-if Tool":
    st.title("Stock What-if Tool")
    st.write(
        "The required fair-comparison policy is q = y_hat. This tool demonstrates an optional "
        "safety margin without changing the reported benchmark."
    )
    model = st.selectbox("Model", metrics["model"].tolist(), index=metrics["model"].tolist().index(best_model))
    safety = st.slider("Safety margin", min_value=0, max_value=50, value=0, step=5, format="%d%%") / 100
    subset = predictions[predictions["model"] == model].copy()
    subset["adjusted_q"] = subset["y_hat"] * (1 + safety)
    subset["shortage"] = np.clip(subset["actual"] - subset["adjusted_q"], 0, None)
    subset["excess"] = np.clip(subset["adjusted_q"] - subset["actual"], 0, None)
    subset["adjusted_cost"] = 2 * subset["shortage"] + subset["excess"]
    nsc = subset["adjusted_cost"].sum() / max(subset["actual"].sum(), 1)
    c1, c2, c3 = st.columns(3)
    c1.metric("Adjusted NSC", f"{nsc:.3f}")
    c2.metric("Shortage units", f"{subset['shortage'].sum():,.0f}")
    c3.metric("Excess units", f"{subset['excess'].sum():,.0f}")
    st.caption("Understock cost = 2 per unit; overstock cost = 1 per unit.")

else:
    st.title("Methodology and Leakage Controls")
    protocol = summary["holdout_protocol"]
    st.markdown(
        f"""
        - **Dataset:** Favorita daily store-product-family sales, {protocol['series_evaluated']:,} evaluated series.
        - **Decision cutoff:** Every target for day *t* uses sales and oil-price information only from *t-14* or earlier.
        - **Known in advance:** Calendar, holiday, and planned promotion fields for day *t*.
        - **Static:** Store, product family, city, state, store type, and cluster.
        - **Validation:** Time-based development split; no random validation split.
        - **Final test:** {protocol['test_start']} to {protocol['test_end']} ({protocol['test_days']} days), used once for final reporting.
        - **Forecast metric:** WAPE.
        - **Decision metric:** NSC = (2 × shortage units + 1 × excess units) / actual units.
        - **Fair stock policy:** q = y_hat after clipping negative forecasts to zero.
        """
    )
    st.info("See docs/COLUMN_AUDIT.md and docs/PROJECT_REPORT.md for the full written explanation.")
