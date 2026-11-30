from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis import (  # noqa: E402
    create_eda_outputs,
    create_error_analysis,
    create_interpretability_outputs,
    create_shap_outputs,
    save_benchmark_plot,
    save_efficiency_plot,
    write_run_summary,
)
from src.config import (  # noqa: E402
    DEFAULT_MAX_TRAIN_ROWS,
    FEATURE_COLUMNS,
    MODELS_DIR,
    MODEL_ORDER,
    RESULTS_DIR,
    ensure_directories,
)
from src.data import build_or_load_modeling_table  # noqa: E402
from src.modeling import (  # noqa: E402
    evaluate_predictions,
    fit_and_predict,
    make_prediction_frame,
    model_templates,
    sample_training_rows,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate retail stock models.")
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=DEFAULT_MAX_TRAIN_ROWS,
        help="Maximum representative rows used to fit each model.",
    )
    parser.add_argument(
        "--force-rebuild-features",
        action="store_true",
        help="Rebuild the cached long modeling table.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_train_rows < 10_000:
        raise ValueError("--max-train-rows must be at least 10000 for a meaningful run.")
    ensure_directories()

    print("[1/6] Loading data and creating leakage-safe features...")
    table, protocol = build_or_load_modeling_table(args.force_rebuild_features)
    train = table[table["split"] == "train"].copy()
    validation = table[table["split"] == "validation"].copy()
    development = table[table["split"].isin(["train", "validation"])].copy()
    test = table[table["split"] == "test"].copy()

    print(
        f"Rows - train: {len(train):,}, validation: {len(validation):,}, "
        f"development: {len(development):,}, test: {len(test):,}"
    )
    print(
        f"Test: {protocol['test_start']} to {protocol['test_end']} "
        f"({protocol['test_days']} days), series excluded: {protocol['series_excluded']}"
    )
    create_eda_outputs(table)

    templates = model_templates()
    validation_training = sample_training_rows(train, args.max_train_rows)
    validation_rows = []

    print("[2/6] Validation benchmarking (test data remains untouched)...")
    for name in MODEL_ORDER:
        print(f"  Validating {name}...")
        _, pred, timing = fit_and_predict(
            templates[name], validation_training, validation
        )
        row = {"model": name, **evaluate_predictions(validation["sales"], pred), **timing}
        validation_rows.append(row)

    validation_metrics = pd.DataFrame(validation_rows).sort_values("WAPE")
    validation_metrics.to_csv(RESULTS_DIR / "validation_metrics.csv", index=False)
    best_model = str(validation_metrics.iloc[0]["model"])
    (RESULTS_DIR / "selected_model.json").write_text(
        json.dumps(
            {
                "selected_on": "validation WAPE only",
                "model": best_model,
                "validation_WAPE": float(validation_metrics.iloc[0]["WAPE"]),
            },
            indent=2,
        )
        + "\n"
    )
    print(f"  Selected model: {best_model}")

    print("[3/6] Refitting every model on all development data...")
    final_training = sample_training_rows(development, args.max_train_rows)
    test_metric_rows = []
    prediction_frames = []
    fitted_models = {}

    for name in MODEL_ORDER:
        print(f"  Final fit and test evaluation: {name}...")
        safe_name = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
        model_path = MODELS_DIR / f"{safe_name}.joblib"
        model, pred, timing = fit_and_predict(
            templates[name], final_training, test, model_path=model_path
        )
        fitted_models[name] = model
        metrics = evaluate_predictions(test["sales"].to_numpy(), pred)
        test_metric_rows.append({"model": name, **metrics, **timing})
        prediction_frames.append(make_prediction_frame(test, name, pred))

    test_metrics = pd.DataFrame(test_metric_rows).sort_values("WAPE")
    test_metrics.to_csv(RESULTS_DIR / "test_metrics.csv", index=False)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    predictions.to_parquet(
        RESULTS_DIR / "test_predictions.parquet", index=False, compression="zstd"
    )

    print("[4/6] Creating Analysis C: model efficiency...")
    efficiency_columns = [
        "model",
        "train_seconds",
        "inference_seconds",
        "milliseconds_per_1000_predictions",
        "model_size_mb",
        "WAPE",
        "NSC",
    ]
    efficiency = test_metrics[efficiency_columns].copy()
    efficiency.to_csv(RESULTS_DIR / "efficiency_analysis.csv", index=False)
    save_benchmark_plot(test_metrics)
    save_efficiency_plot(efficiency)

    print("[5/6] Creating Analysis E and F outputs...")
    create_error_analysis(predictions, best_model)
    create_interpretability_outputs(fitted_models, best_model)
    create_shap_outputs(fitted_models[best_model], test, best_model)

    metadata = {
        "feature_columns": FEATURE_COLUMNS,
        "model_order": MODEL_ORDER,
        "best_model": best_model,
        "max_train_rows": args.max_train_rows,
    }
    joblib.dump(metadata, MODELS_DIR / "metadata.joblib")
    write_run_summary(
        protocol,
        validation_metrics,
        test_metrics,
        best_model,
        len(final_training),
        len(development),
        len(test),
    )

    print("[6/6] Complete.")
    print(test_metrics[["model", "WAPE", "NSC", "MAE", "RMSE"]].to_string(index=False))
    print(f"Launch the UI with: streamlit run {PROJECT_ROOT / 'app.py'}")


if __name__ == "__main__":
    main()
