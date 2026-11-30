# Retail Stock Planning ML Project

A complete, viva-friendly machine-learning project for daily retail demand forecasting and stock decisions under a strict 14-day information cutoff.

**Problem ID:** PID 3 - Retail Stock Planning  
**Final report:** [PID3 Retail Stock Planning](PID3_Retail_Stock_Planning.pdf)  
**Repository:** [GitHub](https://github.com/ARF9792/Retail-Stock-Planning.)  
**Dataset:** [AutoGluon FEV Favorita Stores 1D](https://huggingface.co/datasets/autogluon/fev_datasets)

## What is included

- Favorita daily store-product-family dataset (1,579 series)
- Leakage-safe feature engineering
- Time-only training, validation and final 10% test split
- Decision Tree, Random Forest, AdaBoost, Gradient Boosting and XGBoost
- PCA + Random Forest comparison
- WAPE and Normalised Stocking Cost evaluation
- Analysis C: model efficiency
- Analysis E: error analysis
- Analysis F: native feature importance and SHAP explanations
- Functional Streamlit UI
- Automated tests and written methodology

## Quick start

Open Terminal in this folder and run:

```bash
chmod +x setup.sh run_app.sh
./setup.sh
.venv/bin/python train.py
./run_app.sh
```

The dataset is already present in `data/raw/favorita_stores_1D.parquet`. Its SHA-256 checksum is:

```text
67cb55451afdec909198a04a529f2d153db23e1dfcdee92d9423628ce5e4cf6b
```

If it needs to be downloaded again:

```bash
curl -L --fail \
  'https://huggingface.co/datasets/autogluon/fev_datasets/resolve/main/favorita_stores/1D/train-00000-of-00001.parquet' \
  -o data/raw/favorita_stores_1D.parquet
```

## Run tests

```bash
.venv/bin/pytest -q
```

## Faster or larger training runs

The default uses up to 150,000 representative development rows per model and evaluates all test rows.

```bash
# Faster rehearsal run
.venv/bin/python train.py --max-train-rows 50000

# Larger final run
.venv/bin/python train.py --max-train-rows 300000
```

Use `--force-rebuild-features` only when changing feature engineering.

## Project structure

```text
app.py                         Streamlit user interface
train.py                       End-to-end training and analysis pipeline
PID3_Retail_Stock_Planning.pdf Final submission report
src/data.py                    Loading, features and chronological splits
src/modeling.py                Models, evaluation and saved predictions
src/metrics.py                 WAPE and stock-cost definitions
src/analysis.py                Analyses C, E and F plus plots
docs/COLUMN_AUDIT.md           Required column classification and leakage audit
docs/MODEL_EXPLANATIONS.md     Simple viva explanations
docs/PROJECT_REPORT.md         Report-ready methodology
tests/                         Automated correctness checks
artifacts/results/             Tables and test predictions
artifacts/plots/               Report-ready figures
artifacts/models/              Trained pipelines
```

## Important assumptions

- `onpromotion` and holidays are known at least 14 days in advance.
- Oil price is treated conservatively and lagged by 14 days.
- The required comparison uses `q = y_hat` after non-negative clipping.
- NSC uses an understock cost of 2 and overstock cost of 1, normalized by actual units. The brief does not prescribe the formula, so this definition is transparent and consistent.

## Dataset attribution

- Unified dataset: [AutoGluon FEV datasets](https://huggingface.co/datasets/autogluon/fev_datasets)
- Original source: [Corporacion Favorita Store Sales](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)

Review the original sources for licensing and citation requirements before public redistribution.

## Final benchmark

Random Forest was selected using validation WAPE only. On the untouched 169-day test window it achieved **14.50% WAPE**, **0.217 NSC**, **75.78 MAE**, and **0.955 R-squared** across all 1,579 series.
