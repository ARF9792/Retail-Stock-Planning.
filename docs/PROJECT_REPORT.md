# PID 3 Retail Stock Planning Final Project Report

**Team name:** Retail Stock Planning  
**GitHub repository:** [https://github.com/ARF9792/Retail-Stock-Planning.](https://github.com/ARF9792/Retail-Stock-Planning.)  
**Dataset:** [AutoGluon FEV Favorita Stores 1D](https://huggingface.co/datasets/autogluon/fev_datasets)  
**Submission report:** `PID3_Retail_Stock_Planning.pdf`

## Requirements coverage

| Marking requirement | Report coverage |
|---|---|
| EDA and preprocessing | Sections 2 to 4 and the column audit |
| PCA, Decision Tree and Random Forest | Sections 3, 5 and 7 |
| AdaBoost, Gradient Boosting and XGBoost | Sections 5 and 7 |
| Model benchmarking | Sections 6 and 7 |
| Analysis C model efficiency | Section 8 |
| Analysis E error analysis | Section 9 |
| Analysis F interpretability | Section 10 |
| Functional UI and additional development | Section 11 |

## 1. Problem statement

The objective is to forecast units sold (`y_hat`) and decide units to stock (`q`) for every store-product-family series and each day in the final test window. Every prediction for day `t` must use only information realistically available at the end of day `t-14`.

## 2. Dataset

The project uses the `favorita_stores_1D` configuration from `autogluon/fev_datasets`. It contains 1,579 daily store-product-family series from 2013-01-01 to 2017-08-15. Dynamic fields include sales, planned promotions, oil price and holidays. Static fields describe the store, product family and location.

The original source is the Corporacion Favorita Store Sales forecasting competition. The local parquet file is kept in `data/raw/` for reproducibility.

## 3. Exploratory data analysis and preprocessing

The pipeline:

1. Converts nested time-series arrays to one row per series and date.
2. Converts numeric fields and fills missing holiday labels with `None`.
3. Creates sales lags at 14, 21, 28, 35 and 42 days.
4. Creates 7-day mean, 7-day standard deviation and 28-day mean windows ending at `t-14`.
5. Lags oil price by 14 days.
6. Creates known calendar features.
7. Uses median numeric imputation and unknown-safe ordinal encoding inside the model pipeline.

The complete input audit is in `COLUMN_AUDIT.md`.

## 4. Holdout protocol

The final 10% of timeline dates is the test window. Earlier data is development data and is divided into training and validation by time only. Validation WAPE selects the final model. Every candidate is then refitted on all development data and evaluated once on the untouched test window.

For laptop-friendly reproducibility, each model trains on a fixed random sample of up to 150,000 development rows, while validation and test metrics cover every eligible row and series. The random seed is 42.

Exact dates and excluded-series counts are generated in `artifacts/results/holdout_protocol.json`.

For the completed run, the original timeline contained 1,688 days. The final 169-day test window runs from 2017-02-28 through 2017-08-15. All 1,579 series were evaluated and no series was excluded.

## 5. Models

The benchmark includes Decision Tree, Random Forest, AdaBoost, Gradient Boosting, XGBoost, and PCA followed by Random Forest. Hyperparameters are intentionally modest and fixed so the experiment remains understandable and reproducible.

## 6. Metrics and stock decision

Forecast accuracy uses:

`WAPE = sum(|actual - forecast|) / sum(|actual|)`

The fair-comparison stock decision is `q = y_hat`, with negative forecasts clipped to zero.

The project defines Normalised Stocking Cost as:

`NSC = sum(2 * shortage_units + 1 * excess_units) / sum(actual_units)`

This makes understocking twice as expensive as overstocking. Because the brief names NSC without prescribing its formula or cost weights, the assumption is stated explicitly and applied identically to every model.

## 7. Model benchmarking

Final numerical results are saved in:

- `artifacts/results/validation_metrics.csv`
- `artifacts/results/test_metrics.csv`
- `artifacts/results/run_summary.json`

The model is selected using validation WAPE, not test results.

Random Forest achieved the lowest validation WAPE (18.13%) and was selected before viewing the final test results. On the untouched test window it achieved 14.50% WAPE, 0.217 NSC, 75.78 MAE and 0.955 R-squared. XGBoost was close, with 14.65% WAPE and 0.223 NSC. The PCA plus Random Forest variant was weaker at 16.38% WAPE, showing that PCA compressed information that the tree ensemble used effectively in its original form.

## 8. Additional analysis C: Model efficiency

The experiment records final training time, total test inference time, milliseconds per 1,000 predictions, and serialized model size. These measures are compared with WAPE to identify the accuracy-efficiency trade-off. Results are in `efficiency_analysis.csv` and `efficiency_tradeoff.png`.

Random Forest gave the best accuracy and trained in 10.16 seconds, but its saved model was 6.22 MB. XGBoost was the strongest efficiency alternative: it trained in 1.00 second, occupied 0.39 MB and was only 0.15 percentage points worse in WAPE. AdaBoost was the slowest and least accurate candidate in this run.

## 9. Additional analysis E: Error analysis

The project compares bias, mean and median absolute error, understock rate, overstock rate and total shortage/excess units across models. It also identifies the product families with the largest errors for the selected model. Results are in the two `error_analysis_*.csv` files and `error_analysis.png`.

Random Forest had a mean error of only +0.37 units, indicating little overall bias. It understocked on 37.45% of evaluated rows and overstocked on 62.55%. These rates must be interpreted together with unit magnitudes and the asymmetric cost, rather than as accuracy measures on their own.

## 10. Additional analysis F: Interpretability

Native tree feature importance ranks the inputs used by the selected model. TreeSHAP is also calculated on a reproducible 500-row test sample to show the direction and magnitude of contributions to individual predictions. These methods explain model behaviour but do not prove that variables cause sales. Results are in `feature_importance.csv`, `shap_importance.csv`, `feature_importance.png` and `shap_summary.png`.

The 14-day sales lag dominated Random Forest importance (69.87%), followed by the 7-day rolling mean available at the cutoff (11.81%), the 28-day rolling mean (5.27%), and the 28-day lag (4.87%). This indicates that recent permissible demand history was much more informative than static store fields. The PCA experiment retained 14 of 23 encoded inputs and 96.04% of their variance.

## 11. User interface

The Streamlit interface includes:

- model benchmark and project summary;
- interactive actual-versus-forecast plots by series;
- model efficiency analysis;
- error analysis;
- feature-importance explanation;
- a safety-margin what-if tool;
- methodology and leakage-control documentation.

## 12. Limitations

- A product family is coarser than an individual SKU.
- The project assumes promotions are scheduled at least 14 days ahead.
- NSC cost weights are assumptions because the brief does not specify them.
- The fixed training-row cap favors accessibility over maximum possible accuracy.
- The models do not directly optimize the asymmetric stock cost.
- Unexpected shocks cannot be inferred from historical lag and calendar features alone.

## 13. Reproducibility

Run `./setup.sh`, then `.venv/bin/python train.py`, then `./run_app.sh`. Tests run with `.venv/bin/pytest -q`.

The repository includes source code, the raw daily dataset, tests, final metric tables and report figures. Large generated model files, the processed modeling table and row-level prediction parquet are regenerated locally and excluded from version control.

## 14. References and relevant links

1. Project repository: [https://github.com/ARF9792/Retail-Stock-Planning.](https://github.com/ARF9792/Retail-Stock-Planning.)
2. Unified dataset repository: [https://huggingface.co/datasets/autogluon/fev_datasets](https://huggingface.co/datasets/autogluon/fev_datasets)
3. Original Favorita competition: [https://www.kaggle.com/competitions/store-sales-time-series-forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting)
4. scikit-learn documentation: [https://scikit-learn.org/stable/](https://scikit-learn.org/stable/)
5. XGBoost documentation: [https://xgboost.readthedocs.io/](https://xgboost.readthedocs.io/)
6. SHAP documentation: [https://shap.readthedocs.io/](https://shap.readthedocs.io/)
