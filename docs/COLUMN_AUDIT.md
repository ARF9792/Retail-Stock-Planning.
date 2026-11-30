# Column audit and 14-day rule

The prediction for day `t` is made using only information available at the end of day `t-14`.

| Source column | Type | Project use | Justification |
|---|---|---|---|
| `sales` | Outcome-like | Target plus lags 14, 21, 28, 35 and 42; rolling statistics end at `t-14` | Current and recent sales are unavailable at the decision cutoff. |
| `onpromotion` | Known in advance | Current-day planned promotion count | Retail promotions are assumed to be scheduled at least 14 days ahead. This assumption must be stated. |
| `holiday` | Known in advance | Current-day holiday category | Calendar holidays are known before the sales date. |
| `oil_price` | Ambiguous/outcome-like | Lagged by 14 days | The future oil price would not be safely known 14 days ahead, so current-day oil price is never used. |
| `timestamp` | Known in advance | Day of week, month, day, ISO week and weekend flag | Calendar fields are deterministic and known in advance. |
| `series_id` | Static | Categorical series identity | Identifies one store-product-family series. |
| `store_nbr` | Static | Numeric store identity | Store assignment does not change by day. |
| `family` | Static | Categorical product family | Product family does not change by day. |
| `city` | Static | Categorical location | Store location is static. |
| `state` | Static | Categorical location | Store location is static. |
| `type` / `store_type` | Static | Categorical store type | Store type is static. |
| `cluster` | Static | Numeric store cluster | Store cluster is static in this dataset. |

## Leakage controls

1. The last 10% of dates is isolated as the final test window.
2. Training and validation are split chronologically within development data.
3. The test window is not used to select the model or preprocessing choices.
4. Imputation and category encoding are fitted inside each model pipeline using training data only.
5. Sales-based rolling windows call `shift(14)` before the rolling calculation.
6. All predictions are clipped to zero because negative unit demand is infeasible.
