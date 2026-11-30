from __future__ import annotations

import numpy as np


def nonnegative(values: np.ndarray) -> np.ndarray:
    """Clip demand forecasts to the feasible range q >= 0."""
    return np.clip(np.asarray(values, dtype=float), 0.0, None)


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted absolute percentage error. Lower is better."""
    actual = np.asarray(y_true, dtype=float)
    predicted = nonnegative(y_pred)
    denominator = np.abs(actual).sum()
    if denominator == 0:
        return float("nan")
    return float(np.abs(actual - predicted).sum() / denominator)


def normalized_stocking_cost(
    y_true: np.ndarray,
    stock_q: np.ndarray,
    understock_cost: float = 2.0,
    overstock_cost: float = 1.0,
) -> float:
    """Normalised asymmetric stock cost.

    NSC = sum(c_under * shortage + c_over * excess) / sum(actual demand).
    The fair-comparison version uses q = y_hat after non-negative clipping.
    """
    actual = np.asarray(y_true, dtype=float)
    stock = nonnegative(stock_q)
    shortage = np.clip(actual - stock, 0.0, None)
    excess = np.clip(stock - actual, 0.0, None)
    denominator = np.abs(actual).sum()
    if denominator == 0:
        return float("nan")
    cost = understock_cost * shortage + overstock_cost * excess
    return float(cost.sum() / denominator)


def row_stocking_cost(
    y_true: np.ndarray,
    stock_q: np.ndarray,
    understock_cost: float = 2.0,
    overstock_cost: float = 1.0,
) -> np.ndarray:
    actual = np.asarray(y_true, dtype=float)
    stock = nonnegative(stock_q)
    shortage = np.clip(actual - stock, 0.0, None)
    excess = np.clip(stock - actual, 0.0, None)
    return understock_cost * shortage + overstock_cost * excess
