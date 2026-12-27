"""Evaluation metrics for financial time-series forecasting.

Implements the 8-metric evaluation suite used across Level-0 base learners
and the Level-1 Ridge Regression meta-learner:
- Error magnitude: MSE, RMSE, MAE, MAPE
- Goodness of fit: R^2
- Trading & volatility dynamics: Directional Accuracy (DA),
  Turning-Point / Active-Day Directional Accuracy (TPA), and Volatility RMSE (V-RMSE).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def mape_pct(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-8) -> float:
    """Compute Mean Absolute Percentage Error (%) safely with epsilon clipping."""
    y_true_arr = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred_arr = np.asarray(y_pred, dtype=float).reshape(-1)
    denom = np.clip(np.abs(y_true_arr), eps, None)
    return float(np.mean(np.abs((y_true_arr - y_pred_arr) / denom)) * 100.0)


def calc_metrics(
    df: pd.DataFrame,
    actual_col: str = "Actual_Close",
    pred_col: str = "Predicted_Close",
    ticker_col: str | None = "Ticker",
) -> pd.DataFrame | pd.Series:
    """Compute the full 8-metric suite (optionally grouped by ticker)."""
    work = df.copy()

    if ticker_col and ticker_col in work.columns and work[ticker_col].nunique() > 1:
        return (
            work.groupby(ticker_col)
            .apply(lambda g: calc_metrics(g, actual_col, pred_col, ticker_col=None))
            .reset_index()
        )

    work["Prev_Actual"] = work[actual_col].shift(1)
    work["Prev_Pred"] = work[pred_col].shift(1)
    work = work.dropna(subset=[actual_col, pred_col, "Prev_Actual", "Prev_Pred"])

    y_true = work[actual_col].to_numpy(dtype=float)
    y_pred = work[pred_col].to_numpy(dtype=float)

    mse = float(mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    mape = mape_pct(y_true, y_pred)
    r2 = float(r2_score(y_true, y_pred))

    actual_dir = np.sign(y_true - work["Prev_Actual"].to_numpy(dtype=float))
    pred_dir = np.sign(y_pred - work["Prev_Pred"].to_numpy(dtype=float))
    da = float(np.mean(actual_dir == pred_dir))

    active_mask = actual_dir != 0
    tpa = float(np.mean(actual_dir[active_mask] == pred_dir[active_mask])) if np.any(active_mask) else float("nan")

    actual_vol = y_true - np.mean(y_true)
    pred_vol = y_pred - np.mean(y_pred)
    v_rmse = float(np.sqrt(mean_squared_error(actual_vol, pred_vol)))

    series = pd.Series(
        {
            "MSE": mse,
            "RMSE": rmse,
            "MAE": mae,
            "MAPE (%)": mape,
            "R2": r2,
            "DA": da,
            "TPA": tpa,
            "V-RMSE": v_rmse,
        }
    )

    if ticker_col is None:
        return series

    res_df = pd.DataFrame([series])
    if ticker_col in work.columns and len(work) > 0:
        res_df.insert(0, ticker_col, work[ticker_col].iloc[0])
    return res_df
