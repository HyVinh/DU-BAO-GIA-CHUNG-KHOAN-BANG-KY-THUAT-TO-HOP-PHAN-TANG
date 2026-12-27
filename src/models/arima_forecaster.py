"""Level-0 Classical Statistical Base Learner: Two-Round Rolling ARIMA.

Implements Section 3.5.2 of the report:
- Augmented Dickey-Fuller (ADF) stationarity verification.
- Natural logarithm variance stabilization (y_log = ln(y)).
- Stepwise AIC order selection via pmdarima.auto_arima (seasonal=False).
- Rolling 1-step-ahead forecast with periodic refitting every `refit_interval=20` trading days.
- Out-of-fold meta-feature generation:
  * Round 1: Fit on Train (80%) -> Rolling forecast on Val (10%) -> meta_train_arima.csv
  * Round 2: Fit on Train + Val (90%) -> Rolling forecast on Test (10%) -> meta_test_arima.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from pmdarima import auto_arima
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.stattools import adfuller


def check_stationarity(series: np.ndarray, alpha: float = 0.05) -> tuple[bool, float]:
    """Run Augmented Dickey-Fuller test; returns (is_stationary, p_value)."""
    adf_result = adfuller(np.asarray(series, dtype=float))
    p_value = float(adf_result[1])
    return p_value < alpha, p_value


def transform_log(train_series: np.ndarray, eval_series: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Apply natural log transformation to stabilize time-varying price variance."""
    return np.log(np.asarray(train_series, dtype=float)), np.log(np.asarray(eval_series, dtype=float))


def find_best_arima_order(
    log_train: np.ndarray,
    max_p: int = 3,
    max_q: int = 3,
) -> tuple[int, int, int]:
    """Select optimal ARIMA(p, d, q) order via stepwise AIC minimization."""
    best_model = auto_arima(
        log_train,
        seasonal=False,
        test="adf",
        d=None,
        max_p=max_p,
        max_q=max_q,
        stepwise=True,
        suppress_warnings=True,
        error_action="ignore",
        trace=False,
    )
    return tuple(int(x) for x in best_model.order)


def rolling_predict_arima(
    log_train: np.ndarray,
    log_eval: np.ndarray,
    order: tuple[int, int, int],
    refit_interval: int = 20,
    ticker: str = "AAPL",
    dates: np.ndarray | None = None,
) -> pd.DataFrame:
    """Perform 1-step-ahead rolling forecast in log space and invert back to USD price scale."""
    history = list(np.asarray(log_train, dtype=float))
    eval_arr = np.asarray(log_eval, dtype=float)
    pred_log: list[float] = []

    fit = None
    for i, obs in enumerate(eval_arr):
        if i % refit_interval == 0 or fit is None:
            model = ARIMA(history, order=order)
            fit = model.fit()
        yhat = float(fit.forecast(steps=1)[0])
        pred_log.append(yhat)
        history.append(float(obs))

    pred_log_arr = np.asarray(pred_log, dtype=float)
    out = pd.DataFrame(
        {
            "Ticker": ticker,
            "Arima_Predicted_Close_Log": pred_log_arr,
            "Actual_Close_Log": eval_arr,
            "Arima_Predicted_Close_Original": np.exp(pred_log_arr),
            "Actual_Close_Original": np.exp(eval_arr),
        }
    )
    if dates is not None:
        out.insert(0, "Date", np.asarray(dates))
    return out
