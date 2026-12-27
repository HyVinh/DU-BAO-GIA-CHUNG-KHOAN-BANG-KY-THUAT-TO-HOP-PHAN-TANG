"""Level-1 Meta-Learner: L2-Regularized Ridge Regression Stacking Ensemble.

Implements Sections 2.3 and 4.3 of the report:
Combines out-of-fold predictions z = [y_hat_ARIMA, y_hat_LSTM, y_hat_GRU] via Ridge Regression:
    J(w) = sum_i (y_i - y_hat_i)^2 + alpha * sum_j w_j^2
    y_hat_final = w_0 + w_1 * y_hat_ARIMA + w_2 * y_hat_LSTM + w_3 * y_hat_GRU
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import joblib
import pandas as pd
from sklearn.linear_model import Ridge

from src.metrics import calc_metrics

META_FEATURE_COLS: tuple[str, ...] = (
    "ARIMA_Predicted_Close_Original",
    "LSTM_Predicted_Close_Original",
    "GRU_Predicted_Close_Original",
)


def train_ridge_meta_learner(
    meta_train_df: pd.DataFrame,
    feature_cols: Sequence[str] = META_FEATURE_COLS,
    target_col: str = "Actual_Close_Original",
    alpha: float = 1.0,
) -> Ridge:
    """Fit the Level-1 Ridge Regression meta-learner on Level-0 validation predictions."""
    model = Ridge(alpha=alpha)
    model.fit(meta_train_df[list(feature_cols)], meta_train_df[target_col])
    return model


def load_pretrained_meta_learner(
    model_path: str | Path = "models/level1_meta/ridge_meta_learner.pkl",
) -> Ridge:
    """Load the serialized Level-1 Ridge meta-learner artifact."""
    return joblib.load(model_path)


def inspect_meta_weights(model: Ridge, feature_cols: Sequence[str] = META_FEATURE_COLS) -> pd.DataFrame:
    """Return a tidy table of learned meta-learner coefficients and intercept."""
    names = list(getattr(model, "feature_names_in_", feature_cols))
    rows = [{"Feature": name, "Weight": float(coef)} for name, coef in zip(names, model.coef_)]
    rows.append({"Feature": "Intercept (w0)", "Weight": float(model.intercept_)})
    return pd.DataFrame(rows)


def evaluate_stacking_ensemble(
    model: Ridge,
    meta_test_df: pd.DataFrame,
    feature_cols: Sequence[str] = META_FEATURE_COLS,
    target_col: str = "Actual_Close_Original",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate final ensemble predictions on the test split and benchmark against Level-0 base models."""
    out_df = meta_test_df.copy()
    out_df["Ridge_Stacking_Predicted_Close_Original"] = model.predict(out_df[list(feature_cols)])

    comparisons = [
        ("Ridge Stacking", "Ridge_Stacking_Predicted_Close_Original"),
        ("LSTM", "LSTM_Predicted_Close_Original"),
        ("GRU", "GRU_Predicted_Close_Original"),
        ("ARIMA", "ARIMA_Predicted_Close_Original"),
    ]
    metric_rows = []
    for label, pcol in comparisons:
        if pcol in out_df.columns:
            m = calc_metrics(out_df, actual_col=target_col, pred_col=pcol, ticker_col=None)
            row = {"Model": label, **m.to_dict()}
            metric_rows.append(row)

    bench_df = pd.DataFrame(metric_rows).sort_values("MSE").reset_index(drop=True)
    bench_df.insert(0, "Rank", range(1, len(bench_df) + 1))
    return out_df, bench_df
