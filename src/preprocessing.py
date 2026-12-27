"""Data quality verification, outlier capping, and time-series feature engineering.

Implements the complete preprocessing pipeline described in Section 3.2 of the report:
1. Logical OHLCV consistency validation, duplicate Ticker-Date detection, and date-gap audit.
2. Group-wise IQR / Z-Score outlier detection and Winsorization (1st-99th percentile).
3. Financial & temporal feature extraction (returns, calendar & cyclical sin/cos encodings,
   intraday price spreads, MA/Median/EMA smoothing, rolling volatility & volume ratios,
   momentum, lagged dependencies, and t+1 forecasting targets).
4. Per-ticker Min-Max and Z-Score normalization.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# 1. Data Quality Audit & Cleaning
# ---------------------------------------------------------------------------


def detect_data_inconsistency(
    df: pd.DataFrame,
    open_col: str = "Open",
    high_col: str = "High",
    low_col: str = "Low",
    close_col: str = "Close",
    volume_col: str = "Volume",
) -> pd.DataFrame:
    """Detect logically invalid OHLCV rows (e.g., High < Low, Open/Close outside [Low, High], Volume < 0)."""
    inconsistent_mask = (
        (df[high_col] < df[low_col])
        | (df[open_col] < df[low_col])
        | (df[open_col] > df[high_col])
        | (df[close_col] < df[low_col])
        | (df[close_col] > df[high_col])
        | (df[volume_col] < 0)
    )
    return df.loc[inconsistent_mask].copy()


def detect_duplicate_keys(
    df: pd.DataFrame,
    subset: tuple[str, ...] = ("Ticker", "Date"),
) -> pd.DataFrame:
    """Detect duplicate records sharing the same (Ticker, Date) composite key."""
    dup_mask = df.duplicated(subset=list(subset), keep=False)
    return df.loc[dup_mask].sort_values(list(subset)).copy()


def detect_date_gaps(
    df: pd.DataFrame,
    ticker_col: str = "Ticker",
    date_col: str = "Date",
) -> pd.DataFrame:
    """Identify non-consecutive calendar gaps (> 1 day) per ticker."""
    work = df.sort_values([ticker_col, date_col]).copy()
    work[date_col] = pd.to_datetime(work[date_col])

    def _find_gap(group: pd.DataFrame) -> pd.DataFrame:
        g = group.copy()
        g["date_diff"] = g[date_col].diff().dt.days
        return g[g["date_diff"] > 1]

    return work.groupby(ticker_col, group_keys=False).apply(_find_gap)


def remove_data_inconsistency(
    df: pd.DataFrame,
    open_col: str = "Open",
    high_col: str = "High",
    low_col: str = "Low",
    close_col: str = "Close",
    volume_col: str = "Volume",
) -> pd.DataFrame:
    """Drop rows violating OHLCV market logic constraints."""
    bad = detect_data_inconsistency(df, open_col, high_col, low_col, close_col, volume_col)
    return df.drop(index=bad.index).copy()


def remove_duplicate_keys(
    df: pd.DataFrame,
    subset: tuple[str, ...] = ("Ticker", "Date"),
    keep: str = "last",
) -> pd.DataFrame:
    """Deduplicate records on the (Ticker, Date) primary key."""
    return df.drop_duplicates(subset=list(subset), keep=keep).copy()


# ---------------------------------------------------------------------------
# 2. Outlier Detection & Winsorization
# ---------------------------------------------------------------------------


def detect_outliers_iqr(df: pd.DataFrame, col: str, group_col: str = "Ticker") -> pd.DataFrame:
    """Detect outliers outside [Q1 - 1.5*IQR, Q3 + 1.5*IQR] per ticker."""

    def _iqr(group: pd.DataFrame) -> pd.DataFrame:
        g = group.dropna(subset=[col]).copy()
        q1 = g[col].quantile(0.25)
        q3 = g[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        out = g[(g[col] < lower) | (g[col] > upper)][[group_col, "Date", col]].copy()
        out["lower_bound"] = lower
        out["upper_bound"] = upper
        out["outlier_method"] = "IQR"
        return out

    return df.groupby(group_col, group_keys=False).apply(_iqr)


def detect_outliers_zscore(
    df: pd.DataFrame,
    col: str,
    group_col: str = "Ticker",
    threshold: float = 3.0,
) -> pd.DataFrame:
    """Detect extreme observations with |Z-score| > threshold per ticker."""

    def _z(group: pd.DataFrame) -> pd.DataFrame:
        g = group.dropna(subset=[col]).copy()
        if len(g) < 3 or g[col].std() == 0:
            return pd.DataFrame(columns=[group_col, "Date", col, "zscore"])
        g["zscore"] = stats.zscore(g[col], nan_policy="omit")
        return g[np.abs(g["zscore"]) > threshold][[group_col, "Date", col, "zscore"]].copy()

    return df.groupby(group_col, group_keys=False).apply(_z)


def winsorize_by_group(
    df: pd.DataFrame,
    col: str,
    group_col: str = "Ticker",
    lower_q: float = 0.01,
    upper_q: float = 0.99,
) -> pd.DataFrame:
    """Cap extreme tail values at [lower_q, upper_q] quantiles within each ticker."""
    work = df.copy()
    new_col = f"{col}_winsorized"

    def _win(group: pd.DataFrame) -> pd.DataFrame:
        g = group.copy()
        lower = g[col].quantile(lower_q)
        upper = g[col].quantile(upper_q)
        g[new_col] = g[col].clip(lower=lower, upper=upper)
        return g

    return work.groupby(group_col, group_keys=False).apply(_win)


# ---------------------------------------------------------------------------
# 3. Feature Engineering & Temporal Dependencies
# ---------------------------------------------------------------------------


def add_return_features(df: pd.DataFrame, ticker_col: str = "Ticker", close_col: str = "Close") -> pd.DataFrame:
    work = df.copy()
    work["Return"] = work.groupby(ticker_col)[close_col].pct_change()
    work["Log_Return"] = work.groupby(ticker_col)[close_col].transform(lambda s: np.log(s / s.shift(1)))
    return work


def add_date_features(df: pd.DataFrame, date_col: str = "Date") -> pd.DataFrame:
    work = df.copy()
    dt = pd.to_datetime(work[date_col])
    work["Year"] = dt.dt.year
    work["Month"] = dt.dt.month
    work["Quarter"] = dt.dt.quarter
    work["Day"] = dt.dt.day
    work["DayOfWeek"] = dt.dt.day_name()
    work["WeekOfYear"] = dt.dt.isocalendar().week.astype(int)
    return work


def add_cyclical_time_features(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["Month_sin"] = np.sin(2 * np.pi * work["Month"] / 12.0)
    work["Month_cos"] = np.cos(2 * np.pi * work["Month"] / 12.0)
    work["WeekOfYear_sin"] = np.sin(2 * np.pi * work["WeekOfYear"] / 52.0)
    work["WeekOfYear_cos"] = np.cos(2 * np.pi * work["WeekOfYear"] / 52.0)
    return work


def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    work = df.copy()
    work["Price_Range"] = work["High"] - work["Low"]
    work["Daily_Change"] = work["Close"] - work["Open"]
    work["Daily_Change_Pct"] = (work["Close"] - work["Open"]) / work["Open"]
    work["HL_Pct"] = (work["High"] - work["Low"]) / work["Close"]
    work["OC_Pct"] = (work["Open"] - work["Close"]) / work["Open"]
    return work


def add_smoothing_features(
    df: pd.DataFrame,
    ticker_col: str = "Ticker",
    close_col: str = "Close",
    windows: Iterable[int] = (5, 10, 20),
) -> pd.DataFrame:
    work = df.copy()
    for w in windows:
        work[f"Close_MA_{w}"] = work.groupby(ticker_col)[close_col].transform(
            lambda s, w=w: s.rolling(w, min_periods=1).mean()
        )
        work[f"Close_Median_{w}"] = work.groupby(ticker_col)[close_col].transform(
            lambda s, w=w: s.rolling(w, min_periods=1).median()
        )
        work[f"Close_EMA_{w}"] = work.groupby(ticker_col)[close_col].transform(
            lambda s, w=w: s.ewm(span=w, adjust=False).mean()
        )
        work[f"Close_MA_Gap_{w}"] = (work[close_col] - work[f"Close_MA_{w}"]) / work[f"Close_MA_{w}"]
    return work


def add_rolling_features(
    df: pd.DataFrame,
    ticker_col: str = "Ticker",
    return_col: str = "Return",
    volume_col: str = "Volume",
    windows: Iterable[int] = (5, 10, 20),
) -> pd.DataFrame:
    work = df.copy()
    for w in windows:
        min_p = max(3, min(w, 5))
        work[f"Rolling_Volatility_{w}"] = work.groupby(ticker_col)[return_col].transform(
            lambda s, w=w, mp=min_p: s.rolling(w, min_periods=mp).std()
        )
        work[f"Rolling_Return_Mean_{w}"] = work.groupby(ticker_col)[return_col].transform(
            lambda s, w=w, mp=min_p: s.rolling(w, min_periods=mp).mean()
        )
        work[f"Volume_MA_{w}"] = work.groupby(ticker_col)[volume_col].transform(
            lambda s, w=w: s.rolling(w, min_periods=1).mean()
        )
        work[f"Volume_Ratio_{w}"] = work[volume_col] / work[f"Volume_MA_{w}"]
    return work


def add_momentum_features(
    df: pd.DataFrame,
    ticker_col: str = "Ticker",
    close_col: str = "Close",
    windows: Iterable[int] = (5, 10, 20),
) -> pd.DataFrame:
    work = df.copy()
    for w in windows:
        work[f"Momentum_{w}"] = work.groupby(ticker_col)[close_col].transform(lambda s, w=w: s / s.shift(w) - 1.0)
    return work


def add_lag_features(
    df: pd.DataFrame,
    cols: Iterable[str] = ("Close", "Return", "Volume"),
    ticker_col: str = "Ticker",
    lags: Iterable[int] = (1, 2, 3, 5),
) -> pd.DataFrame:
    work = df.copy()
    for col in cols:
        for lag in lags:
            work[f"{col}_Lag_{lag}"] = work.groupby(ticker_col)[col].shift(lag)
    return work


def add_prediction_targets(
    df: pd.DataFrame,
    ticker_col: str = "Ticker",
    close_col: str = "Close",
    horizon: int = 1,
) -> pd.DataFrame:
    work = df.copy()
    t_close = f"Target_Close_t+{horizon}"
    t_ret = f"Target_Return_t+{horizon}"
    t_dir = f"Target_Direction_t+{horizon}"

    work[t_close] = work.groupby(ticker_col)[close_col].shift(-horizon)
    work[t_ret] = (work[t_close] - work[close_col]) / work[close_col]
    work[t_dir] = np.where(work[t_ret] > 0, 1.0, 0.0)
    work.loc[work[t_ret].isna(), t_dir] = np.nan
    return work


def min_max_scale_by_group(df: pd.DataFrame, cols: Iterable[str], group_col: str = "Ticker") -> pd.DataFrame:
    work = df.copy()
    for col in cols:
        work[f"{col}_MinMax"] = work.groupby(group_col)[col].transform(
            lambda s: (s - s.min()) / (s.max() - s.min() + 1e-12)
        )
    return work


def zscore_scale_by_group(df: pd.DataFrame, cols: Iterable[str], group_col: str = "Ticker") -> pd.DataFrame:
    work = df.copy()
    for col in cols:
        work[f"{col}_ZScore"] = work.groupby(group_col)[col].transform(
            lambda s: (s - s.mean()) / (s.std() + 1e-12)
        )
    return work


def run_full_preprocessing_pipeline(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Execute the complete cleaning, Winsorization, feature engineering, and scaling workflow."""
    df = df_raw.copy()
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Ticker", "Date"]).reset_index(drop=True)

    df = remove_duplicate_keys(df)
    df = remove_data_inconsistency(df)

    df = add_return_features(df)
    df = winsorize_by_group(df, col="Return")
    df = add_date_features(df)
    df = add_cyclical_time_features(df)
    df = add_price_features(df)
    df = add_smoothing_features(df)
    df = add_rolling_features(df)
    df = add_lag_features(df)
    df = add_momentum_features(df)
    df = add_prediction_targets(df, horizon=1)

    scale_cols = [
        c
        for c in [
            "Close",
            "Volume",
            "Return",
            "Log_Return",
            "Price_Range",
            "Daily_Change_Pct",
            "Rolling_Volatility_5",
            "Momentum_5",
        ]
        if c in df.columns
    ]
    df = min_max_scale_by_group(df, cols=scale_cols)
    df = zscore_scale_by_group(df, cols=scale_cols)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full S&P 500 stock preprocessing & feature engineering.")
    parser.add_argument("--input", default="data/raw/sp500_top10_stocks_raw.csv", help="Path to raw OHLCV CSV.")
    parser.add_argument(
        "--output",
        default="data/processed/stock_processed_final.csv",
        help="Path to save engineered dataset.",
    )
    args = parser.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    raw_df = pd.read_csv(in_path)
    processed_df = run_full_preprocessing_pipeline(raw_df)
    processed_df.to_csv(out_path, index=False)
    print(f"Processed {len(raw_df):,} -> {len(processed_df):,} rows ({processed_df.shape[1]} features) -> {out_path}")


if __name__ == "__main__":
    main()
