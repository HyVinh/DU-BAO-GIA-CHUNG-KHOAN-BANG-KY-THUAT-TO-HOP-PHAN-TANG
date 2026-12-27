"""Level-0 Deep Learning Base Learners: LSTM & GRU with Grid Search Optimization.

Implements Section 3.5.1 of the report:
- Deterministic seeding across Python, NumPy, and TensorFlow (`seed_everything`).
- Chronological train/test split & leakage-free `MinMaxScaler` fitting strictly on training data.
- 3D sliding-window tensor construction `(n_samples, time_steps, n_features)` with historical
  context stitching across split boundaries.
- Sequential architecture: `LSTM(64)` or `GRU(64)` -> `Dropout(0.2)` -> `Dense(32, ReLU)` -> `Dense(1)`.
- 162-combination Grid Search over `time_steps in {10, 20, 30}`, `model in {LSTM, GRU}`,
  `optimizer in {SGD, Adam, RMSprop}`, `batch_size in {8, 16, 32}`, `lr in {1e-2, 1e-3, 1e-4}`
  with `EarlyStopping(patience=30)`, `ReduceLROnPlateau(patience=10)`, and `ModelCheckpoint`.
"""

from __future__ import annotations

import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.layers import GRU, LSTM, Dense, Dropout
from tensorflow.keras.optimizers import SGD, Adam, RMSprop

from src.metrics import mape_pct

DEFAULT_FEATURE_COLS = ["Open", "High", "Low", "Close", "Adj_Close", "Volume"]


@dataclass
class RNNGridConfig:
    time_steps_list: tuple[int, ...] = (10, 20, 30)
    model_types: tuple[str, ...] = ("lstm", "gru")
    optimizers: tuple[str, ...] = ("sgd", "adam", "rmsprop")
    batch_sizes: tuple[int, ...] = (8, 16, 32)
    learning_rates: tuple[float, ...] = (1e-2, 1e-3, 1e-4)
    hidden_units: int = 64
    dropout_rate: float = 0.2
    epochs: int = 500
    patience: int = 30
    reduce_lr_patience: int = 10
    random_seed: int = 42


def seed_everything(seed: int = 42) -> None:
    """Fix all random seeds for reproducible deep learning experiments."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def get_optimizer(name: str, learning_rate: float) -> tf.keras.optimizers.Optimizer:
    opt = name.lower()
    if opt == "sgd":
        return SGD(learning_rate=learning_rate)
    if opt == "adam":
        return Adam(learning_rate=learning_rate)
    if opt == "rmsprop":
        return RMSprop(learning_rate=learning_rate)
    raise ValueError(f"Unsupported optimizer: {name}")


def build_rnn_model(
    model_type: str,
    input_shape: tuple[int, int],
    optimizer_name: str,
    learning_rate: float,
    hidden_units: int = 64,
    dropout_rate: float = 0.2,
    seed: int = 42,
) -> Sequential:
    """Build and compile an LSTM or GRU regression model."""
    seed_everything(seed)
    model = Sequential()
    mtype = model_type.lower()
    if mtype == "lstm":
        model.add(LSTM(hidden_units, input_shape=input_shape))
    elif mtype == "gru":
        model.add(GRU(hidden_units, input_shape=input_shape))
    else:
        raise ValueError("model_type must be 'lstm' or 'gru'")

    model.add(Dropout(dropout_rate))
    model.add(Dense(32, activation="relu"))
    model.add(Dense(1))
    model.compile(optimizer=get_optimizer(optimizer_name, learning_rate), loss="mse")
    return model


def create_sequences(
    feature_array: np.ndarray,
    target_array: np.ndarray,
    time_steps: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert 2D tabular time series into 3D sliding-window sequences (samples, time_steps, features)."""
    xs, ys = [], []
    for i in range(time_steps, len(feature_array)):
        xs.append(feature_array[i - time_steps : i])
        ys.append(target_array[i])
    return np.asarray(xs), np.asarray(ys)


def inverse_target(scaler_y: MinMaxScaler, arr: np.ndarray) -> np.ndarray:
    """Invert MinMaxScaler predictions back to original USD stock price scale."""
    return scaler_y.inverse_transform(np.asarray(arr).reshape(-1, 1)).reshape(-1)


def run_grid_search_for_ticker(
    ticker_df: pd.DataFrame,
    ticker: str = "AAPL",
    feature_cols: Iterable[str] = DEFAULT_FEATURE_COLS,
    target_col: str = "Close",
    train_ratio: float = 0.8,
    output_dir: str | Path = "results/grid_search",
    cfg: RNNGridConfig | None = None,
) -> pd.DataFrame:
    """Run hyperparameter grid search for a single ticker without temporal leakage."""
    cfg = cfg or RNNGridConfig()
    out_path = Path(output_dir)
    (out_path / "models").mkdir(parents=True, exist_ok=True)

    feat_list = list(feature_cols)
    work = ticker_df.sort_values("Date").reset_index(drop=True)
    split_idx = int(len(work) * train_ratio)
    train_df = work.iloc[:split_idx].copy()
    test_df = work.iloc[split_idx:].copy()

    scaler_x = MinMaxScaler()
    scaler_y = MinMaxScaler()

    x_train_scaled = scaler_x.fit_transform(train_df[feat_list].to_numpy())
    x_test_scaled = scaler_x.transform(test_df[feat_list].to_numpy())
    y_train_scaled = scaler_y.fit_transform(train_df[[target_col]].to_numpy())
    y_test_scaled = scaler_y.transform(test_df[[target_col]].to_numpy())

    results: list[dict] = []

    for ts in cfg.time_steps_list:
        x_tr_seq, y_tr_seq = create_sequences(x_train_scaled, y_train_scaled, ts)
        x_te_src = np.vstack([x_train_scaled[-ts:], x_test_scaled])
        y_te_src = np.vstack([y_train_scaled[-ts:], y_test_scaled])
        x_te_seq, y_te_seq = create_sequences(x_te_src, y_te_src, ts)

        input_shape = (x_tr_seq.shape[1], x_tr_seq.shape[2])

        for mtype in cfg.model_types:
            for opt_name in cfg.optimizers:
                for bs in cfg.batch_sizes:
                    for lr in cfg.learning_rates:
                        run_name = f"{ticker}_{mtype}_ts{ts}_{opt_name}_bs{bs}_lr{lr}"
                        ckpt_path = out_path / "models" / f"{run_name}.keras"

                        model = build_rnn_model(
                            model_type=mtype,
                            input_shape=input_shape,
                            optimizer_name=opt_name,
                            learning_rate=lr,
                            hidden_units=cfg.hidden_units,
                            dropout_rate=cfg.dropout_rate,
                            seed=cfg.random_seed,
                        )

                        callbacks = [
                            EarlyStopping(
                                monitor="val_loss",
                                patience=cfg.patience,
                                restore_best_weights=True,
                                verbose=0,
                            ),
                            ReduceLROnPlateau(
                                monitor="val_loss",
                                factor=0.5,
                                patience=cfg.reduce_lr_patience,
                                min_lr=1e-6,
                                verbose=0,
                            ),
                            ModelCheckpoint(
                                filepath=str(ckpt_path),
                                monitor="val_loss",
                                save_best_only=True,
                                verbose=0,
                            ),
                        ]

                        history = model.fit(
                            x_tr_seq,
                            y_tr_seq,
                            validation_split=0.1,
                            epochs=cfg.epochs,
                            batch_size=bs,
                            shuffle=False,
                            callbacks=callbacks,
                            verbose=0,
                        )

                        y_pred_scaled = model.predict(x_te_seq, verbose=0)
                        y_true = inverse_target(scaler_y, y_te_seq)
                        y_pred = inverse_target(scaler_y, y_pred_scaled)

                        mse_val = float(mean_squared_error(y_true, y_pred))
                        results.append(
                            {
                                "ticker": ticker,
                                "model": mtype.upper(),
                                "time_steps": ts,
                                "optimizer": opt_name.upper(),
                                "batch_size": bs,
                                "learning_rate": lr,
                                "epochs_trained": len(history.history["loss"]),
                                "best_val_loss": float(np.min(history.history["val_loss"])),
                                "mse": mse_val,
                                "rmse": math.sqrt(mse_val),
                                "mape": mape_pct(y_true, y_pred),
                            }
                        )

    return pd.DataFrame(results).sort_values(["mse", "rmse", "mape"]).reset_index(drop=True)
