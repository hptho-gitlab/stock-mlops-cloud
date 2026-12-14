"""Shared, lightweight model-feature construction (pure pandas / numpy).

This module is the single source of truth for the feature vectors consumed by
the forecasting models. It is imported by BOTH:

* ``src.training.dataset``  - offline GPU training (Stage 2)
* ``src.inference.predict`` - production batch inference on EC2 (Stage 3)

so training and inference features match 100%.

EC2 memory discipline: this module must NEVER import ``torch`` / ``tensorflow``
(nor scikit-learn, SQLAlchemy, or any model runtime). It only depends on
pandas and numpy.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

LOOKBACK_WINDOW = 30

FEATURE_COLUMNS: list[str] = [
    "return_1d",
    "return_5d",
    "volume_change",
    "rsi_14",
    "macd",
    "macd_signal",
    "close_to_sma20",
    "close_to_ema12",
    "close_to_ema26",
    "bb_width",
    "bb_position",
    "intraday_range",
    "intraday_return",
    "return_lag_1",
    "return_lag_2",
    "return_lag_3",
]

# Columns returned by the merged ``stock_ohlcv`` JOIN ``stock_indicators`` query.
MERGED_NUMERIC_COLUMNS: list[str] = [
    "open",
    "high",
    "low",
    "close",
    "adj_close",
    "volume",
    "sma_20",
    "ema_12",
    "ema_26",
    "rsi_14",
    "macd",
    "macd_signal",
    "bb_upper",
    "bb_lower",
    "return_1d",
    "return_5d",
    "volume_change",
]

_EPS = 1e-8


def coerce_merged_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Cast PostgreSQL NUMERIC (Decimal) columns to float64 and sort by trade_date."""
    out = df.copy()
    for col in MERGED_NUMERIC_COLUMNS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float64)
    if "trade_date" in out.columns:
        out["trade_date"] = pd.to_datetime(out["trade_date"]).dt.date
        out = out.sort_values("trade_date").reset_index(drop=True)
    return out


def build_stationary_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute stationary/normalized features from ascending OHLCV + indicator data.

    Every feature is either a same-row transformation or a strictly backward
    ``shift`` of past values, so the result for any row depends only on that row
    and up to 3 previous trading days (no look-ahead / data leakage). This also
    makes the output independent of the window length that was read from
    PostgreSQL, as long as the window covers the 3-row lag warm-up.
    """
    out = df.sort_values("trade_date").reset_index(drop=True).copy()

    close = out["close"].astype(np.float64)
    open_ = out["open"].astype(np.float64)
    high = out["high"].astype(np.float64)
    low = out["low"].astype(np.float64)
    sma_20 = out["sma_20"].astype(np.float64)
    ema_12 = out["ema_12"].astype(np.float64)
    ema_26 = out["ema_26"].astype(np.float64)
    bb_upper = out["bb_upper"].astype(np.float64)
    bb_lower = out["bb_lower"].astype(np.float64)
    return_1d = out["return_1d"].astype(np.float64)

    out["close_to_sma20"] = (close - sma_20) / (sma_20 + _EPS)
    out["close_to_ema12"] = (close - ema_12) / (ema_12 + _EPS)
    out["close_to_ema26"] = (close - ema_26) / (ema_26 + _EPS)
    out["bb_width"] = (bb_upper - bb_lower) / (sma_20 + _EPS)
    out["bb_position"] = (close - bb_lower) / (bb_upper - bb_lower + _EPS)
    out["intraday_range"] = (high - low) / (close + _EPS)
    out["intraday_return"] = (close - open_) / (open_ + _EPS)
    out["return_lag_1"] = return_1d.shift(1)
    out["return_lag_2"] = return_1d.shift(2)
    out["return_lag_3"] = return_1d.shift(3)

    out[FEATURE_COLUMNS] = out[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    return out


def drop_incomplete_feature_rows(
    feat_df: pd.DataFrame, feature_columns: Sequence[str] = FEATURE_COLUMNS
) -> pd.DataFrame:
    """Drop warm-up rows whose feature vector still contains NaNs."""
    return feat_df.dropna(subset=list(feature_columns)).reset_index(drop=True)


def build_sequence_windows(
    X_scaled: np.ndarray, end_indices: Sequence[int], lookback_window: int
) -> np.ndarray:
    """Stack ``lookback_window``-long windows ending (inclusive) at each end index.

    Output shape: ``(len(end_indices), lookback_window, n_features)`` as float32.
    The last time step of each window equals the tabular row at the end index.
    """
    end_indices = list(end_indices)
    if not end_indices:
        return np.empty((0, lookback_window, X_scaled.shape[1]), dtype=np.float32)
    if min(end_indices) < lookback_window - 1:
        raise ValueError(
            f"End index {min(end_indices)} has fewer than {lookback_window} rows of history."
        )
    return np.stack(
        [X_scaled[t - lookback_window + 1 : t + 1] for t in end_indices], axis=0
    ).astype(np.float32)


def build_model_inputs(
    feat_df: pd.DataFrame,
    scaler,
    feature_columns: Sequence[str],
    lookback_window: int,
    end_indices: Sequence[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Scale features with the TRAIN-fitted scaler and build aligned model inputs.

    ``feat_df`` must already be NaN-free (see ``drop_incomplete_feature_rows``)
    and sorted ascending by ``trade_date``. Returns ``(X_tab, X_seq)`` where
    ``X_tab`` feeds XGBoost and ``X_seq`` feeds the LSTM (ONNX).
    """
    X_raw = feat_df[list(feature_columns)].to_numpy(dtype=np.float64)
    X_scaled = scaler.transform(X_raw).astype(np.float32)
    end_indices = list(end_indices)
    X_tab = X_scaled[end_indices].astype(np.float32)
    X_seq = build_sequence_windows(X_scaled, end_indices, lookback_window)
    return X_tab, X_seq
