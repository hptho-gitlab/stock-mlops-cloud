"""Leakage-free time-series dataset preparation for XGBoost and LSTM training.

Feature construction is delegated to the torch-free shared module
``src.features.model_features`` so offline training and production batch
inference (``src.inference.predict``) build byte-identical feature vectors.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sqlalchemy import text
from sqlalchemy.engine import Engine

from src.features.model_features import (
    FEATURE_COLUMNS,
    LOOKBACK_WINDOW,
    build_sequence_windows,
    build_stationary_features,
    coerce_merged_numeric,
)

__all__ = [
    "FEATURE_COLUMNS",
    "LOOKBACK_WINDOW",
    "TickerDataset",
    "build_stationary_features",
    "fetch_merged_ticker_data",
    "prepare_ticker_dataset",
]


@dataclass
class TickerDataset:
    """Aligned chronological Train/Validation/Test splits for one ticker."""

    ticker: str
    feature_columns: list[str]
    lookback_window: int
    scaler: StandardScaler

    X_tab_train: np.ndarray
    X_seq_train: np.ndarray
    y_train: np.ndarray
    dates_train: np.ndarray
    close_train: np.ndarray
    next_close_train: np.ndarray

    X_tab_val: np.ndarray
    X_seq_val: np.ndarray
    y_val: np.ndarray
    dates_val: np.ndarray
    close_val: np.ndarray
    next_close_val: np.ndarray

    X_tab_test: np.ndarray
    X_seq_test: np.ndarray
    y_test: np.ndarray
    dates_test: np.ndarray
    close_test: np.ndarray
    next_close_test: np.ndarray

    @staticmethod
    def _date_range(dates: np.ndarray) -> list[str]:
        return [str(dates[0]), str(dates[-1])]

    @property
    def train_date_range(self) -> list[str]:
        return self._date_range(self.dates_train)

    @property
    def val_date_range(self) -> list[str]:
        return self._date_range(self.dates_val)

    @property
    def test_date_range(self) -> list[str]:
        return self._date_range(self.dates_test)


def fetch_merged_ticker_data(engine: Engine, ticker: str) -> pd.DataFrame:
    """Query merged OHLCV + technical indicators sorted ascending by trade_date."""
    query = text(
        """
        SELECT
            o.ticker,
            o.trade_date,
            o.open,
            o.high,
            o.low,
            o.close,
            o.adj_close,
            o.volume,
            i.sma_20,
            i.ema_12,
            i.ema_26,
            i.rsi_14,
            i.macd,
            i.macd_signal,
            i.bb_upper,
            i.bb_lower,
            i.return_1d,
            i.return_5d,
            i.volume_change
        FROM stock_ohlcv o
        INNER JOIN stock_indicators i
            ON o.ticker = i.ticker AND o.trade_date = i.trade_date
        WHERE o.ticker = :ticker
        ORDER BY o.trade_date ASC
        """
    )
    with engine.connect() as conn:
        df = pd.read_sql(query, conn, params={"ticker": ticker})

    if df.empty:
        raise ValueError(f"No merged OHLCV + indicator rows found for ticker {ticker}.")

    return coerce_merged_numeric(df)


def _build_aligned_split(
    X_scaled: np.ndarray,
    y: np.ndarray,
    dates: np.ndarray,
    closes: np.ndarray,
    next_closes: np.ndarray,
    start_idx: int,
    end_idx: int,
    lookback_window: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct aligned tabular rows and lookback_window sequences for [start_idx, end_idx)."""
    X_tab = X_scaled[start_idx:end_idx].astype(np.float32)
    X_seq = build_sequence_windows(X_scaled, range(start_idx, end_idx), lookback_window)
    return (
        X_tab,
        X_seq,
        y[start_idx:end_idx].astype(np.float32),
        dates[start_idx:end_idx],
        closes[start_idx:end_idx].astype(np.float64),
        next_closes[start_idx:end_idx].astype(np.float64),
    )


def prepare_ticker_dataset(
    df: pd.DataFrame,
    ticker: str,
    lookback_window: int = LOOKBACK_WINDOW,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> TickerDataset:
    """Build strictly chronological, leakage-free Train/Val/Test splits for one ticker."""
    feat_df = build_stationary_features(df)
    feat_df["current_close"] = feat_df["close"].astype(np.float64)
    feat_df["actual_next_close"] = feat_df["close"].shift(-1).astype(np.float64)
    feat_df["target_return"] = (
        feat_df["actual_next_close"] - feat_df["current_close"]
    ) / feat_df["current_close"]

    required_cols = [*FEATURE_COLUMNS, "current_close", "actual_next_close", "target_return"]
    work_df = feat_df.dropna(subset=required_cols).reset_index(drop=True)

    n_rows = len(work_df)
    train_end = int(n_rows * train_ratio)
    val_end = int(n_rows * (train_ratio + val_ratio))

    if train_end <= lookback_window or val_end <= train_end or n_rows <= val_end:
        raise ValueError(
            f"Insufficient rows ({n_rows}) for ticker {ticker} with lookback={lookback_window}."
        )

    X_raw = work_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y = work_df["target_return"].to_numpy(dtype=np.float32)
    dates = work_df["trade_date"].to_numpy()
    closes = work_df["current_close"].to_numpy(dtype=np.float64)
    next_closes = work_df["actual_next_close"].to_numpy(dtype=np.float64)

    # Anti-leakage: fit StandardScaler exclusively on the chronological Train split
    scaler = StandardScaler()
    scaler.fit(X_raw[:train_end])
    X_scaled = scaler.transform(X_raw).astype(np.float32)

    # Align XGBoost and LSTM on the exact same sample indices per split
    X_tab_train, X_seq_train, y_train, dates_train, close_train, next_close_train = (
        _build_aligned_split(
            X_scaled, y, dates, closes, next_closes,
            start_idx=lookback_window - 1,
            end_idx=train_end,
            lookback_window=lookback_window,
        )
    )
    X_tab_val, X_seq_val, y_val, dates_val, close_val, next_close_val = (
        _build_aligned_split(
            X_scaled, y, dates, closes, next_closes,
            start_idx=train_end,
            end_idx=val_end,
            lookback_window=lookback_window,
        )
    )
    X_tab_test, X_seq_test, y_test, dates_test, close_test, next_close_test = (
        _build_aligned_split(
            X_scaled, y, dates, closes, next_closes,
            start_idx=val_end,
            end_idx=n_rows,
            lookback_window=lookback_window,
        )
    )

    return TickerDataset(
        ticker=ticker,
        feature_columns=list(FEATURE_COLUMNS),
        lookback_window=lookback_window,
        scaler=scaler,
        X_tab_train=X_tab_train,
        X_seq_train=X_seq_train,
        y_train=y_train,
        dates_train=dates_train,
        close_train=close_train,
        next_close_train=next_close_train,
        X_tab_val=X_tab_val,
        X_seq_val=X_seq_val,
        y_val=y_val,
        dates_val=dates_val,
        close_val=close_val,
        next_close_val=next_close_val,
        X_tab_test=X_tab_test,
        X_seq_test=X_seq_test,
        y_test=y_test,
        dates_test=dates_test,
        close_test=close_test,
        next_close_test=next_close_test,
    )
