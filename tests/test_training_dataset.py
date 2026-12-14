"""Unit tests verifying anti-data-leakage and alignment in src.training.dataset."""

from datetime import date, timedelta

import numpy as np
import pandas as pd

from src.training.dataset import (
    FEATURE_COLUMNS,
    LOOKBACK_WINDOW,
    prepare_ticker_dataset,
)


def _make_synthetic_merged_df(n_days: int = 200) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    start = date(2024, 1, 1)
    dates = [start + timedelta(days=i) for i in range(n_days)]
    # Deliberately introduce a huge regime shift in the last 30% so full-dataset
    # scaling would differ sharply from train-only scaling.
    close = np.concatenate(
        [
            100.0 + np.cumsum(rng.normal(0.05, 1.0, size=140)),
            500.0 + np.cumsum(rng.normal(2.0, 5.0, size=n_days - 140)),
        ]
    )
    return pd.DataFrame(
        {
            "ticker": ["TEST"] * n_days,
            "trade_date": dates,
            "open": close * 0.995,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "adj_close": close,
            "volume": rng.integers(1_000_000, 5_000_000, size=n_days),
            "sma_20": close * 0.99,
            "ema_12": close * 0.995,
            "ema_26": close * 0.985,
            "rsi_14": np.linspace(30.0, 80.0, n_days),
            "macd": np.linspace(-1.0, 15.0, n_days),
            "macd_signal": np.linspace(-0.8, 12.0, n_days),
            "bb_upper": close * 1.03,
            "bb_lower": close * 0.95,
            "return_1d": pd.Series(close).pct_change().fillna(0.0).to_numpy(),
            "return_5d": pd.Series(close).pct_change(5).fillna(0.0).to_numpy(),
            "volume_change": rng.normal(0.0, 0.1, size=n_days),
        }
    )


def test_chronological_split_and_train_only_scaler() -> None:
    df = _make_synthetic_merged_df(200)
    ds = prepare_ticker_dataset(df, ticker="TEST", lookback_window=LOOKBACK_WINDOW)

    # Strictly chronological, disjoint dates across Train -> Val -> Test
    assert ds.dates_train[-1] < ds.dates_val[0]
    assert ds.dates_val[-1] < ds.dates_test[0]

    # Exact alignment between XGBoost tabular rows and LSTM sequence last step
    assert ds.X_tab_train.shape[0] == ds.X_seq_train.shape[0] == len(ds.y_train)
    assert ds.X_tab_val.shape[0] == ds.X_seq_val.shape[0] == len(ds.y_val)
    assert ds.X_tab_test.shape[0] == ds.X_seq_test.shape[0] == len(ds.y_test)
    assert ds.X_seq_test.shape[1:] == (LOOKBACK_WINDOW, len(FEATURE_COLUMNS))

    assert np.allclose(ds.X_seq_train[:, -1, :], ds.X_tab_train)
    assert np.allclose(ds.X_seq_val[:, -1, :], ds.X_tab_val)
    assert np.allclose(ds.X_seq_test[:, -1, :], ds.X_tab_test)

    # Target return reconstructs actual_next_close from current_close
    reconstructed = ds.close_test * (1.0 + ds.y_test)
    assert np.allclose(reconstructed, ds.next_close_test, rtol=1e-5)

    # Train-only scaler check: RSI mean in train is much lower than full-dataset RSI mean
    rsi_idx = FEATURE_COLUMNS.index("rsi_14")
    full_rsi_mean = df["rsi_14"].iloc[3:-1].mean()
    assert abs(ds.scaler.mean_[rsi_idx] - full_rsi_mean) > 5.0
