"""Training/inference feature parity and zero-torch discipline for batch inference."""

import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np

from src.features.model_features import (
    FEATURE_COLUMNS,
    LOOKBACK_WINDOW,
    build_model_inputs,
    build_stationary_features,
    drop_incomplete_feature_rows,
)
from src.inference.predict import next_weekday
from src.training.dataset import prepare_ticker_dataset
from tests.test_training_dataset import _make_synthetic_merged_df

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_inference_inputs_match_training_test_split() -> None:
    df = _make_synthetic_merged_df(200)
    ds = prepare_ticker_dataset(df, ticker="TEST", lookback_window=LOOKBACK_WINDOW)

    feat_df = drop_incomplete_feature_rows(build_stationary_features(df))
    date_to_idx = {d: i for i, d in enumerate(feat_df["trade_date"])}
    end_indices = [date_to_idx[d] for d in ds.dates_test]

    X_tab, X_seq = build_model_inputs(
        feat_df, ds.scaler, FEATURE_COLUMNS, LOOKBACK_WINDOW, end_indices
    )
    np.testing.assert_array_equal(X_tab, ds.X_tab_test)
    np.testing.assert_array_equal(X_seq, ds.X_seq_test)


def test_trailing_100_day_window_matches_full_history() -> None:
    df = _make_synthetic_merged_df(200)
    ds = prepare_ticker_dataset(df, ticker="TEST", lookback_window=LOOKBACK_WINDOW)

    full = drop_incomplete_feature_rows(build_stationary_features(df))
    trailing = drop_incomplete_feature_rows(build_stationary_features(df.tail(100)))

    tab_full, seq_full = build_model_inputs(
        full, ds.scaler, FEATURE_COLUMNS, LOOKBACK_WINDOW, [len(full) - 1]
    )
    tab_tail, seq_tail = build_model_inputs(
        trailing, ds.scaler, FEATURE_COLUMNS, LOOKBACK_WINDOW, [len(trailing) - 1]
    )
    np.testing.assert_allclose(tab_full, tab_tail, rtol=0, atol=1e-6)
    np.testing.assert_allclose(seq_full, seq_tail, rtol=0, atol=1e-6)
    assert seq_tail.shape == (1, LOOKBACK_WINDOW, len(FEATURE_COLUMNS))


def test_next_weekday_skips_weekends() -> None:
    assert next_weekday(date(2026, 12, 14)) == date(2026, 12, 15)  # Mon -> Tue
    assert next_weekday(date(2026, 12, 11)) == date(2026, 12, 14)  # Fri -> Mon
    assert next_weekday(date(2026, 12, 12)) == date(2026, 12, 14)  # Sat -> Mon


def test_production_modules_never_import_torch() -> None:
    code = (
        "import sys; import src.features.model_features, src.inference.predict; "
        "bad = [m for m in ('torch', 'tensorflow') if m in sys.modules]; "
        "assert not bad, bad"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
