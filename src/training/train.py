"""Offline GPU training, ONNX/Joblib export, and evaluation pipeline (XGBoost vs. LSTM)."""

import argparse
import copy
import gc
import inspect
import json
import logging
import random
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from sqlalchemy import (
    Column,
    DateTime,
    Integer,
    MetaData,
    Numeric,
    String,
    Table,
    and_,
    delete,
)
from xgboost import XGBRegressor

from src.db import TICKERS, get_engine
from src.training.dataset import (
    LOOKBACK_WINDOW,
    TickerDataset,
    fetch_merged_ticker_data,
    prepare_ticker_dataset,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger("training.train")

SEED = 42
MODELS_ROOT = Path("models")

_metadata = MetaData()
model_metrics_table = Table(
    "model_metrics",
    _metadata,
    Column("id", Integer, primary_key=True),
    Column("model_name", String(30), nullable=False),
    Column("model_version", String(50), nullable=False),
    Column("ticker", String(10), nullable=False),
    Column("split_type", String(20), nullable=False),
    Column("rmse", Numeric, nullable=False),
    Column("mae", Numeric, nullable=False),
    Column("mape", Numeric, nullable=False),
    Column("directional_accuracy", Numeric, nullable=False),
    Column("evaluated_at", DateTime, nullable=False),
)


def set_seed(seed: int = SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class LSTMForecaster(nn.Module):
    """2-layer PyTorch LSTM regressor predicting next-trading-day simple return."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        last_hidden = out[:, -1, :]
        return self.head(last_hidden)


def train_xgboost(dataset: TickerDataset, output_path: Path) -> np.ndarray:
    """Train XGBoost regressor on tabular features, export joblib, and return test return predictions."""
    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        early_stopping_rounds=30,
        eval_metric="rmse",
        tree_method="hist",
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(
        dataset.X_tab_train,
        dataset.y_train,
        eval_set=[(dataset.X_tab_val, dataset.y_val)],
        verbose=False,
    )
    joblib.dump(model, output_path)
    return model.predict(dataset.X_tab_test).astype(np.float64)


def train_and_export_lstm(
    dataset: TickerDataset,
    onnx_path: Path,
    device: torch.device,
    max_epochs: int = 60,
    batch_size: int = 32,
    patience: int = 12,
) -> np.ndarray:
    """Train PyTorch LSTM on GPU, export ONNX, verify ORT parity, and return test return predictions."""
    num_features = len(dataset.feature_columns)
    model = LSTMForecaster(
        input_size=num_features,
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
    ).to(device)

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(dataset.X_seq_train),
            torch.from_numpy(dataset.y_train).unsqueeze(-1),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    val_x = torch.from_numpy(dataset.X_seq_val).to(device)
    val_y = torch.from_numpy(dataset.y_val).unsqueeze(-1).to(device)

    criterion = nn.HuberLoss(delta=0.02)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=5
    )

    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            preds = model(batch_x)
            loss = criterion(preds, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_preds = model(val_x)
            val_loss = float(criterion(val_preds, val_y).item())

        scheduler.step(val_loss)
        if val_loss < best_val_loss - 1e-7:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                logger.info(
                    "%s LSTM early stopping at epoch %d (best val Huber loss: %.6f)",
                    dataset.ticker,
                    epoch,
                    best_val_loss,
                )
                break

    # Export best weights on CPU to ONNX
    cpu_model = LSTMForecaster(
        input_size=num_features,
        hidden_size=64,
        num_layers=2,
        dropout=0.2,
    )
    cpu_model.load_state_dict(best_state)
    cpu_model.eval()

    dummy_input = torch.randn(1, dataset.lookback_window, num_features, dtype=torch.float32)
    export_kwargs: dict = {
        "input_names": ["input"],
        "output_names": ["output"],
        "opset_version": 17,
        "dynamic_axes": {"input": {0: "batch_size"}, "output": {0: "batch_size"}},
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(cpu_model, dummy_input, str(onnx_path), **export_kwargs)

    # Parity check between PyTorch CPU model and onnxruntime
    with torch.no_grad():
        pt_test_out = cpu_model(torch.from_numpy(dataset.X_seq_test)).numpy()

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_test_out = session.run(["output"], {"input": dataset.X_seq_test})[0]
    del session

    if not np.allclose(pt_test_out, ort_test_out, atol=1e-4):
        max_diff = float(np.max(np.abs(pt_test_out - ort_test_out)))
        raise AssertionError(
            f"ONNX parity check failed for {dataset.ticker}: max_diff={max_diff:.6e}"
        )
    logger.info(
        "%s ONNX parity check PASSED (max abs diff: %.2e)",
        dataset.ticker,
        float(np.max(np.abs(pt_test_out - ort_test_out))),
    )

    return ort_test_out.reshape(-1).astype(np.float64)


def compute_metrics(
    current_close: np.ndarray,
    actual_next_close: np.ndarray,
    actual_return: np.ndarray,
    pred_return: np.ndarray,
) -> dict[str, float]:
    """Reconstruct dollar prices from predicted returns and compute the 4 thesis metrics."""
    predicted_close = current_close * (1.0 + pred_return)
    errors = actual_next_close - predicted_close

    rmse = float(np.sqrt(np.mean(errors**2)))
    mae = float(np.mean(np.abs(errors)))
    denom = np.where(actual_next_close == 0.0, 1e-8, actual_next_close)
    mape = float(np.mean(np.abs(errors / denom)) * 100.0)
    directional_accuracy = float(
        np.mean(np.sign(pred_return) == np.sign(actual_return)) * 100.0
    )

    return {
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
        "directional_accuracy": directional_accuracy,
    }


def persist_metrics_to_db(engine, rows: list[dict], version: str) -> None:
    """Idempotently replace test metrics for model_version in PostgreSQL model_metrics."""
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)
    records = [
        {
            "model_name": row["model_name"],
            "model_version": version,
            "ticker": row["ticker"],
            "split_type": "test",
            "rmse": round(row["rmse"], 6),
            "mae": round(row["mae"], 6),
            "mape": round(row["mape"], 6),
            "directional_accuracy": round(row["directional_accuracy"], 4),
            "evaluated_at": now_utc,
        }
        for row in rows
    ]

    with engine.begin() as conn:
        conn.execute(
            delete(model_metrics_table).where(
                and_(
                    model_metrics_table.c.model_version == version,
                    model_metrics_table.c.split_type == "test",
                )
            )
        )
        conn.execute(model_metrics_table.insert(), records)

    logger.info("Persisted %d test metric rows to PostgreSQL model_metrics.", len(records))


def write_evaluation_reports(rows: list[dict], version_dir: Path, version: str) -> Path:
    """Save CSV and Markdown comparison reports under models/<version>/."""
    df = pd.DataFrame(rows)
    csv_path = version_dir / "evaluation_summary.csv"
    df.to_csv(csv_path, index=False)

    avg_df = (
        df.groupby("model_name", as_index=False)[["rmse", "mae", "mape", "directional_accuracy"]]
        .mean()
        .assign(ticker="AVERAGE")
    )

    lines = [
        f"# Model Evaluation Summary (`{version}` — Test Split)",
        "",
        "| Ticker | Model | RMSE ($) | MAE ($) | MAPE (%) | Directional Accuracy (%) | Test Samples |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"| {r['ticker']} | {r['model_name']} | {r['rmse']:.4f} | {r['mae']:.4f} | "
            f"{r['mape']:.4f} | {r['directional_accuracy']:.2f} | {int(r['test_samples'])} |"
        )
    lines.extend(["", "## Overall 7-Ticker Average", ""])
    lines.extend(
        [
            "| Ticker | Model | Avg RMSE ($) | Avg MAE ($) | Avg MAPE (%) | Avg Directional Accuracy (%) |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for _, r in avg_df.iterrows():
        lines.append(
            f"| {r['ticker']} | {r['model_name']} | {r['rmse']:.4f} | {r['mae']:.4f} | "
            f"{r['mape']:.4f} | {r['directional_accuracy']:.2f} |"
        )

    md_path = version_dir / "evaluation_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info("Saved evaluation reports to %s and %s", csv_path, md_path)
    return md_path


def run_training(version: str = "v1") -> Path:
    """Execute offline training, ONNX export, parity verification, and evaluation."""
    set_seed(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not detected by PyTorch; RTX 3050 GPU is required for training.")

    device = torch.device("cuda")
    logger.info("Training LSTM on GPU: %s", torch.cuda.get_device_name(0))

    engine = get_engine()
    version_dir = MODELS_ROOT / version
    version_dir.mkdir(parents=True, exist_ok=True)

    metric_rows: list[dict] = []

    for ticker in TICKERS:
        logger.info("========== Processing %s ==========", ticker)
        raw_df = fetch_merged_ticker_data(engine, ticker)
        dataset = prepare_ticker_dataset(raw_df, ticker=ticker, lookback_window=LOOKBACK_WINDOW)

        ticker_dir = version_dir / ticker
        ticker_dir.mkdir(parents=True, exist_ok=True)

        # Save train-fitted scaler
        joblib.dump(dataset.scaler, ticker_dir / "feature_scaler.joblib")

        # Train & evaluate XGBoost
        xgb_pred_return = train_xgboost(dataset, ticker_dir / "xgboost_model.joblib")
        xgb_metrics = compute_metrics(
            dataset.close_test,
            dataset.next_close_test,
            dataset.y_test,
            xgb_pred_return,
        )
        metric_rows.append(
            {
                "ticker": ticker,
                "model_name": "xgboost",
                "test_samples": len(dataset.y_test),
                **xgb_metrics,
            }
        )

        # Train, export ONNX, verify parity & evaluate LSTM
        lstm_pred_return = train_and_export_lstm(
            dataset,
            onnx_path=ticker_dir / "lstm_model.onnx",
            device=device,
        )
        lstm_metrics = compute_metrics(
            dataset.close_test,
            dataset.next_close_test,
            dataset.y_test,
            lstm_pred_return,
        )
        metric_rows.append(
            {
                "ticker": ticker,
                "model_name": "lstm",
                "test_samples": len(dataset.y_test),
                **lstm_metrics,
            }
        )

        # Save metadata.json
        metadata = {
            "ticker": ticker,
            "model_version": version,
            "lookback_window": dataset.lookback_window,
            "target_type": "next_day_return",
            "feature_columns": dataset.feature_columns,
            "train_date_range": dataset.train_date_range,
            "val_date_range": dataset.val_date_range,
            "test_date_range": dataset.test_date_range,
            "sample_counts": {
                "train": int(len(dataset.y_train)),
                "val": int(len(dataset.y_val)),
                "test": int(len(dataset.y_test)),
            },
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }
        (ticker_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
        )

        logger.info(
            "%s Test Metrics | XGBoost RMSE=$%.4f MAPE=%.2f%% DA=%.2f%% | "
            "LSTM RMSE=$%.4f MAPE=%.2f%% DA=%.2f%%",
            ticker,
            xgb_metrics["rmse"],
            xgb_metrics["mape"],
            xgb_metrics["directional_accuracy"],
            lstm_metrics["rmse"],
            lstm_metrics["mape"],
            lstm_metrics["directional_accuracy"],
        )

    persist_metrics_to_db(engine, metric_rows, version=version)
    engine.dispose()
    md_path = write_evaluation_reports(metric_rows, version_dir=version_dir, version=version)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return md_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Offline GPU Model Training & ONNX Export")
    parser.add_argument(
        "--version",
        type=str,
        default="v1",
        help="Model artifact version folder under models/ (default: v1).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    md_path = run_training(version=args.version)
    print("\n" + md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
