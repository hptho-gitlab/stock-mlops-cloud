# GitHub Copilot Instructions — Stock MLOps Cloud

Every suggestion in this repository **must** comply with `docs/Overview_v3_EN.md`. Treat the rules below as binding constraints:

## 1. Data Source & Ingestion
- **Primary source:** `yfinance` HTTPS API only.
- **Locked tickers (7 US stocks):** `AAPL`, `MSFT`, `NVDA`, `GOOGL`, `AMZN`, `META`, `TSLA`.
- **Quantitative OHLCV only:** Do NOT ingest news, RSS, social media, text/sentiment data, or Vietnamese market APIs (`vnstock`).
- **Processing engine:** Use **Pandas** only. Do NOT introduce PySpark or streaming engines (Kafka/Flink). Daily batch only.

## 2. Custom-Trained AI Only (No External AI APIs)
- **Stock Forecasting:** Compare **XGBoost** (tabular baseline, `joblib`) vs. **LSTM** (PyTorch trained offline on local RTX 3050 GPU, exported to **ONNX** and served via `onnxruntime`).
- **AIOps Anomaly Detection:** Unsupervised **Isolation Forest** (`scikit-learn`) running 100% locally in a container using `psutil`, CloudWatch metrics, and PostgreSQL diagnostic views (`pg_stat_activity`, `pg_stat_database`).
- **Strictly prohibited:** Never call any external third-party hosted generative-AI or LLM API (OpenAI, Anthropic, Gemini, etc.) for market analysis, AIOps, or any other purpose. No AI-provider API keys exist in this project.

## 3. Anti-Data-Leakage Discipline
- Use strictly **chronological** Train / Validation / Test splits — **never** random shuffling.
- Fit `MinMaxScaler` / `StandardScaler` on the **Train split only**, then transform Validation and Test.
- **Trailing lookback rule for daily runs:** Before computing rolling indicators (`SMA_20`, `EMA_12`, `EMA_26`, `RSI_14`, `MACD`, `MACD_Signal`, `BB_Upper`, `BB_Lower`, returns, volume change) or building the 30-trading-day LSTM sequence, read the trailing **60–100 trading days** from PostgreSQL (`stock_ohlcv`). Persist only the target trading day's output.

## 4. EC2 `t3.small` (2 GB RAM) Discipline
- Never import `torch` or `tensorflow` in production modules (`src/etl/`, `src/features/`, `src/inference/`, `src/aiops/`, `src/dashboard/`).
- Production dependencies belong in `requirements-etl.txt` (`onnxruntime`, `joblib`, `scikit-learn`, `pandas`, `psycopg2-binary`, `sqlalchemy`, `psutil`). Training-only packages (`torch`, `xgboost`, `matplotlib`, `seaborn`, `jupyter`) belong in `requirements-train.txt`.
- Model artifacts are versioned under `./models/<version>/` (Tier 1) or `s3://<bucket>/models/<version>/` (Tier 2).

## 5. AIOps & Security Boundaries
- Always write **every** telemetry record (`features + anomaly_score + is_anomaly`) to PostgreSQL (`aiops_telemetry`) **before** evaluating whether to send a Telegram alert.
- AIOps performs **diagnosis and alerting only** — never automated remediation.
- Never hardcode secrets; read credentials from `.env` (which is gitignored). Use the least-privilege `streamlit_ro` role for dashboard queries.
