# Building an Automated Stock Data Pipeline and Integrating AI for Analysis and Monitoring on Cloud Infrastructure

Undergraduate Graduation Thesis (IT Major, TDMU) — **Ha Phuc Tho**.

An end-to-end **Data Engineering, Cloud/DevOps, and Applied MLOps** platform that collects daily US stock market data, engineers technical indicators, compares custom-trained **XGBoost vs. LSTM (ONNX)** forecasting models without data leakage, visualizes results in **Streamlit + Plotly**, and monitors infrastructure health with an offline **Isolation Forest** AIOps loop.

> All AI components are custom-trained, in-house ML/DL models. No external hosted generative-AI/LLM APIs are used anywhere in this project.

---

## Core Capabilities

- **7-Ticker Quantitative ETL (`yfinance`):** Automated 5-year historical backfill and daily post-close batch for `AAPL`, `MSFT`, `NVDA`, `GOOGL`, `AMZN`, `META`, `TSLA` with Pandas cleaning, deduplication, and idempotent PostgreSQL UPSERTs.
- **Leakage-Free Feature Engineering:** Computes `SMA_20`, `EMA_12`, `EMA_26`, `RSI_14`, `MACD`, `MACD_Signal`, `BB_Upper`, `BB_Lower`, `return_1d`, `return_5d`, and `volume_change`. Daily runs read a 100-trading-day lookback from PostgreSQL so rolling indicators and 30-day LSTM windows compute cleanly without `NaN`s.
- **Offline GPU Training & Lightweight Serving:**
  - Trained offline on a local workstation (RTX 3050 GPU) with chronological Train/Validation/Test splits and train-only scaler fitting.
  - Compares **XGBoost** (`joblib`) vs. **LSTM** (PyTorch → exported to **ONNX**) on RMSE, MAE, MAPE, and Directional Accuracy.
  - Served in production on a 2 GB RAM EC2 `t3.small` using `onnxruntime` + `joblib` (zero `torch`/`tensorflow` footprint in production).
- **Offline AIOps Monitoring:** Samples host metrics (`psutil`), PostgreSQL diagnostic views (`pg_stat_activity`, `pg_stat_database`), and CloudWatch metrics; scores telemetry locally with **Isolation Forest**, logs every record to PostgreSQL, and dispatches structured **Telegram** alerts on anomalies (diagnosis/alerting only).

---

## Architecture: Tier 1 (Local MVP) vs. Tier 2 (AWS Cloud)

| Component | Tier 1 — Local MVP | Tier 2 — AWS Cloud |
|---|---|---|
| **Database** | Containerized PostgreSQL 15 (`docker-compose.yml`) | AWS RDS (PostgreSQL) in a Private Subnet (no NAT Gateway) |
| **Compute & Proxy** | Local Docker Compose | Single EC2 `t3.small` (2 GB RAM + 2–4 GB Swap) in Public Subnet + Nginx/Caddy (`80/443` → `8501`) |
| **Orchestration** | Cron | Apache Airflow (`LocalExecutor` / `SequentialExecutor`) |
| **Model Registry** | Local `./models/<version>/` Docker volume | AWS S3 (`s3://<bucket>/models/<version>/`) via EC2 IAM role |
| **Backups & Monitoring** | Local volume | Daily `pg_dump` → S3 (`backups/`) + CloudWatch Alarms + AIOps Isolation Forest → Telegram |

---

## Repository Layout

```text
stock-mlops-cloud/
├── .github/
│   └── copilot-instructions.md   # Binding architectural & anti-leakage guardrails
├── airflow/dags/                 # Tier 2 Airflow DAGs
├── docs/                         # Authoritative architecture docs (Overview_v3_EN.md / VI)
├── models/                       # Local versioned ONNX/joblib artifacts (Tier 1; binaries gitignored)
├── nginx/                        # Reverse proxy configuration (80/443 -> Streamlit 8501)
├── notebooks/                    # Exploratory & evaluation notebooks
├── sql/
│   └── init.sql                  # PostgreSQL schema & least-privilege streamlit_ro role
├── src/
│   ├── db.py                     # Shared SQLAlchemy engine & ticker config
│   ├── etl/pipeline.py           # yfinance extraction, Pandas cleaning, PostgreSQL UPSERT
│   ├── features/engineer.py      # Technical indicator computation (100-day lookback in daily mode)
│   ├── training/                 # Offline XGBoost, LSTM (PyTorch->ONNX), Isolation Forest training
│   ├── inference/                # Lightweight batch inference (onnxruntime + joblib)
│   ├── aiops/                    # Local Isolation Forest monitor & Telegram alerting
│   └── dashboard/                # Streamlit + Plotly dashboard (read-only DB role)
├── tests/                        # Unit & integration tests
├── docker-compose.yml            # Local Tier 1 orchestration
├── requirements-etl.txt          # Lightweight production dependencies (no torch/tensorflow)
├── requirements-train.txt        # Local GPU training dependencies
├── .env.example                  # Environment variable template
└── README.md
```

---

## Quick Start (Stage 1: Local PostgreSQL & ETL)

```bash
cp .env.example .env
docker compose up -d postgres --wait
python -m venv .venv
.\.venv\Scripts\pip install -r requirements-etl.txt

# 5-year historical backfill & feature engineering
python -m src.etl.pipeline --mode backfill
python -m src.features.engineer --mode backfill
```
