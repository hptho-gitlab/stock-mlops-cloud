# Automated Stock Data Pipeline & Applied MLOps / AIOps on AWS Cloud

**Undergraduate Graduation Thesis (IT Major — Thu Dau Mot University, TDMU)**  
**Author:** Ha Phuc Tho | **Focus:** Data Engineering · Cloud/DevOps · Applied MLOps

An end-to-end, self-hosted **Data Engineering, MLOps, and AIOps** platform that ingests daily US stock market OHLCV data for 7 high-liquidity tech tickers, engineers leakage-free technical indicators, benchmarks custom-trained **XGBoost vs. LSTM (ONNX)** forecasting models, serves predictions via a **Streamlit + Plotly** dashboard behind **Nginx**, orchestrates unattended workflows with **Apache Airflow**, and monitors infrastructure health using an offline **Isolation Forest** anomaly detector with structured **Telegram** alerting.

> **100% Custom-Trained In-House AI Constraint:** Every AI component in this repository (`XGBoost`, PyTorch `LSTM` exported to `ONNX`, and scikit-learn `Isolation Forest`) is trained, evaluated, versioned, and served in-house. **Zero** external hosted generative-AI / LLM APIs are called anywhere in the system.

---

## Table of Contents

1. [System Architecture](#1-system-architecture)
2. [Technology Stack](#2-technology-stack)
3. [Repository Structure](#3-repository-structure)
4. [Local Tier 1 MVP — Quick Start](#4-local-tier-1-mvp--quick-start)
5. [Model Benchmark: XGBoost vs. LSTM (ONNX)](#5-model-benchmark-xgboost-vs-lstm-onnx)
6. [Offline AIOps Monitoring & Incident Runbook](#6-offline-aiops-monitoring--incident-runbook)
7. [AWS Cloud Deployment Guide (Tier 2 Production)](#7-aws-cloud-deployment-guide-tier-2-production)
8. [Testing & Verification](#8-testing--verification)

---

## 1. System Architecture

### 1.1 Logical Data, MLOps & Offline AIOps Flow

```text
  [yfinance HTTPS API]  (7 locked US tickers: AAPL, MSFT, NVDA, GOOGL, AMZN, META, TSLA)
           │
           ▼
  [ETL Pipeline — src/etl/pipeline.py]
    • 5-year historical backfill (~1,250 trading days/ticker) + daily post-close batch
    • Pandas cleaning, dtype standardization, deduplication, idempotent PostgreSQL UPSERT
           │
           ▼
  [Feature Engineering — src/features/engineer.py]
    • Reads trailing 100 trading days from PostgreSQL (zero NaNs, zero look-ahead leakage)
    • Computes SMA_20, EMA_12, EMA_26, RSI_14, MACD, MACD_Signal, BB_Upper, BB_Lower,
      return_1d, return_5d, volume_change ──► UPSERT into stock_indicators
           │
           ├───────────────────────────── Offline GPU Workstation (RTX 3050) ──────────────┐
           │                             • Strict chronological Train / Val / Test split   │
           │                             • StandardScaler fit on TRAIN split ONLY          │
           │                             • XGBoost -> joblib | PyTorch LSTM -> ONNX        │
           │                             • Publish to ./models/v1/ & AWS S3 Registry       │
           ▼                                                                               │
  [Lightweight Batch Inference — src/inference/predict.py] ◄───────────────────────────────┘
    • Reconciles previous forecasts against actual market closes (abs_error, pct_error)
    • CPU-only serving via onnxruntime + joblib (NO torch/tensorflow on EC2)
    • Persists next-session predictions for both models into model_predictions
           │
           ▼
  [PostgreSQL 15 (Tier 1 Container / Tier 2 AWS RDS in Private Subnet)]
    ├── Read-Write Role ◄── Airflow DAGs (stock_daily_pipeline, aiops_health_monitor)
    └── Read-Only Role (streamlit_ro) ──► [Streamlit + Plotly] ◄── [Nginx :80] ◄── Browser

  [Parallel Offline AIOps Loop — src/aiops/monitor.py (every 5 min)]
    psutil (CPU/RAM/Disk) + PostgreSQL views (pg_stat_activity, pg_locks, pg_stat_database)
           ──► Local Isolation Forest scoring ──► ALWAYS log to aiops_telemetry first
           ──► If is_anomaly == True ──► Structured Markdown Alert via Telegram Bot API
```

### 1.2 Tier 1 (Local MVP) vs. Tier 2 (AWS Cloud Production)

| Layer | Tier 1 — Local Docker MVP | Tier 2 — AWS Cloud Production |
|---|---|---|
| **Database** | Containerized PostgreSQL 15 (`docker-compose.yml`, loopback `:5432`) | **AWS RDS (PostgreSQL)** in a **Private Subnet** (no public IP, **no NAT Gateway**) |
| **Compute** | Local workstation + Docker Compose | Single **AWS EC2 `t3.small`** (2 GB RAM + **2 GB Swap**) in Public Subnet |
| **Reverse Proxy** | Nginx (`localhost:8080` → internal `dashboard:8501`) | Nginx (`0.0.0.0:80` → internal `dashboard:8501`; port `8501` never exposed) |
| **Orchestration** | CLI / host scheduler | **Apache Airflow 2.10** (`SequentialExecutor`, `LOAD_EXAMPLES=False`, 1 worker) |
| **Model Registry** | Local `./models/v1/` & `./models/aiops/` volume | **AWS S3** (`s3://<bucket>/models/v1/`, `models/aiops/`) via EC2 IAM Role |
| **Backups** | Local `postgres_data/` volume | Automated `pg_dump -Fc` encrypted uploads to `s3://<bucket>/backups/` |
| **Monitoring** | Local `IsolationForest` + Streamlit AIOps tab | Airflow 5-min `aiops_health_monitor` DAG + CloudWatch CPU Alarms → Telegram |

---

## 2. Technology Stack

| Category | Technologies | Architectural Rationale |
|---|---|---|
| **Ingestion** | Python 3.11+, `yfinance` | Reliable quantitative OHLCV extraction for 7 US tech equities (`target_date` backfill & daily modes). |
| **Data Processing** | `pandas`, `numpy` | Vectorized cleaning, deduplication, and 18 stationary ML features (PySpark intentionally excluded at this scale). |
| **Forecasting ML/DL** | `xgboost`, `PyTorch` (offline), `scikit-learn` | Competing tabular (`XGBRegressor`) vs. sequence (`30-day LSTM`) models trained under identical chronological splits. |
| **Production Serving** | `onnxruntime`, `joblib` | Serves the LSTM in `<80 MB` RAM without installing `torch` (~2 GB) on EC2. |
| **AIOps Detection** | `scikit-learn` (`IsolationForest`), `psutil` | Unsupervised 7-feature anomaly scoring combining host metrics and RDS `pg_stat_*` views 100% inside the VPC. |
| **Database** | PostgreSQL 15 / AWS RDS, `SQLAlchemy 2`, `psycopg2` | Relational schema with idempotent `ON CONFLICT DO UPDATE` upserts and least-privilege `streamlit_ro` DB role. |
| **Visualization** | `Streamlit`, `Plotly`, `Nginx` | Candlesticks, Bollinger/SMA/EMA overlays, RSI/MACD subplots, XGBoost vs. LSTM tracking, and AIOps telemetry. |
| **Orchestration & Cloud** | `Apache Airflow`, `Docker Compose`, `boto3`, AWS (VPC, EC2, RDS, S3, IAM, CloudWatch) | Reproducible containerized deployment under strict 2 GB RAM & least-privilege network/IAM boundaries. |

---

## 3. Repository Structure

```text
stock-mlops-cloud/
├── .github/copilot-instructions.md   # Binding architectural & anti-leakage guardrails
├── .streamlit/config.toml            # Headless dark-theme Streamlit configuration
├── airflow/
│   └── dags/
│       ├── stock_daily_pipeline.py   # Weekday 22:00 UTC: ETL -> Inference -> S3 Sync
│       └── aiops_health_monitor.py   # Every 5 min: Isolation Forest -> DB -> Telegram
├── docs/
│   ├── Overview_v3_EN.md             # Authoritative system specification (English)
│   └── Overview_v3_VI.md             # Authoritative system specification (Vietnamese)
├── models/
│   ├── v1/                           # Versioned per-ticker ONNX + joblib + metadata + reports
│   │   ├── <TICKER>/                 # xgboost_model.joblib, lstm_model.onnx, feature_scaler.joblib
│   │   ├── evaluation_summary.csv    # Out-of-sample test metrics across all 7 tickers
│   │   └── evaluation_summary.md     # Formatted benchmark report
│   └── aiops/                        # isolation_forest.joblib baseline artifact
├── nginx/
│   ├── default.conf                  # Tier 1 local reverse proxy (:8080 -> dashboard:8501)
│   └── prod.conf                     # Tier 2 EC2 reverse proxy (:80 -> dashboard:8501, gzip, headers)
├── scripts/
│   └── setup_ec2.sh                  # Ubuntu 22.04/24.04 bootstrap (2 GB swap, Docker, Compose, Git)
├── sql/
│   └── init.sql                      # Schema (5 tables + indexes) & least-privilege streamlit_ro role
├── src/
│   ├── db.py                         # Shared SQLAlchemy engine (supports POSTGRES_* and RDS DB_*)
│   ├── etl/pipeline.py               # yfinance extraction, Pandas cleaning, OHLCV + daily feature refresh
│   ├── features/
│   │   ├── engineer.py               # Technical indicators with 100-day trailing lookback
│   │   └── model_features.py         # Torch-free stationary 18-feature builder shared by train & serve
│   ├── training/
│   │   ├── dataset.py                # Chronological 70/15/15 split & train-only StandardScaler
│   │   └── train.py                  # Offline GPU trainer (XGBoost + PyTorch LSTM -> ONNX export)
│   ├── inference/predict.py          # Lightweight CPU batch inference (joblib + onnxruntime)
│   ├── aiops/monitor.py              # psutil + pg_stat_* collector, Isolation Forest, Telegram alerter
│   ├── cloud/s3_sync.py              # AWS S3 Model Registry (--upload/--download) & pg_dump (--backup-db)
│   └── dashboard/app.py              # Read-only Streamlit + Plotly analytics & AIOps dashboard
├── tests/
│   ├── test_training_dataset.py      # Chronological split & zero-leakage scaler tests
│   ├── test_model_features.py        # Train/serve parity & zero-torch import enforcement
│   ├── test_aiops.py                 # Isolation Forest scoring, escaping, & token-safe alerting tests
│   └── test_cloud_and_dags.py        # Airflow DAG validation & mocked boto3 S3 sync tests
├── Dockerfile.dashboard              # Slim UI-only image (unprivileged uid 10001, no ML runtimes)
├── Dockerfile.airflow                # Lightweight Airflow 2.10 + requirements-etl.txt + pg_dump
├── docker-compose.yml                # Tier 1 local stack (Postgres + Dashboard + Nginx)
├── docker-compose.prod.yml           # Tier 2 EC2 stack (External RDS + Dashboard + Nginx + Airflow)
├── requirements-etl.txt              # Production ETL / Inference / AIOps / S3 dependencies (no torch)
├── requirements-dashboard.txt        # Minimal dashboard dependencies
├── requirements-train.txt            # Offline GPU workstation dependencies (PyTorch, ONNX, pytest)
└── .env.example                      # Complete Tier 1 + Tier 2 AWS/RDS/Airflow/Telegram template
```

---

## 4. Local Tier 1 MVP — Quick Start

### 4.1 Prerequisites
- **Docker Desktop** (with Docker Compose v2)
- **Python 3.11+** (optional NVIDIA GPU with CUDA for offline model retraining; pre-exported `v1` ONNX/joblib models work on any CPU)

### 4.2 Start the Local Stack & Backfill Data

```bash
# 1. Configure environment variables
cp .env.example .env

# 2. Launch containerized PostgreSQL 15, Streamlit Dashboard, and Nginx proxy
docker compose up -d --build

# 3. Create virtual environment & install lightweight production dependencies
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate
pip install -r requirements-etl.txt

# 4. Run 5-year historical OHLCV backfill & technical indicator computation
python -m src.etl.pipeline --mode backfill
python -m src.features.engineer --mode backfill

# 5. (Optional — Offline GPU Workstation Only) Retrain XGBoost & PyTorch LSTM -> ONNX
# pip install -r requirements-train.txt
# python -m src.training.train --version v1

# 6. Populate 60-day rolling out-of-sample predictions & error tracking
python -m src.inference.predict --mode backfill --days 60 --version v1

# 7. Train the healthy AIOps Isolation Forest baseline & run a live health check
python -m src.aiops.monitor --train-baseline
python -m src.aiops.monitor
```

Open **`http://localhost:8080`** (routed through Nginx → internal Streamlit `:8501`). PostgreSQL is bound strictly to `127.0.0.1:5432` and Streamlit connects exclusively via the read-only `streamlit_ro` role.

### 4.3 Daily Incremental Commands

```bash
# Daily OHLCV extraction + 100-day lookback indicator refresh
python -m src.etl.pipeline

# Reconcile yesterday's forecast error & generate next-business-day predictions
python -m src.inference.predict

# Sync artifacts to S3 (gracefully warns and exits 0 if S3_BUCKET_NAME is empty)
python -m src.cloud.s3_sync --upload
```

---

## 5. Model Benchmark: `XGBoost` vs. `LSTM (ONNX)`

### 5.1 Anti-Data-Leakage Protocol
- **Chronological Split Only:** `70% Train` | `15% Validation` | `15% Out-of-Sample Test` (`183` test sessions per ticker) — zero random shuffling.
- **Train-Only Scaling:** `StandardScaler` is fitted strictly on the `Train` split per ticker and applied unchanged to `Validation`, `Test`, and production inference.
- **Stationary Target & Shared Window:** Both models predict next-day return $r_{t+1} = \frac{C_{t+1} - C_t}{C_t}$ from 18 stationary features (price-to-MA ratios, Bollinger `%B` & width, `RSI_14`, normalized `MACD`, lagged returns, volume change) and reconstruct $\hat{C}_{t+1} = C_t (1 + \hat{r}_{t+1})$. For every test date $t$, `XGBoost` receives feature vector $x_t \in \mathbb{R}^{18}$ while `LSTM` receives the exact trailing window $X_{t-29:t} \in \mathbb{R}^{30 \times 18}$.

### 5.2 Out-of-Sample Test Split Results (`models/v1/evaluation_summary.md`)

| Ticker | Model | RMSE (USD) | MAE (USD) | MAPE (%) | Directional Accuracy (%) | Test Samples |
|---|---|---:|---:|---:|---:|---:|
| **AAPL** | `XGBoost` | **5.0975** | **3.7802** | **1.2121** | **51.91** | 183 |
| **AAPL** | `LSTM (ONNX)` | 5.1374 | 3.7934 | 1.2169 | 50.27 | 183 |
| **MSFT** | `XGBoost` | **9.9211** | **7.2234** | **1.6038** | 51.37 | 183 |
| **MSFT** | `LSTM (ONNX)` | 10.3610 | 7.5114 | 1.6724 | **54.64** | 183 |
| **NVDA** | `XGBoost` | **6.3791** | **4.5970** | **2.4031** | **47.54** | 183 |
| **NVDA** | `LSTM (ONNX)` | 6.8702 | 5.0279 | 2.6769 | 45.36 | 183 |
| **GOOGL** | `XGBoost` | **7.9499** | **5.5379** | **1.6654** | **49.73** | 183 |
| **GOOGL** | `LSTM (ONNX)` | 8.3492 | 5.8461 | 1.7523 | 49.18 | 183 |
| **AMZN** | `XGBoost` | **5.7409** | **4.1817** | **1.6596** | 46.99 | 183 |
| **AMZN** | `LSTM (ONNX)` | 5.8644 | 4.2366 | 1.6780 | **55.19** | 183 |
| **META** | `XGBoost` | **18.2587** | **13.0945** | **2.0907** | 50.27 | 183 |
| **META** | `LSTM (ONNX)` | 18.3420 | 13.2582 | 2.1142 | **51.37** | 183 |
| **TSLA** | `XGBoost` | **12.5729** | **9.1751** | **2.4348** | **52.46** | 183 |
| **TSLA** | `LSTM (ONNX)` | 13.1582 | 9.8584 | 2.6217 | 49.73 | 183 |
| **7-Ticker Avg** | **`XGBoost`** | **9.4172** | **6.7985** | **1.8671** | 50.04 | 1,281 |
| **7-Ticker Avg** | **`LSTM (ONNX)`** | 9.7261 | 7.0760 | 1.9618 | **50.82** | 1,281 |

**Key Findings:**
1. **Point-Error Precision (`XGBoost`):** Across daily tabular technical features (~900 training rows/ticker), regularized `XGBoost` achieves lower average **MAPE (`1.87%` vs. `1.96%`)** and **RMSE (`\$9.42` vs. `\$9.73`)**.
2. **Directional Signal (`LSTM`):** The 30-day rolling `LSTM` captures multi-week momentum regimes better on `AMZN` (`55.19%`), `MSFT` (`54.64%`), and `META` (`51.37%`), achieving a higher overall **Directional Accuracy (`50.82%` vs. `50.04%`)**.
3. **ONNX MLOps Payoff:** Exporting the trained PyTorch `LSTM` to `lstm_model.onnx` (~221 KB/ticker) lets EC2 serve both models side-by-side via `onnxruntime` + `joblib` without a ~2 GB PyTorch dependency.

---

## 6. Offline AIOps Monitoring & Incident Runbook

### 6.1 Telemetry & Unsupervised Detection (`src/aiops/monitor.py`)
Every 5 minutes (`aiops_health_monitor` DAG), the monitor samples 7 internal metrics **100% inside the VPC**:
- **Host/Container (`psutil`):** `cpu_percent`, `ram_percent`, `disk_percent`
- **PostgreSQL / AWS RDS Diagnostic Views (`pg_stat_activity`, `pg_locks`, `pg_stat_database`):** `db_active_connections`, `db_long_queries` (`> 30s`), `db_locks` (ungranted locks), `db_cache_hit_ratio`

Scoring & persistence workflow:
1. Score the 7-feature vector locally with `models/aiops/isolation_forest.joblib` (`anomaly_score = -decision_function(x)`; `> 0` indicates an anomaly) and attach rule-based z-score diagnostics (`>= 3.0 sigma` or hard thresholds).
2. **Write-before-branch guarantee:** Every sample (healthy or anomalous) is persisted to `aiops_telemetry` **first**, ensuring complete dashboard auditability.
3. **Structured Telegram Alert:** Only when `is_anomaly == True`, a Markdown alert containing `anomaly_score` and offending metrics is POSTed to the Telegram Bot API (bot token is scrubbed from any exception logs).

To test anomaly detection and alerting end-to-end:
```bash
python -m src.aiops.monitor --simulate-anomaly
```

### 6.2 Incident Response Runbook (Diagnosis & Alerting Only — No Auto-Remediation)
1. **Triage Alert:** Inspect the Telegram alert (`anomaly_score`, offending CPU/RAM/Disk or RDS connections/locks) and verify the spike timeline on the Dashboard's **System Health & AIOps** tab.
2. **Inspect Host & Database:** SSH into EC2 (`free -h`, `docker stats`) and query `pg_stat_activity` on RDS for runaway queries or lock contention.
3. **Contain Suspected Compromise:** Restrict the EC2 Security Group inbound rules to the admin IP only (temporarily closing port `80/443`).
4. **Rotate Credentials:** Rotate `.env` database passwords, `TELEGRAM_BOT_TOKEN`, and any workstation IAM keys if exposure is suspected.
5. **Recover Data & Models:** Restore RDS/PostgreSQL from the latest encrypted S3 dump (`s3://<bucket>/backups/`) via `pg_restore` and pull a pinned, verified model version (`python -m src.cloud.s3_sync --download --version v1`).

---

## 7. AWS Cloud Deployment Guide (Tier 2 Production)

### 7.1 AWS Network & Security Architecture (Zero NAT Gateway)
1. **VPC & Subnets:**
   - **Public Subnet:** Single Ubuntu 22.04/24.04 **EC2 `t3.small`** (2 GB RAM + 2 GB Swap via `scripts/setup_ec2.sh`).
   - **Private Subnets:** **AWS RDS for PostgreSQL 15** (`db.t3.micro` / `db.t4g.micro`, *Public access = No*). Because RDS requires zero outbound internet access, **no NAT Gateway** is needed.
2. **Security Groups (Strict Allow-List):**
   - `ec2-stock-mlops-sg`: Inbound `TCP 80` (and `443` if TLS configured) from `0.0.0.0/0`; Inbound `TCP 22` from **`<YOUR_ADMIN_IP>/32` only** (`8501` and `8080` are **never** opened publicly).
   - `rds-stock-mlops-sg`: Inbound `TCP 5432` from **`ec2-stock-mlops-sg` only**.
3. **S3 Bucket & Least-Privilege EC2 IAM Role:**
   - Create private bucket `s3://<S3_BUCKET_NAME>` (SSE-S3 encryption enabled, Block Public Access ON).
   - Attach an IAM Instance Profile to EC2 granting `s3:ListBucket` on `<S3_BUCKET_NAME>` and `s3:GetObject`, `s3:PutObject` scoped strictly to `arn:aws:s3:::<S3_BUCKET_NAME>/models/*` and `arn:aws:s3:::<S3_BUCKET_NAME>/backups/*`, plus `cloudwatch:GetMetricStatistics` (optional CloudWatch CPU alarm correlation).

### 7.2 Publish Trained Artifacts from Workstation to S3

On your local training workstation (with minimal IAM credentials configured in `.env`):

```bash
python -m src.cloud.s3_sync --upload --version v1
```

### 7.3 Bootstrap EC2 & Launch Production Stack

SSH into the Ubuntu EC2 instance and run:

```bash
# 1. Clone repository & run idempotent EC2 bootstrap (2 GB swap + Docker + Compose + Git)
git clone <YOUR_REPO_URL> stock-mlops-cloud
cd stock-mlops-cloud
chmod +x scripts/setup_ec2.sh
sudo ./scripts/setup_ec2.sh
newgrp docker

# 2. Configure production .env (set RDS DB_HOST/DB_USER/DB_PASSWORD, S3_BUCKET_NAME, TELEGRAM_*)
# Leave AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY empty on EC2 so boto3 uses the IAM Role!
cp .env.example .env
nano .env

# 3. Initialize schema & least-privilege streamlit_ro role on AWS RDS
set -a && source .env && set +a
PGPASSWORD="${DB_PASSWORD}" psql -h "${DB_HOST}" -p "${DB_PORT}" -U "${DB_USER}" -d "${DB_NAME}" -f sql/init.sql
# Update streamlit_ro password on RDS to match STREAMLIT_DB_PASSWORD in .env:
PGPASSWORD="${DB_PASSWORD}" psql -h "${DB_HOST}" -p "${DB_PORT}" -U "${DB_USER}" -d "${DB_NAME}" \
  -c "ALTER ROLE ${STREAMLIT_DB_USER} WITH PASSWORD '${STREAMLIT_DB_PASSWORD}';"

# 4. Pull versioned models from S3 & launch production containers (Nginx + Dashboard + Airflow)
docker compose -f docker-compose.prod.yml up -d --build

# 5. Seed initial 5-year historical backfill, predictions, and AIOps baseline into RDS (one-time)
docker exec stock_mlops_airflow_prod python -m src.etl.pipeline --mode backfill
docker exec stock_mlops_airflow_prod python -m src.features.engineer --mode backfill
docker exec stock_mlops_airflow_prod python -m src.inference.predict --mode backfill --days 60 --version v1
docker exec stock_mlops_airflow_prod python -m src.aiops.monitor --train-baseline
docker exec stock_mlops_airflow_prod python -m src.cloud.s3_sync --upload
```

### 7.4 Accessing Production Services & Backups
- **Public Streamlit Dashboard (via Nginx `:80`):** `http://<EC2_PUBLIC_IP>` (`http://<EC2_PUBLIC_IP>/healthz` returns `OK`).
- **Airflow Web UI (Loopback-Protected via SSH Tunnel):**
  ```bash
  ssh -i your-key.pem -L 8080:127.0.0.1:8080 ubuntu@<EC2_PUBLIC_IP>
  ```
  Then open `http://localhost:8080` locally to inspect `stock_daily_pipeline` (`0 22 * * 1-5` UTC) and `aiops_health_monitor` (`*/5 * * * *`).
- **Encrypted RDS Backup to S3 (`backups/`):**
  ```bash
  docker exec stock_mlops_airflow_prod python -m src.cloud.s3_sync --backup-db
  ```

---

## 8. Testing & Verification

Run the complete unit test suite (anti-leakage dataset splits, train/serve feature parity, zero-PyTorch production import guard, Isolation Forest AIOps & Telegram token-leak protection, Airflow DAG schedules/dependencies, and mocked `boto3` S3 sync):

```bash
pytest -v
```
