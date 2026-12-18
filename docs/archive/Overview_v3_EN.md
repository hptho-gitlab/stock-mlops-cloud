# 📘 Master Project Overview — Context Provider Document (v3, English)

**Purpose of this document:** This is the authoritative context reference for this project. Any AI model, collaborator, or reviewer reading this must be able to fully reconstruct the project's scope, architecture, constraints, and roadmap without needing additional clarification. Treat every statement below as a **binding project constraint**, not a suggestion. This version (v3) supersedes all earlier versions; any earlier guidance that conflicts with it is void.

---

## 1. Project Metadata

| Field | Value |
|---|---|
| **Project Title** | Building an Automated Stock Data Pipeline and Integrating AI for Analysis and Monitoring on Cloud Infrastructure |
| **Author** | Ha Phuc Tho — Final-year IT student, TDMU (Thu Dau Mot University) |
| **Document Type** | Graduation Thesis (Undergraduate, IT major) |
| **Career Target** | Data Engineer / Cloud Engineer |
| **Core Focus** | Data Engineering, Cloud/DevOps, and Applied MLOps. The AI layer consists exclusively of **custom-trained Machine Learning / Deep Learning models** that are trained, evaluated, packaged, versioned, and served by the author inside the system. |
| **Explicit Constraint on AI Usage** | ✅ **Required:** In-house training, evaluation, packaging, versioning, and serving of custom ML/DL models for two purposes only: (1) stock price forecasting with a quantitative model comparison (XGBoost vs. LSTM), and (2) AIOps infrastructure anomaly detection (Isolation Forest). <br>❌ **Prohibited:** Calling ANY external third-party hosted generative-AI or text-generation API (of any vendor) for any purpose, and any text-instruction-based model interaction for market analysis or AIOps. No AI-provider API keys exist in this project. Any suggestion to replace a custom-trained model with a hosted external AI service is out of scope and must be rejected. |

---

## 2. Problem Statement & Proposed Solution

### Problem
Retail investors and students studying financial markets lack access to a transparent, self-hosted, automated pipeline that collects daily stock market data, cleans it reliably, derives technical indicators, and produces measurable, reproducible forecasts — without relying on opaque third-party dashboards or manual spreadsheet work. Raw price data alone is insufficient for decision-making, and a forecast is only credible when it is compared against a baseline and evaluated with proper time-series discipline (no data leakage). Separately, most student-built data projects stop at "a notebook that works on my laptop" and never address production concerns: containerization, cloud deployment, network security, model deployment and versioning (MLOps), disaster recovery, or infrastructure health monitoring.

### Solution
Build an end-to-end, cloud-deployed data + MLOps pipeline that:

1. **Extracts** US stock market OHLCV data for 7 high-liquidity tech tickers (`AAPL`, `MSFT`, `NVDA`, `GOOGL`, `AMZN`, `META`, `TSLA`) via the `yfinance` HTTPS API — a one-time 5-year historical backfill, then an automated daily batch after the US market close.
2. **Transforms** the raw data with Pandas (cleaning, deduplication, dtype standardization) and performs **feature engineering** (SMA, EMA, RSI, MACD, Bollinger Bands, lagged returns, volume change).
3. **Trains offline** (on the author's local workstation GPU, RTX 3050) two competing forecasting models on the exact same dataset — **XGBoost** (tree-based tabular baseline) and **LSTM** (PyTorch sequence model) — using a strictly chronological split and train-only scaler fitting.
4. **Evaluates** both models quantitatively (RMSE, MAE, MAPE, Directional Accuracy) and **packages** them (LSTM → ONNX; XGBoost + scalers → `joblib`), loading versioned artifacts from a local `./models/` volume in Tier 1 and publishing them to an **S3-based Model Registry** in Tier 2.
5. **Serves** the models in production through lightweight daily batch inference on EC2 (`onnxruntime` + `joblib`, no heavy DL framework installed), loading predictions and actual-vs-predicted error tracking into PostgreSQL.
6. **Visualizes** prices, indicators, forecast overlays, model error history, and system health via a live Streamlit + Plotly dashboard.
7. **Runs unattended** on a fixed daily schedule.
8. **Is deployed with production-grade security** (VPC segmentation, IAM least privilege, secret management, automated backups, monitoring/alerting).
9. **Detects infrastructure anomalies** with an unsupervised **Isolation Forest** (scikit-learn) trained on normal operating behavior, using 100% internal telemetry (host/container metrics, CloudWatch metrics, PostgreSQL diagnostic views), and alerts the admin via Telegram.

### Why This Matters (Positioning)
This project demonstrates **Data Engineer / Cloud Engineer competencies extended with applied MLOps**. The differentiator versus a typical student project is the combination of genuine, custom-trained models with infrastructure discipline: leakage-free time-series modeling, a rigorous model comparison, ONNX-based lightweight serving under a tight RAM budget, a versioned model registry on S3, Docker isolation, VPC segmentation, IAM least privilege, automated backups, and an AIOps loop that keeps all telemetry inside the VPC. The AI is a first-class, in-house engineering deliverable — not a consumed external service.

---

## 3. System Architecture (ETL, MLOps & Cloud Flow)

### 3.1 Logical Data & MLOps Flow

**(a) Daily Production Flow — ETL + Feature Engineering + Batch Inference + Registry/Backup + Dashboard**

```
                 [yfinance API]  (HTTPS — 7 tickers: AAPL, MSFT, NVDA,
                       │          GOOGL, AMZN, META, TSLA)
                       ▼
        [Extractor — Python]  ── initial 5-year backfill (~1,250 days/ticker)
                       │         + daily batch after US close
                       │         (supports target_date parameter for backfill/testing)
                       ▼
                raw OHLCV data
                       │
                       ▼
    [Transformer — Pandas]  clean → dedupe → standardize dtypes
                        │
                        ▼
    [Loader — psycopg2/SQLAlchemy] ──► [PostgreSQL]  (upsert new-day clean OHLCV)
                        │
                        ▼
    [Read trailing lookback window FROM PostgreSQL]
       last 60–100 trading days per ticker (warm-up history, not only today's row)
                        │
                        ▼
    [Feature Engineering — Pandas]  SMA, EMA, RSI, MACD, Bollinger Bands,
                        │            lagged returns, volume change
                        │            (computed over the full window → no NaNs
                        │             for the latest day; only new rows persisted)
                        ▼
    [Loader] ──► [PostgreSQL]  (indicators for the new trading day)
                        │
                        ▼
    [Batch Inference — onnxruntime + joblib]
         ▲              │  1. load versioned artifacts (Tier 1: local ./models/
         │              │     Docker volume; Tier 2: pulled from S3 registry)
         │              │  2. apply TRAIN-fitted scalers (joblib)
         │              │  3. XGBoost (joblib) on the latest feature row
         │              │     + LSTM (ONNX) on the exact last 30 trading-day sequence
         │              ▼
         │     predictions (XGBoost & LSTM) + actual-vs-predicted error tracking
         │              │
         │              ▼
  [Model artifacts]              [PostgreSQL]  ◄── read-only queries ──┐
   Tier 1: ./models/ volume      (predictions, eval metrics,           │
   Tier 2: S3 Model Registry      AIOps telemetry)             [Streamlit + Plotly Dashboard]
           s3://<bucket>/models/
                                       │                      ──► End User (Browser, 80/443)
                                       ▼
                    [Backup Job] ── pg_dump ──► [AWS S3 — DB Backups] (Tier 2)
```

**(b) Offline Local GPU Training & Evaluation Loop (author's workstation, RTX 3050 — NOT on EC2)**

```
 [PostgreSQL / exported OHLCV + indicators dataset]
                       │
                       ▼
        [Chronological Split — Train | Validation | Test]
        (NO random shuffling; time order strictly preserved)
                       │
                       ▼
        [Fit MinMaxScaler / StandardScaler on TRAIN split ONLY]
        (apply fitted scaler to Validation and Test — no future leakage)
                       │
          ┌────────────┴─────────────┐
          ▼                          ▼
 [XGBoost — tabular features]   [LSTM — PyTorch, GPU,
  (tree-based ML baseline)       rolling window e.g. 30 trading days]
          │                          │
          └────────────┬─────────────┘
                       ▼
        [Evaluation on identical Test set]
        RMSE · MAE · MAPE · Directional Accuracy
                       │
                       ▼
        [Package]  LSTM ──► ONNX (.onnx)
                   XGBoost + scalers ──► joblib (.joblib)
                       │
                       ▼
         [Tier 1: copy versioned artifacts + metrics ──► ./models/<version>/
                  (local Docker volume mounted into the inference container)]
         [Tier 2: publish the same artifacts ──► AWS S3 Model Registry
                  s3://<bucket>/models/<version>/]
                        │
                        ▼
         (production daily pipeline loads the approved version)
```

**(c) Parallel AIOps Flow — Isolation Forest → Telegram Webhook (100% inside the VPC)**

```
 [psutil — host/container CPU, RAM, disk]   [AWS CloudWatch — EC2 CPU (+ RAM/Disk
                                                 via optional Agent)]
                   │                                  │
                   │     [PostgreSQL diagnostic views: pg_stat_activity,
                   │      pg_stat_database — active connections,
                   │      long-running queries, locks]
                   │                  │               │
                   └──────────────────┼───────────────┘
                                      ▼
                    [AIOps Monitor — Python, periodic]
                       feature vector from internal telemetry
                                      │
                                      ▼
                  [Isolation Forest — scikit-learn, trained on
                   normal operating behavior, runs LOCALLY in container]
                                      │
                                      ▼
                      anomaly_score  vs.  threshold  →  is_anomaly flag
                                       │
                                       ▼
                    [Write EVERY record to PostgreSQL — ALWAYS, before branching:
                     telemetry features + anomaly_score + is_anomaly]
                                       │              └──► Streamlit dashboard:
                                       │                   full AIOps anomaly history
           (or CloudWatch Alarm fires) │
                                       ▼
                             is_anomaly == true?
                        ┌──────no──────┴──────yes──────┐
                        ▼                              ▼
                 (no alert; continue           [Structured Alert: anomaly_score
                  next sampling cycle)          + offending CPU/RAM/DB metrics]
                                                        │
                                                        ▼
                                          [Telegram Webhook] ──► Admin
                                          (diagnosis/alerting only; recovery
                                           follows the documented Runbook)
```

### 3.2 Orchestration Layer
- **Daily batch (ETL → Feature Engineering → Batch Inference → Load → Backup)** is triggered by **cron (Tier 1)** and then by **Apache Airflow (Tier 2)** as a single DAG, never by manual execution. Airflow runs with a minimal executor (`LocalExecutor` or `SequentialExecutor`) to protect the 2 GB RAM budget. At the start of the inference task, model artifacts are loaded from the local `./models/` Docker volume (Tier 1) or pulled from the S3 Model Registry (Tier 2). Before feature engineering, the DAG reads the trailing lookback window from PostgreSQL (see 3.4 #14).
- **Model training is NOT orchestrated on EC2.** It is an offline, manually initiated workflow on the author's local GPU workstation; only the resulting versioned artifacts are handed to production (local `./models/` volume in Tier 1; S3 Model Registry in Tier 2).
- **AIOps anomaly detection** runs continuously/periodically (a lightweight scheduled loop in its own container) independent of the daily batch schedule, and is additionally reinforced by **AWS CloudWatch Alarms** (EC2 CPU thresholds; RAM/Disk only via the optional CloudWatch Agent) as a second detection path. Either path leads to the same Telegram alert dispatch.

### 3.3 Physical / Cloud Deployment Flow

```
                           ┌──────────────────────────────────────────────────────────────────────────────┐
                           │                                  AWS VPC                                     │
                           │                                                                              │
Internet ──HTTPS───►       │  Public Subnet                                                               │
(80/443 → Nginx/Caddy;     │  ┌────────────────────────────────────────────────────────────────────────┐  │
 22 → author IP only)      │  │ EC2 Instance (t3.small, 2 GB RAM + 2–4 GB Swap)                        │  │
                           │  │ Docker Compose — internal bridge network                               │  │
                           │  │                                                                        │  │
                           │  │ ┌──────────────────────┐        ┌──────────────────────────────┐       │  │
                           │  │ │ Nginx / Caddy        │ :8501  │ Streamlit + Plotly Dashboard │       │  │
                           │  │ │ reverse proxy 80/443 ├───────►│ (internal port 8501 only)    │       │  │
                           │  │ └──────────────────────┘        └──────────────┬───────────────┘       │  │
                           │  │                                                                        │  │
                           │  │ ┌──────────────────────┐        ┌──────────────────────────────┐       │  │
                           │  │ │ Extractor / ETL      │        │ Apache Airflow (Tier 2)      │       │  │
                           │  │ │ + Batch Inference    │        │ LocalExecutor/SequentialExec.│       │  │
                           │  │ │ (onnxruntime, joblib,│        └──────────────────────────────┘       │  │
                           │  │ │  XGBoost)            │                                               │  │
                           │  │ └──────────┬───────────┘        ┌──────────────────────────────┐       │  │
                           │  │            │                    │ AIOps Monitor                │       │  │
                           │  │            │                    │ (Isolation Forest + psutil)  │       │  │
                           │  │            │                    └──────────────────────────────┘       │  │
                           │  │ Tier 1: ./models/ volume  |  Tier 2: S3 Model Registry via IAM role    │  │
                           │  └────────────┬───────────────────────────────────────────────────────────┘  │
                           │               │ (internal VPC route, no NAT)                                 │
                           │  Private Subnet ▼                                                            │
                           │  ┌────────────────────────────────────────────────────────────────────────┐  │
                           │  │ AWS RDS (PostgreSQL)                                                   │  │
                           │  │ — OHLCV + indicators, predictions, eval metrics,                       │  │
                           │  │   AIOps telemetry + anomaly history                                    │  │
                           │  │ — no public endpoint, no internet egress, no NAT Gateway               │  │
                           │  │ — 5432 allowed from EC2 Security Group only                            │  │
                           │  │ — least-priv. PG roles (RW: ETL/Infer/AIOps; RO: Streamlit)            │  │
                           │  └────────────────────────────────────────────────────────────────────────┘  │
                           │                                                                              │
                           │  [AWS CloudWatch] ── EC2 CPU metrics / alarms ──► AIOps Monitor              │
                           └──────────────────────────────────────────────────────────────────────────────┘
                             │                         │
                             ▼ (daily, IAM role)       ▼ (alerts, outbound HTTPS)
            [AWS S3]                       [Telegram Webhook] ──► Admin
             ├─ DB Backups (pg_dump): backups/
             └─ Model Registry: s3://<bucket>/models/  (Tier 2: versioned ONNX + joblib
                artifacts pulled by EC2 for inference)

   Offline (outside AWS): author's local workstation (RTX 3050) trains models.
   Tier 1: artifacts are copied into the EC2 ./models/ Docker volume (no AWS keys needed).
   Tier 2: artifacts are published to the S3 Model Registry and pulled via the IAM role.
   Outbound from EC2 is used only for: yfinance (HTTPS), S3, CloudWatch, Telegram.
```

### 3.4 Key Architectural Decisions (must be preserved by any future contributor/AI)
1. **Database isolation via AWS RDS in a Private Subnet**, not a self-hosted Postgres in a "private" Docker network. RDS never needs outbound internet, so **no NAT Gateway** is required — real network segmentation at zero NAT cost/complexity.
2. **All other services** (Extractor/ETL + Batch Inference, Airflow, Streamlit, AIOps Monitor) run as Docker containers on a **single EC2 `t3.small` in the Public Subnet**, communicating over an internal Docker bridge network.
3. **All AI is custom-trained, in-house ML/DL.** Forecasting = XGBoost vs. LSTM; AIOps = Isolation Forest. **No external hosted AI/text-generation API of any kind** is called, and no such API key exists.
4. **Train offline, serve lightweight.** Training happens on the author's local RTX 3050 GPU. The LSTM is exported to **ONNX** and executed via `onnxruntime`; XGBoost and scalers are persisted with `joblib`. **PyTorch/TensorFlow must NOT be installed in the EC2 production container.**
5. **S3 serves a dual role (Tier 2):** daily database backup destination and a **versioned Model Registry** (`s3://<bucket>/models/`), accessed only through the EC2 IAM role. In **Tier 1**, the pipeline loads exported artifacts from a local Docker volume (`./models/`), so EC2 needs no static AWS keys in `.env`. In both tiers the pipeline uses a pinned, versioned artifact set — never "latest unverified".
6. **Anti-data-leakage discipline is mandatory:** chronological Train/Validation/Test split only (never random shuffling); `MinMaxScaler`/`StandardScaler` fitted strictly on the training split; rolling-window sequences and lag features must only use past information; both models are compared on the identical test set.
7. **EC2 memory discipline (2 GB RAM):** add **2–4 GB Swap**, use `onnxruntime` for inference, run Airflow with `LocalExecutor`/`SequentialExecutor`, and avoid concurrent heavy tasks to prevent OOM kills.
8. **Offline AIOps:** Isolation Forest runs 100% locally in an EC2 container. Because RDS exposes no local `/var/log` files, database health is read from PostgreSQL diagnostic views (`pg_stat_activity`, `pg_stat_database`). No internal metric or log leaves the VPC except the structured Telegram alert.
9. **PySpark is explicitly excluded.** Data volume (7 tickers × daily OHLCV) does not justify distributed processing; Pandas is sufficient.
10. **No real-time streaming.** Daily batch only.
11. **Primary extraction is API-based** (`yfinance`). Web scraping (Selenium/BeautifulSoup) is a Tier 3 optional fallback only, never the primary path.
12. **Quantitative data only.** There is no text/qualitative data ingestion and no sentiment analysis of any kind.
13. **AIOps performs diagnosis/alerting only** — no automated remediation.
14. **Trailing lookback window for daily runs:** the daily batch must NOT compute indicators from a single new row. Feature Engineering and Batch Inference first read the required trailing history from PostgreSQL (e.g., the last 60–100 trading days per ticker), so rolling indicators (SMA, EMA, RSI, MACD, Bollinger Bands) compute without NaNs for the latest day and the LSTM always receives an exact 30-trading-day input sequence. Only the new trading day's rows are persisted.

---

## 4. Exact Technology Stack

| Category | Tool(s) | Notes |
|---|---|---|
| **Extraction — Quantitative** | Python, `yfinance` (HTTPS API) | 7 tickers: AAPL, MSFT, NVDA, GOOGL, AMZN, META, TSLA. 5-year initial backfill (~1,250 trading days/ticker) + daily batch after US close; `target_date` parameter for backfill/testing. Selenium/BeautifulSoup reserved as Tier 3 fallback only. |
| **Transformation** | Pandas | Cleaning, dedup, dtype standardization. PySpark explicitly excluded. |
| **Feature Engineering** | Pandas (+ TA computation: SMA, EMA, RSI, MACD, Bollinger Bands, lagged returns, volume change) | Executed inside the Transform layer; computed from cleaned OHLCV only. |
| **ML — Tabular Model** | XGBoost | Tree-based baseline / tabular champion; persisted via `joblib`. |
| **ML — Deep Learning (training)** | PyTorch (**local workstation only**, RTX 3050 GPU) | LSTM with rolling window (e.g., 30 trading days). NOT installed on EC2. |
| **ML — Serving** | ONNX + `onnxruntime` (EC2); `joblib` | LSTM exported to ONNX; XGBoost + scalers loaded via `joblib`. Lightweight CPU batch inference. |
| **ML — Preprocessing/Evaluation** | scikit-learn (`MinMaxScaler`/`StandardScaler`, metrics) | Scalers fit on training split only. Metrics: RMSE, MAE, MAPE, Directional Accuracy. |
| **Model Registry** | Tier 1: local Docker volume (`./models/`); Tier 2: AWS S3 (`s3://<bucket>/models/`) | Versioned ONNX/joblib artifacts + evaluation metadata. Tier 1 needs no AWS credentials; Tier 2 reuses the S3 bucket alongside DB backups via the EC2 IAM role. |
| **AI — AIOps Anomaly Detection** | scikit-learn `IsolationForest`, `psutil`, PostgreSQL views (`pg_stat_activity`, `pg_stat_database`), CloudWatch metrics | Unsupervised, trained on normal behavior; runs locally in container; no external calls other than Telegram alerting. |
| **Storage (Database)** | PostgreSQL — containerized (Tier 1) → AWS RDS (Tier 2) | OHLCV + indicators, XGBoost/LSTM predictions, evaluation/tracking metrics, AIOps telemetry & anomaly logs. |
| **Visualization** | Streamlit + Plotly | Candlestick/price charts, indicators, XGBoost vs. LSTM overlays, historical RMSE/MAE/MAPE tracking, AIOps health status. |
| **Orchestration** | Cron (Tier 1) → Apache Airflow (Tier 2, `LocalExecutor`/`SequentialExecutor`) | Cron validates logic first; Airflow orchestrates ETL → inference → load → backup. |
| **Containerization** | Docker, Docker Compose | Extractor/ETL + Batch Inference, Airflow, Streamlit, AIOps Monitor, Nginx/Caddy reverse proxy (and Postgres in Tier 1). |
| **Cloud / Compute** | AWS EC2 `t3.small` (2 GB RAM) + 2–4 GB Swap | Single instance hosts all non-DB containers. |
| **Cloud / Database** | AWS RDS (PostgreSQL) | Private subnet, no public endpoint. |
| **Cloud / Storage** | AWS S3 | Daily DB backups (`backups/`) + versioned Model Registry (`models/`) — Tier 2. |
| **Security — Network** | AWS VPC, Security Groups, Public/Private subnet split | 80/443 public (Nginx/Caddy reverse proxy → Streamlit `8501`); 22 author IP only; 5432 from EC2 SG only. No NAT Gateway. |
| **Security — Secrets** | `.env` files + `.gitignore` | DB credentials, Telegram Bot Token, AWS config. No hardcoded secrets. |
| **Security — Access** | IAM (least-privilege roles) | EC2 → S3 read/write on `backups/` + `models/` (Tier 2). EC2 → RDS is controlled by Security Group + PostgreSQL roles, not IAM database auth. |
| **Monitoring** | AWS CloudWatch (EC2 CPU natively + Alarms) | Tier 2; second detection path and telemetry source. RAM/Disk are not native EC2 metrics: collected locally via `psutil` or optionally via the CloudWatch Agent. |
| **Alerting** | Telegram Webhook | Structured anomaly alerts (score + offending metrics). |
| **CI/CD (optional)** | GitHub Actions | Tier 3 only. |
| **Version Control** | Git / GitHub | `.env`, credentials, and `.pem` keys excluded via `.gitignore`; large model binaries live in S3, not Git. |

---

## 5. Security & Compliance (Defense in Depth)

### 5.1 Network Layer
- **VPC segmentation:**
  - Public subnet → single EC2 `t3.small` (Extractor/ETL + Batch Inference, Airflow, Streamlit, AIOps Monitor containers).
  - Private subnet → AWS RDS (PostgreSQL): no public endpoint, **no NAT Gateway** (RDS needs no outbound internet).
- **Security Groups (strict allow-list):**
  - Inbound **80/443** — open to the internet, terminated/routed by a lightweight reverse-proxy container (**Nginx** or **Caddy**) to Streamlit's internal port `8501`; port 8501 itself is never exposed publicly.
  - Inbound **22 (SSH)** — restricted to the author's known IP only.
  - Inbound **5432** — restricted to the EC2 instance's Security Group only; never `0.0.0.0/0`.
  - Outbound HTTPS from EC2 — required only for `yfinance`, S3, CloudWatch, and Telegram; no inbound path is opened as a result.
- **Docker internal networking:** containers talk over an internal bridge network; database ports are not published to the host where avoidable.

### 5.2 Identity & Access
- **IAM roles with least privilege:**
  - EC2 instance role (**applied in Tier 2**, together with the S3 Model Registry): **read/write on the designated S3 bucket only**, covering DB backups (`backups/`) and the Model Registry (`models/`); scope policies to these prefixes. In Tier 1, models are read from the local `./models/` volume and no AWS keys are stored in `.env`.
  - **EC2 → RDS access control is network-level plus database-level, not IAM database authentication:** RDS isolation is enforced by the Security Group (port 5432 from the EC2 SG only) combined with **least-privilege PostgreSQL roles** whose credentials live in `.env`: a read-write role for ETL / Batch Inference / AIOps, and a **read-only role for Streamlit**. The EC2 IAM role is additionally limited to the CloudWatch read access AIOps needs.
  - Model training workstation uses a separate, minimal credential limited to writing `models/` artifacts.
  - No long-lived root/admin AWS credentials inside any container or script.

### 5.3 Data Leakage Prevention
- **Secret management:** DB credentials, Telegram Bot Token, and AWS configuration are stored in `.env` files. There are no third-party AI provider keys in this project.
- **`.gitignore` enforcement:** `.env`, `*.pem`, and any credential files are excluded from version control.
- **HTTPS enforcement:** all external traffic (`yfinance`, S3, Telegram, dashboard access) uses HTTPS/TLS.
- **100% local, offline ML inference:** XGBoost, LSTM (ONNX), and Isolation Forest all execute inside the EC2 containers. No market-derived features, predictions, DB metrics, or logs are ever sent to an external AI provider.
- **AIOps data boundary:** telemetry (`psutil`, CloudWatch, PostgreSQL diagnostic views) stays inside the VPC; the only outbound transmission is the structured alert to the Telegram webhook.
- **Model-integrity hygiene:** only artifacts from the project's own model store are loaded (local `./models/` volume in Tier 1, S3 Model Registry in Tier 2); in Tier 2 the IAM policy limits access to the `models/` prefix.
- **Statistical (ML) leakage prevention:** chronological splits and train-only scaler fitting (see 3.4 #6).

### 5.4 Backup & Recovery
- **Automated daily database backups:** `pg_dump` (or RDS automated snapshots) → AWS S3. Scope includes OHLCV, indicators, predictions, evaluation metrics, and AIOps telemetry/anomaly logs.
- **Model Registry durability (Tier 2):** versioned ONNX/joblib artifacts in S3 allow rollback to a prior model version (in Tier 1, prior versions are kept in `./models/<version>/` and on the author's workstation).
- **Recovery objective:** restore the database to the most recent daily state after data loss, corruption, or ransomware-style incidents, and redeploy a known-good model version.

### 5.5 Incident Response (AIOps-Assisted, Documentation-Level, Not Live-Simulated)
- **Monitoring:** `psutil` (host/container CPU, RAM, Disk), CloudWatch (EC2 CPU natively; RAM/Disk only if the optional CloudWatch Agent is installed), and PostgreSQL diagnostic views are sampled continuously.
- **Detection & logging:** the Isolation Forest scores each telemetry vector. **Every record — normal or anomalous — is written to PostgreSQL first** (features + `anomaly_score` + `is_anomaly` flag), so the Streamlit dashboard can show the full AIOps anomaly history. Only after logging, a score beyond the threshold (`is_anomaly = true`) — or a CloudWatch Alarm — triggers the Telegram alert.
- **Alerting:** the AIOps script dispatches a structured message via Telegram Webhook containing the anomaly score and the offending CPU/RAM/DB metrics (e.g., active connections, long-running queries, locks).
- **Scope limit:** diagnosis/alerting only — **no automated remediation**.
- **Runbook (written deliverable, not a live-fire exercise):**
  1. Receive and triage the Telegram alert.
  2. Inspect the offending metrics (host load, memory/swap pressure, DB sessions/locks) and decide on the action.
  3. If compromise is suspected, isolate the EC2 instance by modifying its Security Group to deny all inbound traffic.
  4. Rotate credentials (`.env` values, IAM keys, Telegram Bot Token) suspected of compromise.
  5. Restore the database from the most recent S3 backup and redeploy a known-good model version (from `./models/` in Tier 1, or the S3 Model Registry in Tier 2) if needed.
- **Explicit constraint:** incident response is demonstrated via documentation, automated alerting, and unsupervised anomaly detection only. **No live attack simulation (e.g., real DDoS testing)** is performed — intentionally out of scope for the thesis timeline.

---

## 6. Tiered Execution Roadmap

### 🟢 Tier 1 — Core MVP (must be fully functional; minimum defensible deliverable)
1. Extract OHLCV for the 7 locked tickers via `yfinance` (5-year backfill + daily batch with `target_date` parameter) — API-based, not scraping.
2. Transform with Pandas (null handling, dtype standardization, deduplication).
3. Engineer features (SMA, EMA, RSI, MACD, Bollinger Bands, lagged returns, volume change).
4. Train offline on the local GPU and compare **XGBoost vs. LSTM** with a chronological split and train-only scalers; report RMSE, MAE, MAPE, and Directional Accuracy.
5. Export the LSTM to ONNX and XGBoost + scalers via `joblib`; store the versioned artifacts in the local `./models/` directory, mounted as a Docker volume into the inference container (EC2 requires no static AWS keys in `.env`).
6. Implement lightweight daily batch inference (`onnxruntime` + `joblib`) and load predictions + actual-vs-predicted error tracking into PostgreSQL.
7. Build a Streamlit + Plotly dashboard reading live from PostgreSQL (candlesticks, indicators, forecast overlays, error tracking).
8. Schedule daily execution via cron.
9. Dockerize every component; orchestrate locally with Docker Compose (PostgreSQL containerized).
10. Deploy the stack to a single AWS EC2 `t3.small` with 2–4 GB Swap.
11. Configure Security Groups: only 80/443 public (22 to author IP; database never public).
12. Implement secret management via `.env` + `.gitignore` from project inception.

### 🟡 Tier 2 — Upgrades (only after Tier 1 is stable)
1. Replace cron with Apache Airflow (`LocalExecutor`/`SequentialExecutor`) orchestrating ETL → inference → load → backup.
2. Migrate PostgreSQL from a container to AWS RDS in a Private Subnet (no NAT Gateway).
3. Automate daily `pg_dump` backups to S3 (`backups/`).
4. Publish and pull versioned model artifacts via the **AWS S3 Model Registry** (`models/`), replacing the local `./models/` volume.
5. Configure AWS CloudWatch alarms for EC2 CPU thresholds (RAM/Disk via `psutil` or the optional CloudWatch Agent).
6. Build the AIOps monitor: collect `psutil` + CloudWatch + `pg_stat_activity`/`pg_stat_database` telemetry, train the Isolation Forest on normal behavior, and score continuously.
7. Connect anomaly alerts (score + offending metrics) to the Telegram Webhook; write the Runbook.
8. Display AIOps system health and the full anomaly history in the Streamlit dashboard.
9. Apply the EC2 **IAM least-privilege role** (S3 read/write on `backups/` + `models/` only), paired with the S3 Model Registry. RDS access is controlled by Security Group + least-privilege PostgreSQL roles.

### 🔵 Tier 3 — Stretch Goals (only if Tier 1 + Tier 2 are complete ahead of schedule)
1. GitHub Actions CI/CD for automated image builds and redeployment.
2. Selenium/BeautifulSoup as an optional secondary/fallback extraction source (never primary).
3. Grafana as a secondary dashboard dedicated to infrastructure metrics.
4. Additional hyperparameter tuning or extra evaluation reports (e.g., walk-forward validation).

---

## 7. 📌 AI Context-Parsing Summary (for future reference)

| If asked about... | The answer is... |
|---|---|
| Should custom ML/AI models be trained? | **Yes — mandatory.** All AI components must be custom-trained ML/DL models: XGBoost and LSTM for forecasting, Isolation Forest for AIOps. |
| Is calling an external hosted AI/text-generation API allowed? | **No. Strictly prohibited** — for market analysis, AIOps, or anything else. No such API keys exist in this project. Never suggest or generate code that does this. |
| Which models are used? | Forecasting: **XGBoost** (tabular baseline) vs. **LSTM** (PyTorch, 30-day rolling window). AIOps: **Isolation Forest** (scikit-learn). |
| Where is training done? | Offline on the author's local workstation (RTX 3050 GPU). **Never on EC2.** |
| How are models served in production? | LSTM via **ONNX + `onnxruntime`**; XGBoost and scalers via **`joblib`**. Do NOT install PyTorch/TensorFlow in the EC2 container. |
| Where are model artifacts stored? | Tier 1: local `./models/` Docker volume (no AWS keys on EC2). Tier 2: AWS S3 Model Registry (`s3://<bucket>/models/`, versioned), accessed via the EC2 IAM role; the same bucket also holds the daily DB backups. |
| What data source is used? | `yfinance` (HTTPS API) for 7 US tickers: AAPL, MSFT, NVDA, GOOGL, AMZN, META, TSLA. Quantitative OHLCV only. |
| Is any text/qualitative data or sentiment analysis included? | No. The project is quantitative only. |
| What is the ingestion pattern? | A 5-year historical backfill (~1,250 trading days/ticker) + automated daily batch after US close, with a `target_date` backfill parameter. |
| What is the primary extraction method? | API-based (`yfinance`). Scraping (Selenium/BeautifulSoup) is Tier 3 optional fallback only. |
| What features are engineered? | SMA, EMA, RSI, MACD, Bollinger Bands, lagged returns, volume change — in Pandas, in the Transform layer. |
| How is data leakage prevented? | Chronological Train/Validation/Test split only (no shuffling); scalers fit on the training split only; features/windows use past data only. |
| How are models compared? | Same dataset and test split; RMSE, MAE, MAPE, and Directional Accuracy. |
| What does the AIOps feature do? | An unsupervised Isolation Forest scores internal telemetry (`psutil`, CloudWatch, `pg_stat_activity`/`pg_stat_database`); on anomaly it sends a structured Telegram alert (score + offending metrics). |
| Does any AIOps data leave the VPC? | No. Inference is 100% local in the EC2 container; the only outbound message is the Telegram alert. |
| Does AIOps perform automated remediation? | No. Diagnosis/alerting only; recovery follows the documented Runbook, executed by the admin. |
| Should PySpark be used? | No. Pandas is sufficient at this data scale. |
| Is real-time streaming included? | No. Daily batch only. |
| Should the DB be containerized long-term? | Tier 1 only. Tier 2 migrates to AWS RDS in a Private Subnet. |
| Should a NAT Gateway be added? | No. Only RDS (no outbound needs) is in the Private Subnet. |
| What are the EC2 constraints? | `t3.small` (2 GB RAM): add 2–4 GB Swap, use `onnxruntime`, run Airflow with `LocalExecutor`/`SequentialExecutor`. |
| What goes into `.env`? | DB credentials, Telegram Bot Token, AWS config. Nothing else; no AI-provider keys. |
| What's the primary dashboard tool? | Streamlit + Plotly. Grafana is secondary/infrastructure-only and Tier 3. |
| Is live attack simulation part of the security plan? | No. Incident response = documentation + automated alerting + Runbook only. |
