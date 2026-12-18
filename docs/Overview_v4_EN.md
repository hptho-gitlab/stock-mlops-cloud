# 📘 Master Project Overview — Context Provider Document (v4, English)

> **Supersession Notice (v4 supersedes v3):** This document (**v4**) **supersedes `Overview_v3_EN.md` (v3)** and all earlier versions. Any guidance in v3 or prior documents that conflicts with v4 — specifically regarding the web stack (Streamlit replaced by **React + FastAPI**), forecast presentation (single-step replaced by **historical backtest overlays, reconciled logs, and 3–5 day recursive forecasts**), access control (**JWT + `bcrypt` Guest/User/Admin RBAC** and Admin-isolated AIOps/MLOps controls), and cloud provider (AWS references standardized on **Microsoft Azure**) — is **void**.

**Purpose of this document:** This is the authoritative context reference for this project. Any AI model, collaborator, or reviewer reading this must be able to fully reconstruct the project's scope, architecture, database boundaries, security model, constraints, and roadmap without needing additional clarification. Treat every statement below as a **binding project constraint**, not a suggestion.

---

## 1. Project Metadata

| Field | Value |
|---|---|
| **Project Title** | Building an Automated Stock Data Pipeline and Integrating AI for Analysis and Monitoring on Cloud Infrastructure |
| **Document Version** | **v4.0 (Authoritative Master Specification — Supersedes v3.0)** |
| **Author** | Ha Phuc Tho — Final-year IT student, TDMU (Thu Dau Mot University) |
| **Document Type** | Graduation Thesis (Undergraduate, IT major) |
| **Career Target** | Data Engineer / Cloud Engineer |
| **Core Focus** | Data Engineering, Cloud/DevOps on **Microsoft Azure**, Applied MLOps, and Production Full-Stack Delivery (**FastAPI + React**). The AI layer consists exclusively of **custom-trained Machine Learning / Deep Learning models** that are trained, evaluated, packaged, versioned, and served by the author inside the system. |
| **Explicit Constraint on AI Usage** | ✅ **Required:** In-house training, evaluation, packaging, versioning, and serving of custom ML/DL models for two purposes only: (1) stock price forecasting with a quantitative model comparison (**XGBoost vs. PyTorch LSTM exported to ONNX**), including trailing backtest overlays and short-term `T+1` to `T+5` recursive extrapolation, and (2) AIOps infrastructure anomaly detection (**Isolation Forest**). <br>❌ **Prohibited:** Calling ANY external third-party hosted generative-AI or LLM/text-generation API (of any vendor) for any purpose, and any text-instruction-based model interaction or sentiment analysis for market analysis or AIOps. **Zero third-party AI API keys exist in this project.** Any suggestion to replace a custom-trained model with a hosted external AI service is out of scope and must be rejected. |

---

## 2. Problem Statement & Proposed Solution

### Problem
Retail investors and students studying financial markets lack access to a transparent, self-hosted, automated platform that collects daily stock market data, cleans it reliably, derives technical indicators, and produces measurable, reproducible forecasts — without relying on opaque third-party services or manual spreadsheet work. Raw price data alone is insufficient for decision-making, and a forecast is only credible when it is evaluated with strict time-series discipline (zero data leakage), benchmarked against a competing architecture, and visually overlaid against historical actuals rather than shown as an isolated single number or an unverified table of empty placeholders.

Furthermore, most student-built data and ML projects stop at a local notebook or a single-script prototype (such as a monolithic public Streamlit page) that mixes public market views with internal server telemetry, lacks authentication or role-based access control (RBAC), wastes scarce cloud VM memory, and ignores production engineering concerns: API/frontend decoupling, least-privilege database isolation, containerization, cloud firewall hardening, lightweight ONNX model serving, unattended scheduling, disaster recovery, and internal AIOps health monitoring.

### Solution
Build an end-to-end, **Microsoft Azure**-deployed Data Engineering, MLOps, AIOps, and RBAC Web Platform that:

1. **Extracts** US stock market OHLCV data for 7 high-liquidity tech tickers (`AAPL`, `MSFT`, `NVDA`, `GOOGL`, `AMZN`, `META`, `TSLA`) via the `yfinance` HTTPS API — a one-time 5-year historical backfill (~1,250 trading days/ticker) plus an automated weekday daily batch after the US market close, backed by an extensible ticker metadata schema (`market`, `sector`) ready for future US/VN expansion.
2. **Transforms** raw data with Pandas (cleaning, deduplication, dtype standardization) and performs **leakage-free feature engineering** (SMA, EMA, RSI, MACD, Bollinger Bands, lagged returns, volume change) over a 60–100 trading-day trailing lookback window read from PostgreSQL.
3. **Trains offline** (on the author's local workstation GPU, **NVIDIA RTX 3050**) two competing forecasting models on the exact same dataset — **XGBoost** (tree-based tabular baseline) and **LSTM** (PyTorch 30-trading-day sequence model) — using a strict chronological Train/Validation/Test split and train-only scaler fitting.
4. **Evaluates** both models quantitatively (RMSE, MAE, MAPE, Directional Accuracy) and **packages** them (`LSTM` → **ONNX**; `XGBoost` + scalers → `joblib`), loading versioned artifacts from a local `./models/` Docker volume in **Tier 1** and publishing them to an **Azure Blob Storage Model Registry** in **Tier 2**.
5. **Serves** lightweight CPU batch inference in production on the Azure VM (`onnxruntime` + `joblib`; **never** installing PyTorch or TensorFlow on the VM) to produce:
   - **30–60 trading-day historical backtest overlays** (XGBoost & LSTM predicted closes vs. actual closes),
   - **15–30 trading-day backfilled & reconciled prediction logs** so live MAE/MAPE cards and recent logs always display real verified numbers (never `None` / `—`), and
   - **Short-term 3–5 trading-day forecasts** using the existing trained models (no retraining required), clearly separating the primary next-day forecast (**`T+1`**) from recursive extrapolation (**`T+2` to `T+5`**, annotated with increasing uncertainty), complete with a Vietnamese Trend badge (**`Tăng`** / **`Giảm`**) and expected `%` change.
6. **Delivers a decoupled React + FastAPI production web application** (completely replacing Streamlit):
   - **Nginx** serves compiled **React (Vite + Tailwind CSS)** static assets directly and reverse-proxies `/api/*` to **FastAPI**, reducing RAM usage on the 2 GB Azure VM.
   - **Professional Vietnamese financial UI** with **zero emojis**, **zero raw database column names** (`trade_date`, `predicted_close`, etc. never appear in the UI), and interactive candlestick/line charts (**TradingView Lightweight Charts** or **Recharts / Plotly.js**).
7. **Enforces JWT + `bcrypt` Authentication & Role-Based Access Control (Guest / User / Admin):**
   - **Guest (Public):** Market prices, technical indicators, 30–60 day backtest overlays, 3–5 day forecasts, reconciled error logs, and XGBoost vs. LSTM benchmarks.
   - **User:** Personal **Watchlist** (`user_watchlist`) and **Saved Forecasts & Self-Evaluation Journal** (`saved_forecasts`) with personal notes and automatic post-close error reconciliation.
   - **Admin (`/admin` & `/api/admin/*`, server-side JWT role check):** Relocated **Infrastructure & AIOps Monitor** (completely hidden from public/user views), **User Management** (view/lock/unlock accounts), and **MLOps Operations Console** (`pipeline_runs` history + manual triggers for ETL daily sync, Batch Inference, and AIOps anomaly simulation).
8. **Runs unattended on Microsoft Azure** with defense-in-depth security: Ubuntu Azure VM (2 GB RAM + 2–4 GB Swap), Azure Network Security Group (NSG), Docker Compose internal bridge networking, scoped PostgreSQL least-privilege roles, `crontab` scheduling in Tier 1 (upgrading to Azure VNet, Azure Database for PostgreSQL Flexible Server, Azure Blob Storage via Managed Identity, Azure Monitor, and Apache Airflow in Tier 2), and custom domain + Let's Encrypt HTTPS polish.
9. **Detects infrastructure anomalies offline** every 15 minutes with an unsupervised **Isolation Forest** (`scikit-learn`) scoring 100% internal telemetry (`psutil`, PostgreSQL `pg_stat_activity`/`pg_stat_database`, plus optional Azure Monitor metrics in Tier 2), logging every sample to PostgreSQL first and dispatching structured **Telegram Webhook** alerts on anomalies (diagnosis/alerting only; manual recovery via Runbook).

### Why This Matters (Positioning)
This project demonstrates **Data Engineer and Cloud Engineer competencies extended with applied MLOps and production system architecture**. Unlike notebook-only or single-page Streamlit prototypes, it combines custom-trained, leakage-free time-series models and ONNX serving under a strict 2 GB RAM envelope with decoupled **Nginx + React + FastAPI** delivery, JWT RBAC, split read-only vs. transactional database privilege boundaries, unattended Linux scheduling, Microsoft Azure network hardening, and an internal AIOps monitoring loop. Every AI capability is a first-class, in-house engineering deliverable — never a wrapper around an external API.

---

## 3. System Architecture (ETL, MLOps, Web & Cloud Flow)

### 3.1 Logical Data, Forecast, Auth & MLOps Flow

**(a) Daily Production & Web Serving Flow — ETL + Feature Engineering + Multi-Horizon Inference + FastAPI/React RBAC**

```text
                 [yfinance API]  (HTTPS — 7 initial US tickers: AAPL, MSFT,
                       │          NVDA, GOOGL, AMZN, META, TSLA;
                       │          backed by extensible `tickers` metadata: market, sector)
                       ▼
        [Extractor — Python]  ── initial 5-year backfill (~1,250 days/ticker)
                       │         + weekday daily batch (0 22 * * 1-5 UTC)
                       │         (supports target_date parameter & Admin manual trigger)
                       ▼
                raw OHLCV data
                       │
                       ▼
    [Transformer — Pandas]  clean → dedupe → standardize dtypes (NO PySpark)
                       │
                       ▼
    [Loader — SQLAlchemy/psycopg2] ──► [PostgreSQL: stock_ohlcv] (idempotent UPSERT)
                       │
                       ▼
    [Read trailing lookback window FROM PostgreSQL]
       last 60–100 trading days per ticker (warm-up history, never a single row)
                       │
                       ▼
    [Feature Engineering — Pandas]  SMA, EMA, RSI, MACD, Bollinger Bands,
                       │            lagged returns, volume change
                       │            (computed over full window → zero NaNs on latest day;
                       │             only new trading rows persisted)
                       ▼
    [Loader] ──► [PostgreSQL: stock_indicators]
                       │
                       ▼
    [Batch Inference & Reconciliation — onnxruntime + joblib (CPU only)]
         ▲             │  1. Load versioned artifacts (Tier 1: ./models/ Docker volume;
         │             │     Tier 2: pulled from Azure Blob Storage `models/<version>/`)
         │             │  2. Apply TRAIN-fitted scalers (joblib)
         │             │  3. Reconcile newly closed actuals into `model_predictions`
         │             │     AND auto-reconcile user `saved_forecasts` journal entries
         │             │     (15–30 day backfill guarantees zero None / "—" metric cards)
         │             │  4. Primary Next-Day Forecast (T+1):
         │             │     • XGBoost on latest feature row
         │             │     • LSTM (ONNX) on exact 30-trading-day sequence
         │             │  5. Short-Term Recursive Extrapolation (T+2 .. T+5):
         │             │     • Roll synthetic close forward in-memory (no DB pollution,
         │             │       no retraining) → Trend (Tăng/Giảm) + % change + uncertainty tag
         │             ▼
  [Model Artifacts]   [PostgreSQL]  (pipeline_rw worker writes analytical/model/ops tables)
   Tier 1: ./models/       │
   Tier 2: Azure Blob      ├── RO (`SELECT` only): tickers, stock_ohlcv, stock_indicators,
           `models/`       │                       model_predictions, model_metrics,
                           │                       aiops_telemetry*, pipeline_runs* (*Admin only)
                           ├── RW (App tables):    users, user_watchlist, saved_forecasts
                           ▼
                [FastAPI REST Backend (:8000 internal)]  (JWT + bcrypt Auth & RBAC)
                  ├── Public `/api/market/*`, `/api/forecasts/*`, `/api/benchmarks/*`
                  │     (30–60d backtest overlays, reconciled log, T+1 & T+2..T+5 forecasts)
                  ├── User `/api/user/watchlist`, `/api/user/saved-forecasts`
                  └── Admin `/api/admin/aiops`, `/api/admin/users`, `/api/admin/ops/*`
                        (server-enforced JWT role == 'admin'; triggers ETL/Infer/AIOps sim)
                           │
                           ▼  reverse proxy `/api/*`
                [Nginx Reverse Proxy & Static Server (:80 / :443)]
                  └── Serves compiled React (Vite + Tailwind CSS) static SPA (`dist/`)
                      (100% Vietnamese UI · zero emojis · zero raw DB column names ·
                       interactive Candlestick & Backtest Overlay charts)
                           │
                           ▼
                End Users (Guest / Authenticated User / Admin at `/admin`)

   (Tier 2 Backup Job): [PostgreSQL] ── pg_dump ──► [Azure Blob Storage: `backups/`]
```

**(b) Offline Local GPU Training & Evaluation Loop (Author's Workstation, RTX 3050 — NEVER on Azure VM)**

```text
 [PostgreSQL / exported OHLCV + indicators dataset]
                       │
                       ▼
        [Chronological Split — Train | Validation | Test]
        (NO random shuffling; temporal order strictly preserved)
                       │
                       ▼
        [Fit MinMaxScaler / StandardScaler on TRAIN split ONLY]
        (apply frozen train-fitted scaler to Validation and Test — zero future leakage)
                       │
          ┌────────────┴─────────────┐
          ▼                          ▼
 [XGBoost — tabular features]   [LSTM — PyTorch on RTX 3050 GPU,
  (tree-based ML baseline)       exact 30-trading-day rolling sequence]
          │                          │
          └────────────┬─────────────┘
                       ▼
        [Evaluation on Identical Out-of-Sample Test Set]
        RMSE · MAE · MAPE · Directional Accuracy
                       │
                       ▼
        [Package]  LSTM ──► ONNX (`.onnx`)
                   XGBoost + scalers ──► joblib (`.joblib`)
                       │
                       ▼
         [Tier 1: copy versioned artifacts + metrics ──► `./models/<version>/`
                  (local Docker volume mounted read-only into inference container)]
         [Tier 2: publish versioned artifacts ──► Azure Blob Storage Model Registry
                  `https://<account>.blob.core.windows.net/<container>/models/<version>/`]
                       │
                       ▼
         (Production batch inference & 30–60d historical overlay backfill load pinned version)
```

**(c) Parallel AIOps Flow — Isolation Forest → PostgreSQL → Admin Console & Telegram Webhook (100% Internal Telemetry)**

```text
 [psutil — host/container CPU, RAM, Disk]     [Azure Monitor (Tier 2 optional) —
                   │                           VM CPU metrics & alert rules]
                   │                                         │
                   │     [PostgreSQL diagnostic views: pg_stat_activity,
                   │      pg_stat_database — active connections,
                   │      long-running queries, locks, cache hit ratio]
                   │                  │                      │
                   └──────────────────┼──────────────────────┘
                                      ▼
                    [AIOps Monitor — Python (`*/15 * * * *` cron in Tier 1,
                     Airflow in Tier 2, or Admin manual simulation)]
                       builds telemetry feature vector locally
                                      │
                                      ▼
                  [Isolation Forest — scikit-learn, trained on normal
                   operating baseline, executes 100% LOCALLY in container]
                                      │
                                      ▼
                      anomaly_score  vs.  threshold  →  is_anomaly flag
                                      │
                                      ▼
                    [Write EVERY sample to PostgreSQL `aiops_telemetry` FIRST:
                     telemetry metrics + anomaly_score + is_anomaly]
                                      │
                                      ├────► FastAPI `/api/admin/aiops` ──► React `/admin`
                                      │      (STRICTLY Admin-only; completely removed
                                      │       from Guest & standard User views)
           (or Azure Monitor Alert)   │
                                      ▼
                             is_anomaly == true?
                        ┌──────no─────┴──────yes──────┐
                        ▼                             ▼
                 (no alert; wait for        [Structured Alert: anomaly_score
                  next 15-min cycle)         + offending CPU/RAM/Disk/DB metrics]
                                                      │
                                                      ▼
                                        [Telegram Webhook] ──► Admin
                                        (diagnosis & alerting ONLY — zero automated
                                         remediation; manual recovery via Runbook)
```

### 3.2 Orchestration & Admin MLOps Execution Layer
- **Tier 1 Automated Scheduling (Ubuntu `crontab` on Live Azure VM):**
  - **Daily ETL + Feature Engineering + Batch Inference + Reconciliation:** Scheduled at **`0 22 * * 1-5` (UTC)** (Monday–Friday after US market close). Loads pinned artifacts from `./models/`, reads the 60–100 trading-day lookback window from PostgreSQL, computes indicators, reconciles completed predictions (including user `saved_forecasts`), generates `T+1` primary and `T+2..T+5` recursive forecasts, and records run metadata into `pipeline_runs`.
  - **Periodic AIOps Monitoring:** Scheduled every 15 minutes via **`*/15 * * * *`**, sampling `psutil` and `pg_stat_*` views, scoring with `IsolationForest`, logging to `aiops_telemetry`, and alerting via Telegram on anomaly.
- **Tier 2 Automated Orchestration (Apache Airflow on Azure):**
  - Replaces `crontab` with **Apache Airflow** running a lightweight executor (`LocalExecutor` or `SequentialExecutor` with 1 worker and examples disabled) to stay safely inside the 2 GB RAM budget. Orchestrates the full DAG (`ETL → Feature Engineering → Batch Inference → Reconciliation → Azure Blob pg_dump Backup`) and periodic AIOps health DAG, pulling pinned model versions from **Azure Blob Storage** via **Azure Managed Identity**.
- **Admin On-Demand MLOps Triggers (`/admin` Console):**
  - Authenticated Admins can view full execution history (`pipeline_runs`) and manually trigger **ETL Daily Sync**, **Batch Inference**, or an **AIOps Anomaly Simulation** from the `/admin` UI (`POST /api/admin/ops/*`). FastAPI validates the Admin JWT server-side, dispatches the job asynchronously through the worker execution layer (preventing HTTP timeouts and preserving least-privilege DB boundaries), and logs execution status to `pipeline_runs`.
- **Offline Training Separation:**
  - Model training is **never** orchestrated or executed on the Azure VM. It runs offline on the author's local RTX 3050 workstation; only lightweight exported `.onnx` and `.joblib` artifacts are promoted to production.

### 3.3 Physical / Cloud Deployment Flow (Microsoft Azure)

**(a) Tier 1 — Live Production MVP on a Single Ubuntu Azure VM ( + Post-MVP HTTPS Polish)**

```text
                           ┌──────────────────────────────────────────────────────────────────────────────┐
                           │                        Microsoft Azure Resource Group                        │
                           │                                                                              │
Internet ──HTTP/HTTPS────► │  Azure Network Security Group (NSG)                                          │
 • 80/443 → Nginx ONLY     │   • Allow 80/443 Inbound (Public Web → Nginx; Let's Encrypt TLS post-MVP)    │
   (Custom Domain via      │   • Allow 22 Inbound (Author IP ONLY)                                        │
    GitHub Student Pack)   │   • DENY 5432 (PostgreSQL) & 8000 (FastAPI) from Internet                    │
 • 22 → Author IP ONLY     │                                                                              │
                           │  ┌────────────────────────────────────────────────────────────────────────┐  │
                           │  │ Ubuntu Azure VM (2 GB RAM + 2–4 GB Swap)                               │  │
                           │  │ Host Ubuntu `crontab`:                                                 │  │
                           │  │  • `0 22 * * 1-5` UTC ──► Daily ETL + Feature Eng. + Batch Inference   │  │
                           │  │  • `*/15 * * * *`     ──► AIOps Monitor (Isolation Forest + psutil)    │  │
                           │  │                                                                        │  │
                           │  │ Docker Compose — Internal Bridge Network                               │  │
                           │  │ ┌──────────────────────────┐        ┌────────────────────────────────┐ │  │
                           │  │ │ Nginx (:80 / :443)       │ `/api` │ FastAPI Backend (:8000 int.)   │ │  │
                           │  │ │ • Serves React SPA dist/ ├───────►│ • JWT + bcrypt Auth & RBAC     │ │  │
                           │  │ │ • Reverse proxies /api/* │        │ • Market, Overlays, T+1..T+5   │ │  │
                           │  │ └──────────────────────────┘        │ • Watchlist & Saved Forecasts  │ │  │
                           │  │                                     │ • `/api/admin/*` MLOps & AIOps │ │  │
                           │  │ ┌──────────────────────────┐        └───────────────┬────────────────┘ │  │
                           │  │ │ Worker Tasks (ETL,       │                        │                  │  │
                           │  │ │ onnxruntime + joblib     │        ┌───────────────▼────────────────┐ │  │
                           │  │ │ Inference, AIOps)        ├───────►│ PostgreSQL 15 Container        │ │  │
                           │  │ │ Mounts `./models/` vol.  │  RW    │ (:5432 internal bridge ONLY)   │ │  │
                           │  │ └──────────────────────────┘        │ • `pipeline_rw` (Worker RW)    │ │  │
                           │  │                                     │ • `fastapi_web` (RO analytical │ │  │
                           │  │                                     │   + RW user/app tables only)   │ │  │
                           │  │                                     └────────────────────────────────┘ │  │
                           │  └────────────────────────────────────────────────────────────────────────┘  │
                           └──────────────────────────────────────┬───────────────────────────────────────┘
                                                                  │ Outbound HTTPS: yfinance API & Telegram
                                                                  ▼
                                                     [Telegram Webhook] ──► Admin
```

**(b) Tier 2 — Cloud-Native Upgrade Path on Microsoft Azure**

```text
                           ┌──────────────────────────────────────────────────────────────────────────────┐
                           │                             Microsoft Azure VNet                             │
                           │                                                                              │
Internet ──HTTPS (80/443)► │  Public Subnet (NSG: 80/443 Public; 22 Author IP ONLY)                       │
                           │  ┌────────────────────────────────────────────────────────────────────────┐  │
                           │  │ Ubuntu Azure VM (2 GB RAM + 2–4 GB Swap) + Azure Managed Identity      │  │
                           │  │ Docker Compose — Internal Bridge Network                               │  │
                           │  │  • Nginx (:80/:443) ──► React (Vite + Tailwind) static SPA + `/api/*`  │  │
                           │  │  • FastAPI (:8000 internal) ──► JWT RBAC (Guest / User / Admin)        │  │
                           │  │  • Apache Airflow (`LocalExecutor` / `SequentialExecutor`)             │  │
                           │  │  • ETL + Multi-Day Batch Inference (`onnxruntime` + `joblib`)          │  │
                           │  │  • AIOps Monitor (`IsolationForest` + `psutil` + `pg_stat_*`)          │  │
                           │  └────────────┬───────────────────────────────────────────────────────────┘  │
                           │               │ (Internal VNet route — Private Access, NO NAT Gateway)       │
                           │  Private Subnet ▼                                                            │
                           │  ┌────────────────────────────────────────────────────────────────────────┐  │
                           │  │ Azure Database for PostgreSQL — Flexible Server                        │  │
                           │  │  • Private Access (VNet-integrated), NO public endpoint                │  │
                           │  │  • Port 5432 allowed from Azure VM Subnet/NSG ONLY                     │  │
                           │  │  • Least-privilege PG roles (`pipeline_rw` vs. `fastapi_web`)          │  │
                           │  └────────────────────────────────────────────────────────────────────────┘  │
                           │                                                                              │
                           │  [Azure Monitor] ── VM CPU metrics & alert rules ──► AIOps / Admin Alerting  │
                           └───────────────┬─────────────────────────────────────────┬────────────────────┘
                                           │ (Azure Managed Identity — HTTPS)        │ (Outbound HTTPS)
                                           ▼                                         ▼
                           [Azure Blob Storage]                         [Telegram Webhook] ──► Admin
                            ├─ `backups/` : automated daily `pg_dump`
                            └─ `models/`  : versioned ONNX + joblib Model Registry

   Offline (outside Azure): Author's local workstation (RTX 3050 GPU) trains XGBoost & PyTorch LSTM.
   Tier 1 copies pinned artifacts to `./models/<version>/` on the Azure VM.
   Tier 2 publishes pinned artifacts to Azure Blob Storage `models/<version>/`, pulled via Managed Identity.
```

### 3.4 Key Architectural Decisions (Must Be Preserved by Any Future Contributor/AI)
1. **Standardized on Microsoft Azure across both tiers:** Tier 1 runs as a live production MVP on a single Ubuntu **Azure VM** (2 GB RAM + 2–4 GB Swap) protected by an **Azure NSG** with containerized PostgreSQL on an internal Docker bridge network. Tier 2 upgrades cleanly to an **Azure VNet** (Public/Private Subnets), **Azure Database for PostgreSQL Flexible Server** (Private Access, zero public endpoint, **no NAT Gateway** required), **Azure Blob Storage** via **Azure Managed Identity**, **Azure Monitor**, and **Apache Airflow**.
2. **Decoupled React + FastAPI web architecture (Streamlit completely retired):** Nginx serves the compiled **React (Vite + Tailwind CSS)** static bundle directly and proxies `/api/*` to **FastAPI**. Removing Streamlit eliminates persistent per-tab Python session memory overhead on the 2 GB VM and enables clean REST API boundaries, JWT authentication, and interactive financial charting.
3. **Strict Vietnamese Financial UI/UX Standard:** All end-user interfaces must be localized in clear, natural **Vietnamese**, containing **zero emojis** and **zero raw database column names** (e.g., never render `trade_date`, `predicted_close`, `abs_error`, or `pct_error` as UI labels). Financial price action and forecasts use interactive candlestick/line charts (**TradingView Lightweight Charts** or **Recharts / Plotly.js**).
4. **All AI is custom-trained, in-house ML/DL:** Forecasting = **XGBoost** vs. **LSTM**; AIOps = **Isolation Forest**. **Zero external hosted generative-AI / LLM APIs** are called anywhere, and **zero third-party AI API keys** exist.
5. **Train offline on local GPU, serve lightweight on CPU:** Model training runs exclusively on the author's local **RTX 3050 GPU** workstation. The PyTorch LSTM is exported to **ONNX** and served via `onnxruntime`; XGBoost and scalers use `joblib`. **PyTorch and TensorFlow must NEVER be installed on the Azure VM.**
6. **Three-part forecast transparency (Overlay + Reconciled Backfill + 3–5 Day Recursive Horizon):**
   - **Historical Backtest Overlay:** Plot 30–60 trailing trading days of XGBoost and LSTM predicted closes directly over actual closing prices.
   - **Reconciled Recent Prediction Log:** Backfill out-of-sample/historical predictions across the trailing 15–30 completed trading days so live MAE/MAPE metric cards and prediction tables always display real reconciled values (never empty `None` / `—` placeholders).
   - **Short-Term 3–5 Day Forecast (`T+1` + `T+2..T+5`):** Use existing frozen models without retraining to output the primary next-day forecast (`T+1`) separately from recursive multi-step extrapolations (`T+2` through `T+5`, annotated with compounding uncertainty), highlighting Trend (**`Tăng`** / **`Giảm`**) and expected `%` change. Recursive roll-forward happens strictly in memory and never writes synthetic rows into `stock_ohlcv` or `stock_indicators`.
7. **Server-enforced JWT + `bcrypt` RBAC & Admin isolation:** Three roles (**Guest**, **User**, **Admin**). Infrastructure health, AIOps telemetry, Isolation Forest anomaly logs, user account locking, and manual MLOps triggers are **completely removed from public/user views** and isolated behind `/admin` and `/api/admin/*` enforced server-side via FastAPI JWT role checks.
8. **Refined PostgreSQL Least-Privilege Boundary:** Analytical and model tables (`stock_ohlcv`, `stock_indicators`, `model_predictions`, `model_metrics`) remain **strictly read-only (`SELECT`)** for the FastAPI web database role (`fastapi_web`). Write privileges for `fastapi_web` are scoped **exclusively** to application tables (`users`, `user_watchlist`, `saved_forecasts`). Only the backend worker role (`pipeline_rw`) owns writes to analytical, model, telemetry (`aiops_telemetry`), and pipeline audit (`pipeline_runs`) tables (plus post-close error reconciliation on `saved_forecasts`).
9. **Extensible Ticker Metadata without Schema Rewrite:** Initial ingestion locks to the 7 US tech tickers (`AAPL`, `MSFT`, `NVDA`, `GOOGL`, `AMZN`, `META`, `TSLA`), stored alongside `market` (e.g., `'US'`) and `sector` (e.g., `'Technology'`) metadata so expanding to additional US/VN stocks or sectors later requires zero DDL/schema redesign.
10. **Anti-data-leakage discipline is mandatory:** Strict chronological Train/Validation/Test split (no shuffling), `MinMaxScaler`/`StandardScaler` fitted on the training split only, 60–100 trading-day trailing lookback window read from PostgreSQL prior to daily indicator computation (eliminating latest-day NaNs), and an exact 30-trading-day input sequence fed to the LSTM.
11. **2 GB RAM VM memory discipline:** Provision **2–4 GB Swap** on the Ubuntu Azure VM, serve static frontend assets via Nginx, use `onnxruntime` for inference, run Airflow (Tier 2) with `LocalExecutor`/`SequentialExecutor`, and prevent overlapping heavy batch runs.
12. **100% local AIOps with write-before-branch logging:** Isolation Forest runs locally inside the Azure environment using `psutil` + PostgreSQL `pg_stat_activity`/`pg_stat_database` (+ optional Azure Monitor in Tier 2). **Every sample is written to `aiops_telemetry` first** before evaluating `is_anomaly` for Telegram Webhook alerting. Diagnosis and alerting only — **no automated remediation**.
13. **Explicit scope exclusions:** **PySpark is excluded** (Pandas only at 7-ticker daily scale); **no real-time streaming** (daily batch only); **quantitative OHLCV data only** (no news/text scraping or sentiment analysis); `yfinance` API is primary (Selenium/BeautifulSoup is Tier 3 fallback only).

### 3.5 Database Schema Summary & Least-Privilege Access Matrix

#### (a) Core Tables Overview

| Domain | Table Name | Primary Key / Uniqueness | Purpose & Key Columns |
|---|---|---|---|
| **Reference Metadata** | `tickers` | `ticker` (PK) | Extensible instrument catalog (`ticker`, `company_name`, `market` [`'US'`, future `'VN'`], `sector` [`'Technology'`, etc.], `currency`, `is_active`). Seeded with the 7 US tech stocks; enables multi-market/sector expansion without schema rewrite. |
| **Analytical Market Data** | `stock_ohlcv` | `(ticker, trade_date)` (PK) | Cleaned daily OHLCV prices (`open`, `high`, `low`, `close`, `adj_close`, `volume`, `created_at`). Populated via 5-year backfill + weekday daily UPSERT. |
| **Engineered Features** | `stock_indicators` | `(ticker, trade_date)` (PK, FK → `stock_ohlcv`) | Leakage-free rolling indicators computed over a 60–100 day lookback (`sma_20`, `ema_12`, `ema_26`, `rsi_14`, `macd`, `macd_signal`, `bb_upper`, `bb_lower`, `return_1d`, `return_5d`, `volume_change`). |
| **MLOps Forecasts & Backtests** | `model_predictions` | `id` (PK); Unique `(ticker, trade_date, target_date, horizon_step, model_name, model_version)` | Stores 30–60d backtest overlays, 15–30d reconciled logs, primary `T+1` (`horizon_step = 1`), and recursive `T+2..T+5` (`horizon_step = 2..5`) forecasts (`predicted_close`, `expected_pct_change`, `trend_label`, `actual_close`, `abs_error`, `pct_error`). |
| **Model Benchmarks** | `model_metrics` | `id` (PK) | Offline chronological test-split evaluation metrics per ticker and model (`model_name`, `model_version`, `ticker`, `split_type`, `rmse`, `mae`, `mape`, `directional_accuracy`, `evaluated_at`). |
| **Auth & Accounts** | `users` | `id` (PK); Unique `email` | Registered User and Admin accounts (`email`, `password_hash` [`bcrypt`], `full_name`, `role` [`'user'` \| `'admin'`], `is_locked`, `created_at`, `last_login_at`). |
| **User Personalization** | `user_watchlist` | `(user_id, ticker)` (PK, FKs → `users`, `tickers`) | User's pinned favorite tickers; joins cleanly with `tickers.market` and `tickers.sector` for extensible filtering. |
| **User Forecast Journal** | `saved_forecasts` | `id` (PK, FK → `users`) | User-bookmarked forecast snapshots with personal notes (`ticker`, `trade_date`, `target_date`, `horizon_step`, `model_name`, `model_version`, `predicted_close`, `trend_label`, `expected_pct_change`, `personal_note`) plus auto-reconciled `actual_close`, `abs_error`, `pct_error`, and `reconciled_at` once `target_date` closes. |
| **Admin AIOps Telemetry** | `aiops_telemetry` | `id` (PK) | Every 15-minute host + DB health vector (`recorded_at`, `cpu_percent`, `ram_percent`, `disk_percent`, `db_active_connections`, `db_long_queries`, `db_locks`, `db_cache_hit_ratio`, `db_size_mb`, `anomaly_score`, `is_anomaly`, `diagnostic_summary`, `alert_sent`). Exposed strictly to Admin `/api/admin/*`. |
| **Admin MLOps Audit Log** | `pipeline_runs` | `id` (PK) | Execution history of scheduled (`crontab` / Airflow) and manual Admin-triggered runs (`job_type` [`etl_daily` \| `batch_inference` \| `aiops_check` \| `aiops_simulate`], `trigger_source`, `triggered_by_user_id`, `status`, `started_at`, `finished_at`, `records_affected`, `summary_message`). |

#### (b) PostgreSQL Least-Privilege Role Matrix

| PostgreSQL Role | Consumer Service | `stock_ohlcv`, `stock_indicators`, `model_predictions`, `model_metrics` | `tickers` | `users`, `user_watchlist` | `saved_forecasts` | `aiops_telemetry`, `pipeline_runs` |
|---|---|---|---|---|---|---|
| **`fastapi_web`** | FastAPI Web Container | **`SELECT` ONLY** (Read-Only) | **`SELECT` ONLY** | **`SELECT, INSERT, UPDATE, DELETE`** | **`SELECT, INSERT, UPDATE, DELETE`** | **`SELECT` ONLY** (exposed solely via JWT-verified `/api/admin/*`) |
| **`pipeline_rw`** | ETL, Batch Inference & AIOps Workers | **`SELECT, INSERT, UPDATE`** | **`SELECT, INSERT, UPDATE`** | No write access | **`SELECT, UPDATE`** (post-close `actual_close` / error reconciliation only) | **`SELECT, INSERT, UPDATE`** |

---

## 4. Exact Technology Stack

| Category | Tool(s) | Notes |
|---|---|---|
| **Extraction — Quantitative** | Python 3.11+, `yfinance` (HTTPS API) | 7 initial US tech tickers (`AAPL`, `MSFT`, `NVDA`, `GOOGL`, `AMZN`, `META`, `TSLA`) with extensible `market`/`sector` metadata. 5-year backfill (~1,250 trading days/ticker) + weekday daily batch (`target_date` supported). Selenium/BeautifulSoup reserved for Tier 3 fallback only. |
| **Transformation & Features** | Pandas, NumPy | Cleaning, dedup, dtype standardization, plus rolling TA features (SMA, EMA, RSI, MACD, Bollinger Bands, lagged returns, volume change) over a 60–100 trading-day lookback. **PySpark explicitly excluded.** |
| **ML — Tabular Model** | XGBoost (`joblib`) | Tree-based tabular baseline; supports `T+1` primary forecast and `T+2..T+5` in-memory recursive extrapolation without retraining. |
| **ML — Deep Learning (Training)** | PyTorch (**local workstation only**, RTX 3050 GPU) | 30-trading-day sequence LSTM trained offline. **NEVER installed on the Azure VM.** |
| **ML — Production Serving** | ONNX + `onnxruntime` (CPU), `joblib` | Lightweight CPU serving on the 2 GB Azure VM for 30–60d backtest overlays, 15–30d reconciled logs, and `T+1..T+5` forecasts. |
| **ML — Preprocessing & Metrics** | `scikit-learn` (`MinMaxScaler`/`StandardScaler`, metrics) | Scalers fit strictly on the chronological training split. Metrics: RMSE, MAE, MAPE, Directional Accuracy. |
| **Model Registry** | Tier 1: local Docker volume (`./models/`); Tier 2: **Azure Blob Storage** (`models/<version>/`) | Versioned ONNX + `joblib` artifacts and benchmark metadata. Tier 1 needs zero cloud storage keys; Tier 2 authenticates via **Azure Managed Identity**. |
| **AI — AIOps Anomaly Detection** | `scikit-learn` `IsolationForest`, `psutil`, PostgreSQL `pg_stat_activity`/`pg_stat_database`, Azure Monitor (Tier 2) | 100% local unsupervised anomaly scoring every 15 minutes; writes every record to `aiops_telemetry` before Telegram alert branching. |
| **Backend API & Auth** | **FastAPI**, Uvicorn, PyJWT / `python-jose`, `bcrypt`, SQLAlchemy 2, `psycopg2` | Replaces Streamlit backend logic. Serves REST endpoints for market data, forecasts, JWT authentication, User watchlist/journal, and server-enforced `/api/admin/*` MLOps/AIOps controls. |
| **Frontend UI & Charting** | **React** (Vite + **Tailwind CSS**), **TradingView Lightweight Charts** (or Recharts / Plotly.js) | Compiled into static assets served by Nginx. Professional **Vietnamese** financial UI, **zero emojis**, **zero raw DB column names**, candlestick + 30–60d forecast overlays + `T+1..T+5` cards. |
| **Web Server / Reverse Proxy** | **Nginx** (+ Let's Encrypt Certbot post-MVP) | Serves React `dist/` static files directly and reverse-proxies `/api/*` to FastAPI `:8000`; terminates HTTP/HTTPS (`80/443`). |
| **Database** | PostgreSQL 15 — containerized (Tier 1) → **Azure Database for PostgreSQL Flexible Server** (Tier 2) | Enforces `fastapi_web` (RO analytical/model + RW app tables) vs. `pipeline_rw` (worker RW) least-privilege split. |
| **Scheduling & Orchestration** | Ubuntu `crontab` (Tier 1) → **Apache Airflow** (Tier 2, `LocalExecutor`/`SequentialExecutor`) | Tier 1: `0 22 * * 1-5` UTC daily ETL/inference + `*/15 * * * *` AIOps. Tier 2: Airflow DAGs + automated Blob backup. |
| **Containerization** | Docker, Docker Compose | Internal bridge network isolating `nginx`, `fastapi`, `postgres` (Tier 1), and ETL/Inference/AIOps workers. |
| **Cloud / Compute** | **Microsoft Azure Virtual Machine** (Ubuntu, 2 GB RAM + 2–4 GB Swap) | Live Tier 1 production host; single VM runs all application containers efficiently thanks to static React + lightweight FastAPI + `onnxruntime`. |
| **Cloud / Networking & Firewall** | **Azure Network Security Group (NSG)** (Tier 1) → **Azure VNet** Public/Private Subnets (Tier 2) | Public web traffic only via Nginx (`80/443`); SSH `22` restricted to author IP; PostgreSQL `5432` and FastAPI `8000` blocked externally. No NAT Gateway needed in Tier 2. |
| **Cloud / Storage & Backups** | **Azure Blob Storage** (Tier 2) | Dual-purpose container hierarchy: daily `pg_dump` backups (`backups/`) + versioned Model Registry (`models/`). |
| **Cloud / Identity & Monitoring** | **Azure Managed Identity** & **Azure Monitor** (Tier 2) | Keyless VM access to Azure Blob Storage (`backups/` & `models/`) and VM-level CPU telemetry/alert rules. |
| **Domain & TLS (Post-MVP)** | Custom Domain (**GitHub Student Developer Pack**) + **Let's Encrypt** | Production HTTPS on ports `80/443` terminated at Nginx. |
| **Alerting** | Telegram Bot Webhook (HTTPS) | Structured anomaly notifications containing `anomaly_score` and offending CPU/RAM/Disk/DB metrics. |
| **Secrets & Version Control** | `.env` + `.gitignore`, Git / GitHub (+ optional Tier 3 GitHub Actions CI/CD) | DB role credentials, JWT secret key, Telegram Bot Token, and optional Azure config stored strictly in `.env`; zero third-party AI API keys. |

---

## 5. Security & Compliance (Defense in Depth & RBAC)

### 5.1 Network & Cloud Firewall Layer (Microsoft Azure)
- **Tier 1 — Azure NSG & Internal Docker Bridge Hardening:**
  - **Inbound `80/443` (Web):** Open to the internet and terminated exclusively by **Nginx**, which serves static React files and proxies `/api/*` to `fastapi:8000` over the internal Docker bridge network. FastAPI's internal port (`8000`) is never published to the public internet.
  - **Inbound `22` (SSH):** Restricted strictly to the author's known IP address via Azure NSG; key-based SSH authentication only.
  - **Inbound `5432` (PostgreSQL):** Explicitly blocked from external traffic in Azure NSG and unpublished externally on the host.
  - **Outbound HTTPS (`443`):** Used strictly for `yfinance` market data extraction, Telegram Webhook alerting, Let's Encrypt certificate renewal, and (in Tier 2) Azure Blob Storage / Azure Monitor endpoints.
- **Tier 2 — Azure VNet Public/Private Subnet Segmentation:**
  - **Public Subnet:** Hosts the Ubuntu Azure VM running Docker Compose (`nginx`, `fastapi`, `airflow`, batch/AIOps workers).
  - **Private Subnet:** Hosts **Azure Database for PostgreSQL — Flexible Server** with **Private Access (VNet Integration)** and no public IP/endpoint. Because PostgreSQL requires no outbound internet access, **no NAT Gateway** is deployed — achieving real cloud network segmentation without extra cost.
- **Post-MVP Transport Security:** Custom domain (GitHub Student Developer Pack) with **Let's Encrypt TLS** on Nginx (`80` redirects to `443` HTTPS).

### 5.2 Application Authentication, RBAC & Database Least Privilege
- **JWT + `bcrypt` Authentication:**
  - User and Admin passwords are never stored in plaintext; only salted **`bcrypt`** hashes (`users.password_hash`) are persisted.
  - FastAPI issues signed **JWT** tokens carrying `sub` (user ID), `role` (`user` or `admin`), and expiration (`exp`) claims, using a high-entropy `JWT_SECRET_KEY` loaded from `.env`.
  - Locked accounts (`users.is_locked = true`) are rejected immediately during login and on protected token validation middleware.
- **Strict Three-Tier Role-Based Access Control (RBAC):**
  - **Guest (Public):** Read-only access to public market endpoints (OHLCV candlesticks, technical indicators, 30–60d backtest overlays, reconciled 15–30d prediction logs, `T+1` & `T+2..T+5` forecasts, XGBoost vs. LSTM benchmarks).
  - **User (`role = 'user'`):** Authenticated access to own `user_watchlist` and own `saved_forecasts` journal entries (strict ownership filter `WHERE user_id = current_user.id` preventing IDOR across users).
  - **Admin (`role = 'admin'`):** Strictly isolated frontend route (`/admin`) backed by **server-side JWT role verification** on every `/api/admin/*` endpoint. Houses all infrastructure/AIOps telemetry, user lock/unlock management, `pipeline_runs` logs, and manual MLOps job triggers. Frontend route guards are convenience-only; authorization is always enforced in FastAPI dependencies.
- **Database & Cloud Least-Privilege Roles:**
  - **PostgreSQL Split Privileges:** `fastapi_web` holds **`SELECT`-only** permissions on `stock_ohlcv`, `stock_indicators`, `model_predictions`, and `model_metrics` (guaranteeing a compromised web query cannot tamper with market data or AI forecasts) and scoped write permissions solely on `users`, `user_watchlist`, and `saved_forecasts`. All analytical, forecast, telemetry, and pipeline audit writes belong exclusively to `pipeline_rw`.
  - **Azure Managed Identity (Tier 2):** Grants the Azure VM scoped read/write access strictly to the designated Azure Blob Storage container prefixes (`backups/` and `models/`) and read metrics for Azure Monitor — eliminating static storage keys in `.env`.

### 5.3 Data & Statistical Leakage Prevention
- **Secret Management:** Database credentials (`fastapi_web` and `pipeline_rw`), `JWT_SECRET_KEY`, and `TELEGRAM_BOT_TOKEN` reside solely in `.env` (excluded via `.gitignore` alongside SSH keys and certificates). Zero external AI API keys exist.
- **100% In-House Offline Inference:** XGBoost, LSTM (ONNX), and Isolation Forest run locally inside the Azure VM containers. Zero market features, user journals, DB statistics, or server logs are transmitted to third-party AI vendors.
- **AIOps Telemetry Boundary:** Host and PostgreSQL health telemetry stays inside the Azure boundary and is visible only to authenticated Admins (`/admin`), with structured Telegram alerts as the sole external notification channel.
- **Statistical (ML) Anti-Leakage:** Chronological splits, train-only scaler fitting, 60–100 day trailing lookback windows for rolling features, causal historical backtest overlays, and in-memory-only recursive `T+2..T+5` extrapolation (Section 3.4 #6 & #10).

### 5.4 Backup & Disaster Recovery
- **Database Backups:** Automated daily `pg_dump` backups (persisted locally/off-host in Tier 1 and uploaded to **Azure Blob Storage `backups/`** in Tier 2, complemented by Azure PostgreSQL Flexible Server snapshots in Tier 2), covering analytical tables, model predictions/metrics, RBAC user data (`users`, `user_watchlist`, `saved_forecasts`), and operational logs (`aiops_telemetry`, `pipeline_runs`).
- **Versioned Model Rollback:** Pinned model directories (`./models/<version>/` in Tier 1; Azure Blob Storage `models/<version>/` in Tier 2) enable deterministic rollback to a verified model version without retraining on cloud hardware.

### 5.5 Incident Response (AIOps-Assisted, Documentation-Level, Not Live-Simulated)
- **Continuous Sampling & Logging:** Every 15 minutes (`*/15 * * * *`), the AIOps monitor collects `psutil` (CPU, RAM, Disk) and PostgreSQL `pg_stat_activity`/`pg_stat_database` metrics (plus optional Azure Monitor metrics in Tier 2) and scores the vector with `IsolationForest`. **Every record is persisted to `aiops_telemetry` first** before checking `is_anomaly`, ensuring a complete audit trail in the Admin `/admin` console.
- **Alerting & Scope Limit:** When `is_anomaly = true` (or an Azure Monitor alert fires in Tier 2), a structured Telegram Webhook message is dispatched to the Admin with `anomaly_score` and offending metrics. AIOps performs **diagnosis and alerting only — zero automated remediation**.
- **Documented Admin Runbook:**
  1. Receive the Telegram alert and inspect the `/admin` Infrastructure & AIOps Console (`aiops_telemetry` + `pipeline_runs`).
  2. Diagnose the offending resource (CPU/swap pressure, stuck ETL worker, abnormal PostgreSQL locks/connections).
  3. If unauthorized access or compromise is suspected, lock down the Azure VM immediately via **Azure NSG** (deny inbound `80/443` while preserving author-IP SSH `22`) and lock affected user accounts in `/admin` / PostgreSQL.
  4. Rotate `.env` secrets (`JWT_SECRET_KEY`, PostgreSQL passwords, `TELEGRAM_BOT_TOKEN`, Azure credentials if any).
  5. Restore PostgreSQL from the latest verified `pg_dump` backup (Azure Blob Storage `backups/`) and redeploy a pinned model artifact version (`./models/<version>/` or Blob `models/<version>/`).
- **Explicit Constraint:** Incident response is validated via deterministic Admin anomaly simulation (`/api/admin/ops/*`), automated Telegram alerting, and the written Runbook — **never via live destructive/DDoS attack testing** against Azure infrastructure.

---

## 6. Tiered Execution Roadmap

### 🟢 Tier 1 — Live Production MVP on Microsoft Azure VM (Core Defensible Deliverable)
1. **Quantitative Ingestion & Extensible Metadata:** Extract 5-year historical backfill + weekday daily OHLCV via `yfinance` (`target_date` supported) for the 7 US tech tickers (`AAPL`, `MSFT`, `NVDA`, `GOOGL`, `AMZN`, `META`, `TSLA`), seeded in `tickers` with `market` and `sector` metadata.
2. **Leakage-Free Transformation & Feature Engineering:** Clean/deduplicate OHLCV with Pandas and compute rolling indicators (SMA, EMA, RSI, MACD, Bollinger Bands, lagged returns, volume change) using a 60–100 trading-day lookback window from PostgreSQL.
3. **Offline GPU Training & Packaging:** Train and benchmark **XGBoost vs. PyTorch LSTM** (30-day window) on the local RTX 3050 GPU under chronological splits and train-only scalers (RMSE, MAE, MAPE, Directional Accuracy); export `LSTM → ONNX` and `XGBoost + scalers → joblib` into the local `./models/` Docker volume.
4. **Enhanced Batch Inference & Backfill:** Serve CPU-only inference (`onnxruntime` + `joblib`) generating: (a) 30–60 trading-day historical backtest overlays, (b) 15–30 day reconciled historical prediction backfill so live MAE/MAPE cards and logs never show `None` / `—`, (c) primary `T+1` forecast + `T+2..T+5` short-term recursive forecasts (`Tăng`/`Giảm` badge + expected `%` change + uncertainty note), and (d) automatic actual-vs-predicted reconciliation for `model_predictions` and `saved_forecasts`.
5. **FastAPI + React (Vite + Tailwind CSS) Overhaul:** Replace Streamlit completely with a FastAPI REST backend and a compiled React SPA served statically by Nginx (`/api/*` reverse-proxied to FastAPI), delivering a clean **Vietnamese** financial UI with **zero emojis**, **zero raw DB column names**, and interactive candlestick/overlay charts.
6. **JWT + `bcrypt` Auth, User Features & Admin Console:** Implement Guest public views, authenticated User features (`user_watchlist` and `saved_forecasts` self-evaluation journal), and server-enforced Admin routes (`/admin` & `/api/admin/*`) housing the relocated AIOps & Infrastructure Monitor, User Management (lock/unlock), and MLOps Operations Console (`pipeline_runs` + manual triggers for ETL sync, Batch Inference, and AIOps anomaly simulation).
7. **PostgreSQL Least-Privilege Isolation:** Enforce `fastapi_web` (read-only on analytical/model tables; write access strictly on `users`, `user_watchlist`, `saved_forecasts`) separate from `pipeline_rw` (worker writes).
8. **Azure VM Deployment, NSG Hardening & `crontab` Automation:** Deploy the Docker Compose stack (`nginx`, `fastapi`, `postgres`, workers) on a single Ubuntu **Azure VM** (2 GB RAM + 2–4 GB Swap), harden **Azure NSG** (public web via Nginx only; SSH `22` to author IP; `5432` blocked externally), manage secrets via `.env` + `.gitignore`, and schedule unattended Ubuntu `crontab` jobs for daily ETL + Inference (`0 22 * * 1-5` UTC) and 15-minute Isolation Forest AIOps monitoring (`*/15 * * * *`) with Telegram alerting.

### 🟣 Final Deployment Polish (Post-MVP Production Hardening)
1. Provision a custom domain via the **GitHub Student Developer Pack** and map DNS records to the Azure VM public IP.
2. Enable **Let's Encrypt HTTPS/TLS** on **Nginx** (ports `80/443`, automatic HTTP → HTTPS redirect, and TLS renewal cron).

### 🟡 Tier 2 — Cloud-Native Upgrade Path on Microsoft Azure (After Tier 1 Is Stable)
1. Provision an **Azure VNet** with Public and Private Subnet segmentation (no NAT Gateway required).
2. Migrate containerized PostgreSQL to **Azure Database for PostgreSQL — Flexible Server** with **Private Access** in the Private Subnet (no public endpoint; `5432` reachable from VM subnet only).
3. Configure **Azure Blob Storage** accessed keyless via **Azure Managed Identity** for automated daily `pg_dump` backups (`backups/`) and the versioned **Model Registry** (`models/<version>/`).
4. Integrate **Azure Monitor** VM metrics and alert rules as a secondary cloud telemetry/alerting path alongside the local `IsolationForest` AIOps monitor and Incident Runbook.
5. Upgrade scheduling from Ubuntu `crontab` to **Apache Airflow** (`LocalExecutor` or `SequentialExecutor` tuned for 2 GB RAM) orchestrating `ETL → Feature Engineering → Batch Inference → Reconciliation → Azure Blob Backup`.

### 🔵 Tier 3 — Stretch Goals (Only If Tier 1 + Tier 2 Complete Ahead of Schedule)
1. GitHub Actions CI/CD pipeline for automated React static builds, FastAPI/worker Docker image verification, and Azure VM deployment.
2. Multi-market / multi-sector ticker onboarding (e.g., additional US sectors or VN equities) leveraging the extensible `tickers` (`market`, `sector`) schema without DDL changes.
3. Selenium/BeautifulSoup as an optional secondary/fallback extraction source (never primary).
4. Grafana internal infrastructure dashboard or walk-forward hyperparameter retraining reports.

---

## 7. 📌 AI Context-Parsing Summary (For Future Reference)

| If asked about... | The binding v4 answer is... |
|---|---|
| **Which document version is authoritative?** | **`Overview_v4_EN.md` (v4)** — it supersedes `Overview_v3_EN.md` (v3) and all earlier versions. |
| **Should custom ML/AI models be trained?** | **Yes — mandatory.** Forecasting uses custom-trained **XGBoost** vs. **PyTorch LSTM**; AIOps uses custom-trained **Isolation Forest** (`scikit-learn`). |
| **Is calling any external hosted AI / LLM API allowed?** | **No — strictly prohibited.** Zero third-party generative-AI API calls, zero AI vendor API keys, and zero text/sentiment analysis anywhere in the codebase. |
| **Where is model training done, and how are models served?** | Trained **offline only** on the author's local **RTX 3050 GPU** workstation. Served on the Azure VM CPU via **ONNX + `onnxruntime`** (LSTM) and **`joblib`** (XGBoost + scalers). **Never install PyTorch or TensorFlow on the Azure VM.** |
| **What replaces Streamlit in v4?** | **React (Vite + Tailwind CSS)** static SPA served directly by **Nginx**, backed by a Python **FastAPI** REST API (`/api/*` proxied by Nginx). Streamlit is completely retired, lowering RAM usage on the 2 GB VM. |
| **What are the mandatory UI/UX rules?** | Clean, professional financial dashboard localized in **Vietnamese** for end-users: **zero emojis**, **zero raw database column names** (`trade_date`, `predicted_close`, etc. never shown raw), and interactive candlestick/line charts (TradingView Lightweight Charts or Recharts/Plotly.js). |
| **How are AI forecasts displayed in v4?** | Three required layers: (1) **30–60 trading-day historical backtest overlay** (XGBoost & LSTM predicted closes plotted over actual prices), (2) **15–30 day reconciled historical backfill** so live MAE/MAPE cards and logs never show empty `None` / `—` placeholders, and (3) **3–5 trading-day forecast** clearly separating primary next-day **`T+1`** from recursive **`T+2..T+5`** extrapolation (using existing frozen models without retraining), showing a **`Tăng` / `Giảm`** Trend badge, expected `%` change, and increasing uncertainty note. |
| **How do Authentication and RBAC work?** | Stateless **JWT** authentication with **`bcrypt`** password hashing across 3 tiers: **Guest** (public charts, overlays, 3–5d forecasts, benchmarks), **User** (`user_watchlist` + `saved_forecasts` personal journal with auto-reconciled `actual_close` & error after target date close), and **Admin** (strictly isolated `/admin` route & server-enforced `/api/admin/*` endpoints). |
| **Where is AIOps / server monitoring shown in v4?** | **Exclusively inside `/admin` (`/api/admin/*`) for Admins** — completely removed from Guest and standard User views. Admin also manages users (lock/unlock) and MLOps operations (`pipeline_runs` log + manual triggers for ETL sync, Batch Inference, and AIOps anomaly simulation). |
| **How are PostgreSQL permissions enforced in v4?** | Least-privilege split: the FastAPI web role (`fastapi_web`) has **`SELECT`-only (read-only)** access on analytical/model tables (`stock_ohlcv`, `stock_indicators`, `model_predictions`, `model_metrics`) and write access **strictly** on application tables (`users`, `user_watchlist`, `saved_forecasts`). The worker role (`pipeline_rw`) owns writes to analytical, model, `aiops_telemetry`, and `pipeline_runs` tables. |
| **How is ticker extensibility handled?** | Initial ingestion covers the 7 locked US tech stocks (`AAPL`, `MSFT`, `NVDA`, `GOOGL`, `AMZN`, `META`, `TSLA`) via `yfinance` (5-year backfill + weekday daily batch), backed by extensible `market` and `sector` ticker metadata so adding future US/VN stocks or sectors requires no schema rewrite. |
| **How is data leakage prevented?** | Strict chronological Train/Val/Test split (no shuffling), scalers fit on train split only, 60–100 trading-day trailing lookback window read from PostgreSQL before computing rolling indicators, exact 30-trading-day sequence for LSTM, and in-memory-only recursive `T+2..T+5` roll-forward. |
| **Should PySpark or real-time streaming be used?** | **No.** Pandas only (PySpark excluded) and daily batch only (no real-time streaming). |
| **What cloud platform is used in v4?** | **Microsoft Azure** (replaces all AWS references). **Tier 1 (Live MVP):** Single Ubuntu Azure VM (2 GB RAM + 2–4 GB Swap), **Azure NSG** firewall (web via Nginx only; SSH `22` to author IP; `5432` blocked externally), Docker Compose internal bridge (`nginx`, `fastapi`, `postgres`, workers), local `./models/` volume, and Ubuntu `crontab` (`0 22 * * 1-5` UTC daily ETL/inference; `*/15 * * * *` AIOps). **Post-MVP Polish:** Custom domain (GitHub Student Pack) + Let's Encrypt HTTPS (`80/443`) on Nginx. |
| **What is the Tier 2 Cloud-Native upgrade path?** | **Azure VNet** (Public/Private Subnets, no NAT Gateway), **Azure Database for PostgreSQL Flexible Server** (Private Access, no public endpoint), **Azure Blob Storage** (`backups/` for daily `pg_dump` + `models/` versioned Model Registry via **Azure Managed Identity**), **Azure Monitor** alerts, and **Apache Airflow** (`LocalExecutor`/`SequentialExecutor`). |
| **How does AIOps operate and alert?** | Samples `psutil` + PostgreSQL `pg_stat_activity`/`pg_stat_database` (+ Tier 2 Azure Monitor) every 15 minutes, scores locally with `IsolationForest`, **always logs every sample to `aiops_telemetry` first**, and sends a structured **Telegram Webhook** alert on anomaly. Diagnosis/alerting only — no automated remediation and no live attack/DDoS simulation (manual recovery follows the Runbook). |
