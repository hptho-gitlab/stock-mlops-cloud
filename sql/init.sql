-- Stock MLOps Cloud - PostgreSQL Schema & Least-Privilege Roles
-- Executed automatically on first container initialization.

-- 1. Raw & Cleaned OHLCV Market Data
CREATE TABLE IF NOT EXISTS stock_ohlcv (
    ticker      VARCHAR(10) NOT NULL,
    trade_date  DATE NOT NULL,
    open        NUMERIC NOT NULL,
    high        NUMERIC NOT NULL,
    low         NUMERIC NOT NULL,
    close       NUMERIC NOT NULL,
    adj_close   NUMERIC NOT NULL,
    volume      BIGINT NOT NULL CHECK (volume >= 0),
    created_at  TIMESTAMP NOT NULL DEFAULT NOW(),
    PRIMARY KEY (ticker, trade_date)
);

CREATE INDEX IF NOT EXISTS idx_stock_ohlcv_trade_date
    ON stock_ohlcv (trade_date DESC);

-- 2. Engineered Technical Indicators
CREATE TABLE IF NOT EXISTS stock_indicators (
    ticker        VARCHAR(10) NOT NULL,
    trade_date    DATE NOT NULL,
    sma_20        NUMERIC NOT NULL,
    ema_12        NUMERIC NOT NULL,
    ema_26        NUMERIC NOT NULL,
    rsi_14        NUMERIC NOT NULL,
    macd          NUMERIC NOT NULL,
    macd_signal   NUMERIC NOT NULL,
    bb_upper      NUMERIC NOT NULL,
    bb_lower      NUMERIC NOT NULL,
    return_1d     NUMERIC NOT NULL,
    return_5d     NUMERIC NOT NULL,
    volume_change NUMERIC NOT NULL,
    created_at    TIMESTAMP NOT NULL DEFAULT NOW(),
    PRIMARY KEY (ticker, trade_date),
    FOREIGN KEY (ticker, trade_date)
        REFERENCES stock_ohlcv (ticker, trade_date)
        ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_stock_indicators_trade_date
    ON stock_indicators (trade_date DESC);

-- 3. Batch Inference Predictions & Error Tracking
CREATE TABLE IF NOT EXISTS model_predictions (
    id              SERIAL PRIMARY KEY,
    ticker          VARCHAR(10) NOT NULL,
    trade_date      DATE NOT NULL,
    target_date     DATE NOT NULL,
    model_name      VARCHAR(30) NOT NULL,
    model_version   VARCHAR(50) NOT NULL,
    predicted_close NUMERIC NOT NULL,
    actual_close    NUMERIC,
    abs_error       NUMERIC,
    pct_error       NUMERIC,
    created_at      TIMESTAMP NOT NULL DEFAULT NOW(),
    UNIQUE (ticker, target_date, model_name, model_version)
);

CREATE INDEX IF NOT EXISTS idx_model_predictions_lookup
    ON model_predictions (ticker, target_date DESC, model_name);

-- 4. Offline Model Evaluation Metrics
CREATE TABLE IF NOT EXISTS model_metrics (
    id                   SERIAL PRIMARY KEY,
    model_name           VARCHAR(30) NOT NULL,
    model_version        VARCHAR(50) NOT NULL,
    ticker               VARCHAR(10) NOT NULL,
    split_type           VARCHAR(20) NOT NULL,
    rmse                 NUMERIC NOT NULL,
    mae                  NUMERIC NOT NULL,
    mape                 NUMERIC NOT NULL,
    directional_accuracy NUMERIC NOT NULL,
    evaluated_at         TIMESTAMP NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_model_metrics_lookup
    ON model_metrics (ticker, model_name, evaluated_at DESC);

-- 5. AIOps Infrastructure & Database Telemetry
CREATE TABLE IF NOT EXISTS aiops_telemetry (
    id                    SERIAL PRIMARY KEY,
    recorded_at           TIMESTAMP NOT NULL DEFAULT NOW(),
    cpu_percent           NUMERIC NOT NULL,
    ram_percent           NUMERIC NOT NULL,
    disk_percent          NUMERIC NOT NULL,
    db_active_connections INT NOT NULL,
    db_long_queries       INT NOT NULL,
    db_locks              INT NOT NULL,
    anomaly_score         NUMERIC NOT NULL,
    is_anomaly            BOOLEAN NOT NULL,
    db_cache_hit_ratio    NUMERIC,
    db_size_mb            NUMERIC,
    diagnostic_summary    TEXT,
    alert_sent            BOOLEAN NOT NULL DEFAULT FALSE
);

CREATE INDEX IF NOT EXISTS idx_aiops_telemetry_recorded_at
    ON aiops_telemetry (recorded_at DESC);

-- 6. Least-Privilege Read-Only Role for Streamlit Dashboard
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'streamlit_ro') THEN
        CREATE ROLE streamlit_ro WITH LOGIN PASSWORD 'streamlit_ro_pass';
    END IF;
    EXECUTE format('GRANT CONNECT ON DATABASE %I TO streamlit_ro', current_database());
END
$$;

GRANT USAGE ON SCHEMA public TO streamlit_ro;
GRANT SELECT ON ALL TABLES IN SCHEMA public TO streamlit_ro;
ALTER DEFAULT PRIVILEGES IN SCHEMA public GRANT SELECT ON TABLES TO streamlit_ro;
