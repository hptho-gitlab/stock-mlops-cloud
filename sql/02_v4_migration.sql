-- =============================================================================
-- Stock MLOps Cloud (v4) - Idempotent Schema Migration & Least-Privilege Roles
-- Safe to run repeatedly on an existing database: NEVER drops or truncates
-- stock_ohlcv, stock_indicators, model_metrics, model_predictions, or telemetry.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- 1. Extensible Instrument Reference Metadata (`tickers`)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS tickers (
    ticker       VARCHAR(10) PRIMARY KEY,
    company_name VARCHAR(120) NOT NULL,
    market       VARCHAR(16) NOT NULL DEFAULT 'US',
    sector       VARCHAR(64) NOT NULL DEFAULT 'Technology',
    currency     VARCHAR(10) NOT NULL DEFAULT 'USD',
    is_active    BOOLEAN NOT NULL DEFAULT TRUE
);

INSERT INTO tickers (ticker, company_name, market, sector, currency, is_active)
VALUES
    ('AAPL',  'Apple Inc.',              'US', 'Technology', 'USD', TRUE),
    ('MSFT',  'Microsoft Corporation',   'US', 'Technology', 'USD', TRUE),
    ('NVDA',  'NVIDIA Corporation',      'US', 'Technology', 'USD', TRUE),
    ('GOOGL', 'Alphabet Inc.',           'US', 'Technology', 'USD', TRUE),
    ('AMZN',  'Amazon.com, Inc.',        'US', 'Technology', 'USD', TRUE),
    ('META',  'Meta Platforms, Inc.',    'US', 'Technology', 'USD', TRUE),
    ('TSLA',  'Tesla, Inc.',             'US', 'Technology', 'USD', TRUE)
ON CONFLICT (ticker) DO UPDATE
SET company_name = EXCLUDED.company_name,
    market       = EXCLUDED.market,
    sector       = EXCLUDED.sector,
    currency     = EXCLUDED.currency;

-- -----------------------------------------------------------------------------
-- 2. Upgrade `model_predictions` for Multi-Horizon (T+1 .. T+5) & Overlays
-- -----------------------------------------------------------------------------
ALTER TABLE model_predictions
    ADD COLUMN IF NOT EXISTS horizon_step SMALLINT NOT NULL DEFAULT 1;

ALTER TABLE model_predictions
    ADD COLUMN IF NOT EXISTS expected_pct_change DOUBLE PRECISION;

ALTER TABLE model_predictions
    ADD COLUMN IF NOT EXISTS trend_label VARCHAR(16);

-- Backfill expected_pct_change and trend_label for any pre-existing v3 rows
UPDATE model_predictions AS p
SET expected_pct_change = ROUND(
        (((p.predicted_close::double precision - o.close::double precision)
          / NULLIF(o.close::double precision, 0.0)) * 100.0)::numeric,
        6
    )::double precision,
    trend_label = CASE
        WHEN p.predicted_close >= o.close THEN 'Tăng'
        ELSE 'Giảm'
    END
FROM stock_ohlcv AS o
WHERE o.ticker = p.ticker
  AND o.trade_date = p.trade_date
  AND (p.expected_pct_change IS NULL OR p.trend_label IS NULL);

DO $$
DECLARE
    rec RECORD;
BEGIN
    -- Drop legacy 4-column unique constraint(s): UNIQUE (ticker, target_date, model_name, model_version)
    FOR rec IN
        SELECT c.conname
        FROM pg_constraint c
        WHERE c.conrelid = 'model_predictions'::regclass
          AND c.contype = 'u'
          AND pg_get_constraintdef(c.oid) = 'UNIQUE (ticker, target_date, model_name, model_version)'
    LOOP
        EXECUTE format('ALTER TABLE model_predictions DROP CONSTRAINT %I', rec.conname);
    END LOOP;

    -- Add v4 6-column unique constraint: (ticker, trade_date, target_date, horizon_step, model_name, model_version)
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint c
        WHERE c.conrelid = 'model_predictions'::regclass
          AND c.contype = 'u'
          AND pg_get_constraintdef(c.oid) = 'UNIQUE (ticker, trade_date, target_date, horizon_step, model_name, model_version)'
    ) THEN
        ALTER TABLE model_predictions
            ADD CONSTRAINT uq_model_predictions_horizon
            UNIQUE (ticker, trade_date, target_date, horizon_step, model_name, model_version);
    END IF;

    -- Check constraint on horizon_step (1 = primary T+1, 2..5 = recursive T+2..T+5)
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint c
        WHERE c.conrelid = 'model_predictions'::regclass
          AND c.conname = 'chk_model_predictions_horizon_step'
    ) THEN
        ALTER TABLE model_predictions
            ADD CONSTRAINT chk_model_predictions_horizon_step
            CHECK (horizon_step BETWEEN 1 AND 5);
    END IF;

    -- Check constraint on Vietnamese trend_label
    IF NOT EXISTS (
        SELECT 1
        FROM pg_constraint c
        WHERE c.conrelid = 'model_predictions'::regclass
          AND c.conname = 'chk_model_predictions_trend_label'
    ) THEN
        ALTER TABLE model_predictions
            ADD CONSTRAINT chk_model_predictions_trend_label
            CHECK (trend_label IS NULL OR trend_label IN ('Tăng', 'Giảm'));
    END IF;
END
$$;

CREATE INDEX IF NOT EXISTS idx_model_predictions_horizon_lookup
    ON model_predictions (ticker, horizon_step, target_date DESC, model_name);

CREATE INDEX IF NOT EXISTS idx_model_predictions_trade_date
    ON model_predictions (ticker, trade_date DESC, horizon_step);

-- Ensure diagnostic columns exist on aiops_telemetry
ALTER TABLE aiops_telemetry ADD COLUMN IF NOT EXISTS db_cache_hit_ratio NUMERIC;
ALTER TABLE aiops_telemetry ADD COLUMN IF NOT EXISTS db_size_mb NUMERIC;
ALTER TABLE aiops_telemetry ADD COLUMN IF NOT EXISTS diagnostic_summary TEXT;
ALTER TABLE aiops_telemetry ADD COLUMN IF NOT EXISTS alert_sent BOOLEAN NOT NULL DEFAULT FALSE;

-- -----------------------------------------------------------------------------
-- 3. Application Auth, Personalization, Journal & Admin MLOps Audit Tables
-- -----------------------------------------------------------------------------

-- 3a. Registered User & Admin Accounts (JWT + bcrypt RBAC)
CREATE TABLE IF NOT EXISTS users (
    id            SERIAL PRIMARY KEY,
    email         VARCHAR(255) UNIQUE NOT NULL,
    password_hash VARCHAR(255) NOT NULL,
    full_name     VARCHAR(120) NOT NULL,
    role          VARCHAR(16) NOT NULL DEFAULT 'user' CHECK (role IN ('user', 'admin')),
    is_locked     BOOLEAN NOT NULL DEFAULT FALSE,
    created_at    TIMESTAMP NOT NULL DEFAULT NOW(),
    last_login_at TIMESTAMP
);

-- 3b. User Personal Watchlist
CREATE TABLE IF NOT EXISTS user_watchlist (
    user_id    INTEGER NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    ticker     VARCHAR(10) NOT NULL REFERENCES tickers (ticker) ON DELETE CASCADE,
    created_at TIMESTAMP NOT NULL DEFAULT NOW(),
    PRIMARY KEY (user_id, ticker)
);

CREATE INDEX IF NOT EXISTS idx_user_watchlist_user_id
    ON user_watchlist (user_id, created_at DESC);

-- 3c. User Saved Forecasts & Self-Evaluation Journal
CREATE TABLE IF NOT EXISTS saved_forecasts (
    id                  SERIAL PRIMARY KEY,
    user_id             INTEGER NOT NULL REFERENCES users (id) ON DELETE CASCADE,
    ticker              VARCHAR(10) NOT NULL REFERENCES tickers (ticker) ON DELETE CASCADE,
    trade_date          DATE NOT NULL,
    target_date         DATE NOT NULL,
    horizon_step        SMALLINT NOT NULL DEFAULT 1 CHECK (horizon_step BETWEEN 1 AND 5),
    model_name          VARCHAR(30) NOT NULL,
    model_version       VARCHAR(50) NOT NULL,
    predicted_close     NUMERIC NOT NULL,
    trend_label         VARCHAR(16) NOT NULL CHECK (trend_label IN ('Tăng', 'Giảm')),
    expected_pct_change DOUBLE PRECISION NOT NULL,
    personal_note       TEXT,
    actual_close        NUMERIC,
    abs_error           NUMERIC,
    pct_error           NUMERIC,
    created_at          TIMESTAMP NOT NULL DEFAULT NOW(),
    reconciled_at       TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_saved_forecasts_user_created
    ON saved_forecasts (user_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_saved_forecasts_pending_reconcile
    ON saved_forecasts (ticker, target_date)
    WHERE actual_close IS NULL;

-- 3d. Admin MLOps Pipeline Execution Audit Log
CREATE TABLE IF NOT EXISTS pipeline_runs (
    id                   SERIAL PRIMARY KEY,
    job_type             VARCHAR(50) NOT NULL,
    trigger_source       VARCHAR(50) NOT NULL DEFAULT 'cli',
    triggered_by_user_id INTEGER REFERENCES users (id) ON DELETE SET NULL,
    status               VARCHAR(20) NOT NULL CHECK (status IN ('running', 'success', 'failed')),
    started_at           TIMESTAMP NOT NULL DEFAULT NOW(),
    finished_at          TIMESTAMP,
    records_affected     INTEGER NOT NULL DEFAULT 0,
    summary_message      TEXT
);

CREATE INDEX IF NOT EXISTS idx_pipeline_runs_started_at
    ON pipeline_runs (started_at DESC);

-- -----------------------------------------------------------------------------
-- 4. Least-Privilege PostgreSQL Roles (`fastapi_web` vs. `pipeline_rw`)
-- -----------------------------------------------------------------------------
DO $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'fastapi_web') THEN
        CREATE ROLE fastapi_web WITH LOGIN PASSWORD 'fastapi_web_pass';
    END IF;

    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'pipeline_rw') THEN
        CREATE ROLE pipeline_rw WITH LOGIN PASSWORD 'pipeline_rw_pass';
    END IF;

    EXECUTE format('GRANT CONNECT ON DATABASE %I TO fastapi_web', current_database());
    EXECUTE format('GRANT CONNECT ON DATABASE %I TO pipeline_rw', current_database());
END
$$;

GRANT USAGE ON SCHEMA public TO fastapi_web, pipeline_rw;

-- Reset prior table/sequence grants for deterministic least-privilege boundaries
REVOKE ALL PRIVILEGES ON ALL TABLES IN SCHEMA public FROM fastapi_web;
REVOKE ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public FROM fastapi_web;

REVOKE ALL PRIVILEGES ON ALL TABLES IN SCHEMA public FROM pipeline_rw;
REVOKE ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public FROM pipeline_rw;

-- `fastapi_web`: strictly READ-ONLY (`SELECT`) on analytical, model, telemetry, and ops tables
GRANT SELECT ON TABLE
    tickers,
    stock_ohlcv,
    stock_indicators,
    model_predictions,
    model_metrics,
    aiops_telemetry,
    pipeline_runs
TO fastapi_web;

-- `fastapi_web`: scoped transactional RW ONLY on application tables (+ sequence usage)
GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE
    users,
    user_watchlist,
    saved_forecasts
TO fastapi_web;

GRANT USAGE, SELECT ON SEQUENCE
    users_id_seq,
    saved_forecasts_id_seq
TO fastapi_web;

-- `pipeline_rw`: worker RW on analytical, model, telemetry, and pipeline_runs tables
GRANT SELECT, INSERT, UPDATE ON TABLE
    tickers,
    stock_ohlcv,
    stock_indicators,
    model_predictions,
    model_metrics,
    aiops_telemetry,
    pipeline_runs
TO pipeline_rw;

-- `pipeline_rw`: post-close reconciliation (`SELECT, UPDATE`) on `saved_forecasts`, zero write access on `users` / `user_watchlist`
GRANT SELECT, UPDATE ON TABLE saved_forecasts TO pipeline_rw;
GRANT SELECT ON TABLE users TO pipeline_rw;

GRANT USAGE, SELECT ON SEQUENCE
    model_predictions_id_seq,
    model_metrics_id_seq,
    aiops_telemetry_id_seq,
    pipeline_runs_id_seq
TO pipeline_rw;
