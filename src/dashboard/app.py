"""US Stock MLOps & AIOps Platform - Streamlit + Plotly dashboard.

Security: connects to PostgreSQL ONLY with the least-privilege read-only role
(``STREAMLIT_DB_USER`` / ``STREAMLIT_DB_PASSWORD``, default ``streamlit_ro``).
This module is intentionally self-contained (no ML runtimes, no write access).

Run locally:
    streamlit run src/dashboard/app.py
"""

from __future__ import annotations

import os
from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from plotly.subplots import make_subplots
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

load_dotenv()

# --------------------------------------------------------------------------- #
# Constants & theme
# --------------------------------------------------------------------------- #
TICKERS = ["AAPL", "MSFT", "NVDA", "GOOGL", "AMZN", "META", "TSLA"]
TIMEFRAMES = {"60D": 60, "6M": 126, "1Y": 252, "ALL": None}
MODEL_VERSIONS = ["v1"]
MODEL_LABELS = {"xgboost": "XGBoost", "lstm": "LSTM (ONNX)"}

BG = "#0b1220"
PANEL = "#111a2e"
GRID = "rgba(148,163,184,0.12)"
TEXT = "#e2e8f0"
MUTED = "#94a3b8"
UP = "#22c55e"
DOWN = "#ef4444"
COLOR_XGB = "#f59e0b"
COLOR_LSTM = "#a855f7"
COLOR_SMA = "#38bdf8"
COLOR_EMA12 = "#f472b6"
COLOR_EMA26 = "#facc15"
COLOR_BB = "rgba(148,163,184,0.7)"

st.set_page_config(
    page_title="US Stock MLOps & AIOps Platform",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    f"""
    <style>
      .stApp {{ background-color: {BG}; }}
      section[data-testid="stSidebar"] {{ background-color: #0e1628; }}
      div[data-testid="stMetric"] {{
          background: linear-gradient(145deg, {PANEL} 0%, #0f1a30 100%);
          border: 1px solid rgba(148,163,184,0.18);
          border-radius: 12px;
          padding: 14px 18px;
      }}
      div[data-testid="stMetricLabel"] p {{ color: {MUTED}; font-size: 0.85rem; }}
      .block-container {{ padding-top: 1.6rem; }}
      .app-subtitle {{ color: {MUTED}; margin-top: -0.6rem; font-size: 0.95rem; }}
      .stTabs [data-baseweb="tab-list"] {{ gap: 6px; }}
      .stTabs [data-baseweb="tab"] {{
          background-color: {PANEL}; border-radius: 8px 8px 0 0; padding: 8px 16px;
      }}
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- #
# Data access (read-only role)
# --------------------------------------------------------------------------- #
def _read_only_url() -> str:
    rds_host = (os.getenv("DB_HOST") or "").strip()
    host = rds_host or os.getenv("POSTGRES_HOST", "localhost")
    port = (os.getenv("DB_PORT") if rds_host else None) or os.getenv("POSTGRES_PORT", "5432")
    db = (os.getenv("DB_NAME") if rds_host else None) or os.getenv("POSTGRES_DB", "stock_mlops")
    user = os.getenv("STREAMLIT_DB_USER", "streamlit_ro")
    password = os.getenv("STREAMLIT_DB_PASSWORD", "streamlit_ro_pass")
    return f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{db}"


@st.cache_resource(show_spinner=False)
def get_ro_engine() -> Engine:
    return create_engine(
        _read_only_url(),
        pool_pre_ping=True,
        pool_size=2,
        max_overflow=2,
        connect_args={"options": "-c default_transaction_read_only=on"},
    )


def _query(sql: str, params: dict | None = None) -> pd.DataFrame:
    with get_ro_engine().connect() as conn:
        return pd.read_sql(text(sql), conn, params=params or {})


def _to_float(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df


@st.cache_data(ttl=300, show_spinner=False)
def load_market_data(ticker: str) -> pd.DataFrame:
    df = _query(
        """
        SELECT o.trade_date, o.open, o.high, o.low, o.close, o.volume,
               i.sma_20, i.ema_12, i.ema_26, i.rsi_14, i.macd, i.macd_signal,
               i.bb_upper, i.bb_lower
        FROM stock_ohlcv o
        LEFT JOIN stock_indicators i
               ON o.ticker = i.ticker AND o.trade_date = i.trade_date
        WHERE o.ticker = :ticker
        ORDER BY o.trade_date ASC
        """,
        {"ticker": ticker},
    )
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    return _to_float(
        df,
        ["open", "high", "low", "close", "volume", "sma_20", "ema_12", "ema_26",
         "rsi_14", "macd", "macd_signal", "bb_upper", "bb_lower"],
    )


@st.cache_data(ttl=300, show_spinner=False)
def load_predictions(ticker: str, version: str) -> pd.DataFrame:
    df = _query(
        """
        SELECT trade_date, target_date, model_name, model_version,
               predicted_close, actual_close, abs_error, pct_error, created_at
        FROM model_predictions
        WHERE ticker = :ticker AND model_version = :version
        ORDER BY target_date ASC, model_name ASC
        """,
        {"ticker": ticker, "version": version},
    )
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df["target_date"] = pd.to_datetime(df["target_date"])
    return _to_float(df, ["predicted_close", "actual_close", "abs_error", "pct_error"])


@st.cache_data(ttl=300, show_spinner=False)
def load_live_tracking(version: str) -> pd.DataFrame:
    df = _query(
        """
        SELECT ticker, model_name,
               COUNT(*)                         AS reconciled,
               AVG(pct_error)                   AS live_mape,
               AVG(abs_error)                   AS live_mae,
               SQRT(AVG(abs_error * abs_error)) AS live_rmse
        FROM model_predictions
        WHERE model_version = :version AND actual_close IS NOT NULL
        GROUP BY ticker, model_name
        ORDER BY ticker, model_name
        """,
        {"version": version},
    )
    return _to_float(df, ["live_mape", "live_mae", "live_rmse"])


@st.cache_data(ttl=300, show_spinner=False)
def load_model_metrics(version: str) -> pd.DataFrame:
    df = _query(
        """
        SELECT DISTINCT ON (ticker, model_name)
               ticker, model_name, model_version, split_type,
               rmse, mae, mape, directional_accuracy, evaluated_at
        FROM model_metrics
        WHERE model_version = :version AND split_type = 'test'
        ORDER BY ticker, model_name, evaluated_at DESC
        """,
        {"version": version},
    )
    return _to_float(df, ["rmse", "mae", "mape", "directional_accuracy"])


@st.cache_data(ttl=60, show_spinner=False)
def load_aiops_telemetry(limit: int = 2000) -> pd.DataFrame:
    df = _query(
        """
        SELECT recorded_at, cpu_percent, ram_percent, disk_percent,
               db_active_connections, db_long_queries, db_locks,
               db_cache_hit_ratio, db_size_mb,
               anomaly_score, is_anomaly, alert_sent, diagnostic_summary
        FROM aiops_telemetry
        ORDER BY recorded_at DESC
        LIMIT :limit
        """,
        {"limit": limit},
    )
    df["recorded_at"] = pd.to_datetime(df["recorded_at"])
    return _to_float(df, ["cpu_percent", "ram_percent", "disk_percent", "anomaly_score",
                          "db_cache_hit_ratio", "db_size_mb"])


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def style_figure(fig: go.Figure, height: int) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor=PANEL,
        plot_bgcolor=PANEL,
        font=dict(color=TEXT, size=12),
        margin=dict(l=10, r=10, t=40, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    bgcolor="rgba(0,0,0,0)"),
        hovermode="x unified",
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False, showspikes=True, spikecolor=MUTED,
                     spikethickness=1)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def trading_rangebreaks(dates: pd.Series) -> list[dict]:
    """Hide weekends and exchange holidays (missing business days) on date axes."""
    if dates.empty:
        return []
    all_bdays = pd.bdate_range(dates.min(), dates.max())
    missing = all_bdays.difference(pd.DatetimeIndex(dates))
    breaks: list[dict] = [dict(bounds=["sat", "mon"])]
    if len(missing):
        breaks.append(dict(values=[d.strftime("%Y-%m-%d") for d in missing]))
    return breaks


def rsi_regime(rsi: float | None) -> tuple[str, str]:
    if rsi is None or np.isnan(rsi):
        return "N/A", "off"
    if rsi >= 70:
        return "Overbought", "inverse"
    if rsi <= 30:
        return "Oversold", "normal"
    return "Neutral", "off"


def latest_forecast(preds: pd.DataFrame, model: str) -> pd.Series | None:
    sub = preds[(preds["model_name"] == model) & (preds["actual_close"].isna())]
    if sub.empty:
        sub = preds[preds["model_name"] == model]
    if sub.empty:
        return None
    return sub.sort_values("target_date").iloc[-1]


def fmt_money(v: float | None) -> str:
    return "—" if v is None or pd.isna(v) else f"${v:,.2f}"


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.markdown("## 📊 Control Panel")
    ticker = st.selectbox("Ticker", TICKERS, index=0)
    timeframe = st.radio("Timeframe", list(TIMEFRAMES.keys()), index=0, horizontal=True)
    st.markdown("**Chart Overlays**")
    show_sma = st.checkbox("SMA 20", value=True)
    show_ema = st.checkbox("EMA 12/26", value=False)
    show_bb = st.checkbox("Bollinger Bands", value=False)
    st.markdown("---")
    version = st.selectbox("Model Version", MODEL_VERSIONS, index=0)
    if st.button("🔄 Refresh data", width="stretch"):
        st.cache_data.clear()
        st.rerun()
    st.caption(
        "Read-only PostgreSQL role · cached 5 min\n\n"
        "Models: XGBoost (joblib) vs. LSTM (ONNX) — custom-trained in-house."
    )

# --------------------------------------------------------------------------- #
# Load data
# --------------------------------------------------------------------------- #
st.markdown("# 📈 US Stock MLOps & AIOps Platform")
st.markdown(
    "<div class='app-subtitle'>Automated yfinance ETL · Technical indicators · "
    "XGBoost vs. LSTM (ONNX) next-day forecasts · Isolation Forest AIOps</div>",
    unsafe_allow_html=True,
)

try:
    market = load_market_data(ticker)
    preds = load_predictions(ticker, version)
except Exception as exc:  # noqa: BLE001 - surface DB problems cleanly in the UI
    st.error(
        "Unable to reach PostgreSQL with the read-only dashboard role. "
        "Check that the database is running and the STREAMLIT_DB_* credentials are valid."
    )
    st.caption(f"Details: {type(exc).__name__}")
    st.stop()

if market.empty:
    st.warning(f"No market data found for {ticker}. Run the ETL backfill first.")
    st.stop()

window = TIMEFRAMES[timeframe]
view = market.tail(window).copy() if window else market.copy()
view_start = view["trade_date"].min()
preds_view = preds[preds["target_date"] >= view_start].copy()

latest = market.iloc[-1]
prev_close = market["close"].iloc[-2] if len(market) > 1 else np.nan
day_change_pct = (latest["close"] / prev_close - 1.0) * 100.0 if prev_close else np.nan

st.caption(f"Data as of **{latest['trade_date']:%Y-%m-%d}** · Ticker **{ticker}** · "
           f"Model version **{version}**")

# --------------------------------------------------------------------------- #
# KPI row
# --------------------------------------------------------------------------- #
k1, k2, k3, k4 = st.columns(4)
k1.metric(
    f"Latest Close ({latest['trade_date']:%b %d})",
    fmt_money(latest["close"]),
    f"{day_change_pct:+.2f}% (1D)" if pd.notna(day_change_pct) else None,
)

for col, model in ((k2, "xgboost"), (k3, "lstm")):
    fc = latest_forecast(preds, model)
    if fc is None:
        col.metric(f"Next-Day {MODEL_LABELS[model]} Forecast", "—", "No predictions yet",
                   delta_color="off")
        continue
    delta = (fc["predicted_close"] / latest["close"] - 1.0) * 100.0
    col.metric(
        f"Next-Day {MODEL_LABELS[model]} Forecast ({fc['target_date']:%b %d})",
        fmt_money(fc["predicted_close"]),
        f"{delta:+.2f}% vs. last close",
    )

rsi_val = latest["rsi_14"]
regime, regime_color = rsi_regime(rsi_val)
k4.metric(
    "RSI-14 Regime",
    regime,
    f"RSI {rsi_val:.1f}" if pd.notna(rsi_val) else None,
    delta_color=regime_color,
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🕯️ Price & AI Forecasts",
        "📉 Technical Indicators",
        "🏁 Model Benchmark (XGBoost vs. LSTM)",
        "🛡️ Infrastructure & AIOps Monitor",
    ]
)

# --------------------------------------------------------------------------- #
# Tab 1 - Price & AI Forecasts
# --------------------------------------------------------------------------- #
with tab1:
    fig = go.Figure()
    fig.add_trace(
        go.Candlestick(
            x=view["trade_date"], open=view["open"], high=view["high"],
            low=view["low"], close=view["close"], name=f"{ticker} OHLC",
            increasing_line_color=UP, decreasing_line_color=DOWN,
            increasing_fillcolor=UP, decreasing_fillcolor=DOWN,
        )
    )
    if show_bb:
        fig.add_trace(go.Scatter(x=view["trade_date"], y=view["bb_upper"], name="BB Upper",
                                 line=dict(color=COLOR_BB, width=1, dash="dot")))
        fig.add_trace(go.Scatter(x=view["trade_date"], y=view["bb_lower"], name="BB Lower",
                                 line=dict(color=COLOR_BB, width=1, dash="dot"),
                                 fill="tonexty", fillcolor="rgba(148,163,184,0.08)"))
    if show_sma:
        fig.add_trace(go.Scatter(x=view["trade_date"], y=view["sma_20"], name="SMA 20",
                                 line=dict(color=COLOR_SMA, width=1.6)))
    if show_ema:
        fig.add_trace(go.Scatter(x=view["trade_date"], y=view["ema_12"], name="EMA 12",
                                 line=dict(color=COLOR_EMA12, width=1.3)))
        fig.add_trace(go.Scatter(x=view["trade_date"], y=view["ema_26"], name="EMA 26",
                                 line=dict(color=COLOR_EMA26, width=1.3)))

    for model, color in (("xgboost", COLOR_XGB), ("lstm", COLOR_LSTM)):
        sub = preds_view[preds_view["model_name"] == model].sort_values("target_date")
        if sub.empty:
            continue
        fig.add_trace(go.Scatter(
            x=sub["target_date"], y=sub["predicted_close"],
            name=f"{MODEL_LABELS[model]} predicted close",
            mode="lines+markers", line=dict(color=color, width=1.8),
            marker=dict(size=4),
            hovertemplate="%{y:$,.2f}",
        ))
        pending = sub[sub["actual_close"].isna()]
        if not pending.empty:
            fig.add_trace(go.Scatter(
                x=pending["target_date"], y=pending["predicted_close"],
                name=f"{MODEL_LABELS[model]} next-day forecast", mode="markers",
                marker=dict(color=color, size=13, symbol="star",
                            line=dict(color="white", width=1)),
                hovertemplate="%{y:$,.2f}",
            ))

    x_dates = pd.concat([view["trade_date"], preds_view["target_date"]]).drop_duplicates()
    fig.update_xaxes(rangebreaks=trading_rangebreaks(view["trade_date"]),
                     rangeslider_visible=False)
    if not preds_view.empty:
        fig.update_xaxes(range=[x_dates.min() - timedelta(days=1),
                                x_dates.max() + timedelta(days=1)])
    fig.update_yaxes(title_text="Price (USD)", tickprefix="$")
    style_figure(fig, height=560)
    fig.update_layout(title=f"{ticker} · {timeframe} candlestick with AI forecast trajectories")
    st.plotly_chart(fig, width="stretch")

    st.markdown("#### 🧾 Recent Prediction Log")
    if preds.empty:
        st.info("No predictions stored yet. Run `python -m src.inference.predict "
                "--mode backfill --days 60` to populate `model_predictions`.")
    else:
        recon = preds.dropna(subset=["actual_close"])
        c1, c2, c3, c4 = st.columns(4)
        for col, model in ((c1, "xgboost"), (c2, "lstm")):
            m = recon[recon["model_name"] == model]
            col.metric(f"{MODEL_LABELS[model]} live MAPE",
                       f"{m['pct_error'].mean():.2f}%" if not m.empty else "—",
                       f"{len(m)} reconciled days", delta_color="off")
        for col, model in ((c3, "xgboost"), (c4, "lstm")):
            m = recon[recon["model_name"] == model]
            col.metric(f"{MODEL_LABELS[model]} live MAE",
                       fmt_money(m["abs_error"].mean()) if not m.empty else "—",
                       "out-of-sample", delta_color="off")

        log = preds.sort_values(["target_date", "model_name"], ascending=[False, True]).head(40)
        log = log.assign(
            trade_date=log["trade_date"].dt.date,
            target_date=log["target_date"].dt.date,
            model_name=log["model_name"].map(MODEL_LABELS).fillna(log["model_name"]),
        )[["trade_date", "target_date", "model_name", "predicted_close",
           "actual_close", "abs_error", "pct_error"]]
        st.dataframe(
            log,
            width="stretch",
            hide_index=True,
            column_config={
                "trade_date": st.column_config.DateColumn("trade_date"),
                "target_date": st.column_config.DateColumn("target_date"),
                "model_name": "model_name",
                "predicted_close": st.column_config.NumberColumn("predicted_close", format="$%.2f"),
                "actual_close": st.column_config.NumberColumn("actual_close", format="$%.2f"),
                "abs_error": st.column_config.NumberColumn("abs_error", format="$%.2f"),
                "pct_error": st.column_config.NumberColumn("pct_error", format="%.2f%%"),
            },
        )
        st.caption("Rows with an empty `actual_close` are pending next-trading-day forecasts; "
                   "they are reconciled automatically by the daily batch.")

# --------------------------------------------------------------------------- #
# Tab 2 - Technical Indicators
# --------------------------------------------------------------------------- #
with tab2:
    ind = make_subplots(
        rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.05,
        row_heights=[0.30, 0.33, 0.37],
        subplot_titles=("Trading Volume", "RSI-14", "MACD (12, 26, 9)"),
    )
    vol_colors = np.where(view["close"] >= view["open"], UP, DOWN)
    ind.add_trace(go.Bar(x=view["trade_date"], y=view["volume"], name="Volume",
                         marker_color=vol_colors, opacity=0.8), row=1, col=1)

    ind.add_trace(go.Scatter(x=view["trade_date"], y=view["rsi_14"], name="RSI-14",
                             line=dict(color=COLOR_SMA, width=1.6)), row=2, col=1)
    for level, color in ((70, DOWN), (30, UP)):
        ind.add_hline(y=level, line=dict(color=color, width=1, dash="dash"), row=2, col=1,
                      annotation_text=str(level), annotation_position="right",
                      annotation_font_color=color)

    hist = view["macd"] - view["macd_signal"]
    ind.add_trace(go.Bar(x=view["trade_date"], y=hist, name="Histogram",
                         marker_color=np.where(hist >= 0, UP, DOWN), opacity=0.6),
                  row=3, col=1)
    ind.add_trace(go.Scatter(x=view["trade_date"], y=view["macd"], name="MACD",
                             line=dict(color=COLOR_XGB, width=1.6)), row=3, col=1)
    ind.add_trace(go.Scatter(x=view["trade_date"], y=view["macd_signal"], name="Signal",
                             line=dict(color=COLOR_LSTM, width=1.4)), row=3, col=1)

    style_figure(ind, height=760)
    ind.update_xaxes(rangebreaks=trading_rangebreaks(view["trade_date"]))
    ind.update_yaxes(range=[0, 100], row=2, col=1)
    ind.update_layout(bargap=0.15, showlegend=True)
    st.plotly_chart(ind, width="stretch")

# --------------------------------------------------------------------------- #
# Tab 3 - Model Benchmark
# --------------------------------------------------------------------------- #
with tab3:
    try:
        metrics = load_model_metrics(version)
    except Exception as exc:  # noqa: BLE001
        metrics = pd.DataFrame()
        st.error(f"Could not load model_metrics ({type(exc).__name__}).")

    if metrics.empty:
        st.info(f"No offline evaluation metrics found for model version `{version}`. "
                "Run `python -m src.training.train` on the GPU workstation.")
    else:
        metrics["model_label"] = metrics["model_name"].map(MODEL_LABELS).fillna(
            metrics["model_name"])
        avg = metrics.groupby("model_name")[["rmse", "mae", "mape", "directional_accuracy"]].mean()
        pivot_mape = metrics.pivot(index="ticker", columns="model_name", values="mape")
        pivot_da = metrics.pivot(index="ticker", columns="model_name", values="directional_accuracy")
        wins_mape = (pivot_mape.idxmin(axis=1)).value_counts()
        wins_da = (pivot_da.idxmax(axis=1)).value_counts()

        st.markdown(f"#### Overall {metrics['ticker'].nunique()}-Ticker Summary "
                    f"(Test split · `{version}`)")
        s1, s2, s3, s4 = st.columns(4)
        for col, model in ((s1, "xgboost"), (s2, "lstm")):
            if model in avg.index:
                col.metric(f"{MODEL_LABELS[model]} · Avg MAPE",
                           f"{avg.loc[model, 'mape']:.3f}%",
                           f"RMSE ${avg.loc[model, 'rmse']:.2f} · MAE ${avg.loc[model, 'mae']:.2f}",
                           delta_color="off")
        for col, model in ((s3, "xgboost"), (s4, "lstm")):
            if model in avg.index:
                col.metric(f"{MODEL_LABELS[model]} · Avg Directional Acc.",
                           f"{avg.loc[model, 'directional_accuracy']:.2f}%",
                           f"Best MAPE on {int(wins_mape.get(model, 0))} · "
                           f"best DA on {int(wins_da.get(model, 0))} tickers",
                           delta_color="off")

        b1, b2 = st.columns(2)
        for col, metric, title, suffix in (
            (b1, "mape", "MAPE (%) — lower is better", "%"),
            (b2, "directional_accuracy", "Directional Accuracy (%) — higher is better", "%"),
        ):
            bar = go.Figure()
            for model, color in (("xgboost", COLOR_XGB), ("lstm", COLOR_LSTM)):
                sub = metrics[metrics["model_name"] == model].set_index("ticker").reindex(TICKERS)
                bar.add_trace(go.Bar(
                    x=sub.index, y=sub[metric], name=MODEL_LABELS[model], marker_color=color,
                    text=sub[metric].map(lambda v: f"{v:.2f}" if pd.notna(v) else ""),
                    textposition="outside",
                    hovertemplate="%{x}: %{y:.3f}" + suffix,
                ))
            if metric == "directional_accuracy":
                bar.add_hline(y=50, line=dict(color=MUTED, dash="dash", width=1),
                              annotation_text="coin-flip 50%", annotation_font_color=MUTED)
            style_figure(bar, height=420)
            bar.update_layout(barmode="group", title=title, hovermode="closest")
            bar.update_yaxes(ticksuffix=suffix)
            col.plotly_chart(bar, width="stretch")

        st.markdown("#### 📋 Full Benchmark Table")
        table = metrics[["ticker", "model_label", "model_version", "split_type", "rmse", "mae",
                         "mape", "directional_accuracy", "evaluated_at"]].rename(
            columns={"model_label": "model"})
        st.dataframe(
            table, width="stretch", hide_index=True,
            column_config={
                "rmse": st.column_config.NumberColumn("RMSE ($)", format="%.4f"),
                "mae": st.column_config.NumberColumn("MAE ($)", format="%.4f"),
                "mape": st.column_config.NumberColumn("MAPE (%)", format="%.4f"),
                "directional_accuracy": st.column_config.NumberColumn(
                    "Directional Acc. (%)", format="%.2f"),
                "evaluated_at": st.column_config.DatetimeColumn("evaluated_at",
                                                                format="YYYY-MM-DD HH:mm"),
            },
        )

        try:
            live = load_live_tracking(version)
        except Exception:  # noqa: BLE001
            live = pd.DataFrame()
        if not live.empty:
            st.markdown("#### 🔁 Live Out-of-Sample Tracking (`model_predictions`)")
            live_avg = live.groupby("model_name")[["live_mape", "live_mae", "live_rmse"]].mean()
            l1, l2 = st.columns(2)
            for col, model in ((l1, "xgboost"), (l2, "lstm")):
                if model in live_avg.index:
                    col.metric(f"{MODEL_LABELS[model]} · live avg MAPE",
                               f"{live_avg.loc[model, 'live_mape']:.3f}%",
                               f"MAE ${live_avg.loc[model, 'live_mae']:.2f} · "
                               f"{int(live[live['model_name'] == model]['reconciled'].sum())} "
                               "reconciled forecasts",
                               delta_color="off")

# --------------------------------------------------------------------------- #
# Tab 4 - Infrastructure & AIOps Monitor
# --------------------------------------------------------------------------- #
with tab4:
    try:
        telemetry = load_aiops_telemetry()
        telemetry_error = None
    except Exception as exc:  # noqa: BLE001
        telemetry = pd.DataFrame()
        telemetry_error = type(exc).__name__

    if telemetry_error:
        st.warning(f"AIOps telemetry is currently unavailable ({telemetry_error}).")
    elif telemetry.empty:
        st.info(
            "**🛰️ AIOps Monitor — awaiting telemetry stream**\n\n"
            "The `aiops_telemetry` table is ready but has no records yet. In **Stage 4**, the "
            "local **Isolation Forest** collector (scikit-learn) will sample host/container "
            "CPU, RAM and disk (`psutil`) plus PostgreSQL diagnostics (`pg_stat_activity`, "
            "`pg_stat_database`), write every scored record here, and raise Telegram alerts "
            "for anomalies. All telemetry stays inside the VPC."
        )
        p1, p2, p3 = st.columns(3)
        p1.metric("Telemetry records", "0", "Collector not yet deployed", delta_color="off")
        p2.metric("Detector", "Isolation Forest", "Unsupervised · local", delta_color="off")
        p3.metric("Alert channel", "Telegram", "Diagnosis & alerting only", delta_color="off")
    else:
        telemetry = telemetry.sort_values("recorded_at")
        last = telemetry.iloc[-1]
        n_anom = int(telemetry["is_anomaly"].sum())
        a1, a2, a3, a4, a5 = st.columns(5)
        a1.metric("CPU", f"{last['cpu_percent']:.1f}%")
        a2.metric("RAM", f"{last['ram_percent']:.1f}%")
        a3.metric("Disk", f"{last['disk_percent']:.1f}%")
        a4.metric("DB connections", int(last["db_active_connections"]),
                  f"{int(last['db_long_queries'])} long · {int(last['db_locks'])} locks",
                  delta_color="off")
        a5.metric("Anomalies", n_anom, f"of {len(telemetry)} samples",
                  delta_color="inverse" if n_anom else "off")

        b1, b2, b3 = st.columns(3)
        b1.metric("Latest status", "ANOMALY" if last["is_anomaly"] else "Healthy",
                  f"score {last['anomaly_score']:.3f} · "
                  f"{last['recorded_at']:%Y-%m-%d %H:%M:%S}", delta_color="off")
        b2.metric("DB cache hit",
                  "n/a" if pd.isna(last["db_cache_hit_ratio"])
                  else f"{last['db_cache_hit_ratio']:.2f}%",
                  "n/a" if pd.isna(last["db_size_mb"]) else f"DB size {last['db_size_mb']:.1f} MB",
                  delta_color="off")
        b3.metric("Telegram alerts sent", int(telemetry["alert_sent"].sum()),
                  f"{n_anom} anomalous record(s)", delta_color="off")

        tfig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08,
                             row_heights=[0.6, 0.4],
                             subplot_titles=("Host Utilization (%)", "Isolation Forest Score"))
        for col_name, label, color in (("cpu_percent", "CPU", COLOR_SMA),
                                       ("ram_percent", "RAM", COLOR_LSTM),
                                       ("disk_percent", "Disk", COLOR_XGB)):
            tfig.add_trace(go.Scatter(x=telemetry["recorded_at"], y=telemetry[col_name],
                                      name=label, line=dict(color=color, width=1.5)),
                           row=1, col=1)
        tfig.add_trace(go.Scatter(x=telemetry["recorded_at"], y=telemetry["anomaly_score"],
                                  name="Anomaly score", line=dict(color=MUTED, width=1.2)),
                       row=2, col=1)
        anomalies = telemetry[telemetry["is_anomaly"]]
        if not anomalies.empty:
            tfig.add_trace(go.Scatter(x=anomalies["recorded_at"], y=anomalies["cpu_percent"],
                                      name="Anomaly (CPU)", mode="markers",
                                      marker=dict(color=DOWN, size=9, symbol="x"),
                                      showlegend=False),
                           row=1, col=1)
            tfig.add_trace(go.Scatter(x=anomalies["recorded_at"], y=anomalies["anomaly_score"],
                                      name="Anomaly", mode="markers",
                                      marker=dict(color=DOWN, size=9, symbol="x")),
                           row=2, col=1)
        style_figure(tfig, height=560)
        st.plotly_chart(tfig, width="stretch")

        st.markdown("#### Recent Telemetry & Alert Log")
        log_df = telemetry.sort_values("recorded_at", ascending=False).head(200).rename(
            columns={"recorded_at": "Time", "cpu_percent": "CPU %", "ram_percent": "RAM %",
                     "disk_percent": "Disk %", "db_active_connections": "DB conns",
                     "db_long_queries": "Long queries", "db_locks": "Locks",
                     "db_cache_hit_ratio": "Cache hit %", "db_size_mb": "DB MB",
                     "anomaly_score": "Score", "is_anomaly": "Anomaly",
                     "alert_sent": "Alert sent", "diagnostic_summary": "Diagnosis"}
        )
        st.dataframe(log_df, width="stretch", hide_index=True)
