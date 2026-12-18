import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  BarChart3,
  CheckCircle2,
  GitCompare,
  LineChart as LineChartIcon,
  Star,
} from 'lucide-react';
import { useNavigate, useSearchParams } from 'react-router-dom';
import { useAuth } from '../context/AuthContext';
import { api, extractApiError } from '../lib/apiClient';
import {
  describeRsiRegime,
  formatDateVi,
  formatMarketSectorCaption,
  formatNumber,
  formatPrice,
  formatSignedPct,
} from '../lib/formatters';
import type {
  MarketOhlcvResponse,
  MarketTickerItem,
  TickerForecastsResponse,
  TimeframeCode,
} from '../types/api';
import {
  SaveForecastModal,
  type ForecastSnapshotTarget,
} from '../components/SaveForecastModal';
import { TrendBadge } from '../components/TrendBadge';
import { ModelBenchmarksTab } from '../components/market/ModelBenchmarksTab';
import { MultiHorizonSection } from '../components/market/MultiHorizonSection';
import { PriceForecastChart } from '../components/market/PriceForecastChart';
import { ReconciledLogSection } from '../components/market/ReconciledLogSection';
import { TechnicalIndicatorsTab } from '../components/market/TechnicalIndicatorsTab';
import { TickerRail } from '../components/market/TickerRail';

type SubTabKey = 'forecast' | 'indicators' | 'benchmarks';

export function MarketDashboardPage() {
  const { user } = useAuth();
  const navigate = useNavigate();
  const [searchParams, setSearchParams] = useSearchParams();

  const initialTicker = (searchParams.get('ticker') ?? 'AAPL').toUpperCase();
  const [selectedTicker, setSelectedTicker] = useState<string>(initialTicker);
  const [timeframe, setTimeframe] = useState<TimeframeCode>('60D');
  const [activeTab, setActiveTab] = useState<SubTabKey>('forecast');

  const [tickers, setTickers] = useState<MarketTickerItem[]>([]);
  const [ohlcvData, setOhlcvData] = useState<MarketOhlcvResponse | null>(null);
  const [forecastData, setForecastData] = useState<TickerForecastsResponse | null>(null);
  const [pinnedSet, setPinnedSet] = useState<Set<string>>(new Set());

  const [loadingChart, setLoadingChart] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [busyWatchlistTicker, setBusyWatchlistTicker] = useState<string | null>(null);
  const [modalTarget, setModalTarget] = useState<ForecastSnapshotTarget | null>(null);
  const [toastMsg, setToastMsg] = useState<string | null>(null);

  // Sync URL `?ticker=` when changed externally
  useEffect(() => {
    const paramTicker = searchParams.get('ticker')?.toUpperCase();
    if (paramTicker && paramTicker !== selectedTicker) {
      setSelectedTicker(paramTicker);
    }
  }, [searchParams, selectedTicker]);

  const handleSelectTicker = (tk: string) => {
    setSelectedTicker(tk);
    setSearchParams({ ticker: tk }, { replace: true });
  };

  // Load market catalog
  useEffect(() => {
    let active = true;
    api
      .getMarketTickers()
      .then((res) => {
        if (!active) return;
        setTickers(res.tickers);
        if (
          res.tickers.length > 0 &&
          !res.tickers.some((t) => t.ticker === selectedTicker)
        ) {
          setSelectedTicker(res.tickers[0].ticker);
        }
      })
      .catch((err) => {
        if (active) setError(extractApiError(err, 'Không thể tải danh mục thị trường.'));
      });
    return () => {
      active = false;
    };
  }, [selectedTicker]);

  // Load user's watchlist stars when authenticated
  const loadWatchlist = useCallback(async () => {
    if (!user) {
      setPinnedSet(new Set());
      return;
    }
    try {
      const res = await api.getWatchlist();
      setPinnedSet(new Set(res.items.map((i) => i.ticker)));
    } catch {
      // Ignore quietly on public dashboard
    }
  }, [user]);

  useEffect(() => {
    void loadWatchlist();
  }, [loadWatchlist]);

  // Load OHLCV + Indicators + Forecasts for selected ticker
  useEffect(() => {
    if (!selectedTicker) return;
    let active = true;
    setLoadingChart(true);
    setError(null);

    Promise.all([
      api.getTickerOhlcv(selectedTicker, timeframe),
      api.getTickerForecasts(selectedTicker, {
        model_version: 'v1',
        overlay_days: 60,
        log_days: 30,
      }),
    ])
      .then(([ohlcvRes, fcRes]) => {
        if (!active) return;
        setOhlcvData(ohlcvRes);
        setForecastData(fcRes);
      })
      .catch((err) => {
        if (active) {
          setError(
            extractApiError(
              err,
              'Không thể tải dữ liệu biểu đồ và dự báo cho mã cổ phiếu đã chọn.',
            ),
          );
        }
      })
      .finally(() => {
        if (active) setLoadingChart(false);
      });

    return () => {
      active = false;
    };
  }, [selectedTicker, timeframe]);

  useEffect(() => {
    if (!toastMsg) return;
    const id = window.setTimeout(() => setToastMsg(null), 4500);
    return () => window.clearTimeout(id);
  }, [toastMsg]);

  const handleToggleWatchlist = async (tk: string) => {
    if (!user) {
      navigate('/login');
      return;
    }
    setBusyWatchlistTicker(tk);
    try {
      if (pinnedSet.has(tk)) {
        const res = await api.unpinTicker(tk);
        setPinnedSet((prev) => {
          const next = new Set(prev);
          next.delete(tk);
          return next;
        });
        setToastMsg(res.message);
      } else {
        const res = await api.pinTicker(tk);
        setPinnedSet((prev) => new Set(prev).add(tk));
        setToastMsg(res.message);
      }
    } catch (err) {
      setToastMsg(extractApiError(err, 'Không thể cập nhật danh mục theo dõi.'));
    } finally {
      setBusyWatchlistTicker(null);
    }
  };

  const handleBookmarkForecast = (target: ForecastSnapshotTarget) => {
    if (!user) {
      navigate('/login');
      return;
    }
    setModalTarget(target);
  };

  const activeMarketCard = useMemo(
    () => tickers.find((t) => t.ticker === selectedTicker) ?? null,
    [tickers, selectedTicker],
  );

  const currency =
    forecastData?.currency ??
    ohlcvData?.currency ??
    activeMarketCard?.currency ??
    'USD';

  const latestCandle =
    ohlcvData && ohlcvData.candles.length > 0
      ? ohlcvData.candles[ohlcvData.candles.length - 1]
      : null;

  const t1Xgb =
    forecastData?.future_forecasts.find(
      (f) => f.horizon_step === 1 && f.model_name === 'xgboost',
    ) ?? activeMarketCard?.t1_forecasts?.xgboost;

  const t1Lstm =
    forecastData?.future_forecasts.find(
      (f) => f.horizon_step === 1 && f.model_name === 'lstm',
    ) ?? activeMarketCard?.t1_forecasts?.lstm;

  const rsiRegime = describeRsiRegime(latestCandle?.rsi_14);

  return (
    <div className="mx-auto max-w-[1600px] px-4 py-5 sm:px-6">
      {toastMsg && (
        <div className="mb-4 flex items-center justify-between rounded border border-sky-500/40 bg-sky-500/10 px-4 py-2.5 text-xs text-sky-100">
          <div className="flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 text-sky-400" />
            <span>{toastMsg}</span>
          </div>
          <button
            type="button"
            onClick={() => setToastMsg(null)}
            className="text-muted hover:text-ink"
          >
            Đóng
          </button>
        </div>
      )}

      {error && (
        <div className="mb-4 rounded border border-bear/40 bg-bear/10 px-4 py-3 text-xs text-bearBright">
          {error}
        </div>
      )}

      <div className="flex flex-col gap-5 lg:flex-row">
        {/* Left Ticker Rail */}
        <TickerRail
          tickers={tickers}
          selectedTicker={selectedTicker}
          onSelectTicker={handleSelectTicker}
          pinnedSet={pinnedSet}
          isAuthenticated={Boolean(user)}
          onToggleWatchlist={handleToggleWatchlist}
          busyTicker={busyWatchlistTicker}
        />

        {/* Main Analytical Workspace */}
        <main className="min-w-0 flex-1 space-y-4">
          {/* Header Banner for Active Instrument */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-hairline bg-surface px-4 py-3">
            <div>
              <div className="flex items-center gap-2.5">
                <h1 className="text-lg font-bold tracking-tight text-ink">
                  {selectedTicker}
                </h1>
                <span className="text-sm font-medium text-muted">
                  {forecastData?.company_name ?? activeMarketCard?.company_name ?? ''}
                </span>
                <span className="rounded border border-hairline bg-canvas px-2 py-0.5 text-[11px] text-muted">
                  {formatMarketSectorCaption(
                    forecastData?.market ?? activeMarketCard?.market,
                    forecastData?.sector ?? activeMarketCard?.sector,
                  )}
                </span>
              </div>
              <p className="mt-0.5 text-xs text-muted">
                Phiên cập nhật gần nhất:{' '}
                <span className="text-ink tabular-nums">
                  {formatDateVi(
                    forecastData?.latest_trade_date ??
                      activeMarketCard?.latest_trade_date,
                  )}
                </span>
              </p>
            </div>

            <button
              type="button"
              onClick={() => handleToggleWatchlist(selectedTicker)}
              className={`inline-flex items-center gap-1.5 rounded border px-3 py-1.5 text-xs font-medium transition-colors ${
                pinnedSet.has(selectedTicker)
                  ? 'border-amber-500/40 bg-amber-500/10 text-amber-300'
                  : 'border-hairline bg-canvas text-muted hover:text-ink'
              }`}
            >
              <Star
                className="h-3.5 w-3.5"
                fill={pinnedSet.has(selectedTicker) ? 'currentColor' : 'none'}
              />
              <span>
                {pinnedSet.has(selectedTicker)
                  ? 'Đang theo dõi'
                  : 'Thêm vào theo dõi'}
              </span>
            </button>
          </div>

          {/* Top 4-Card KPI Strip */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
            {/* Card 1: Latest Close */}
            <div className="rounded-md border border-hairline bg-surface p-3.5">
              <div className="text-[11px] font-medium text-muted">
                Giá đóng cửa gần nhất
              </div>
              <div className="mt-1.5 flex items-baseline justify-between gap-2 tabular-nums">
                <span className="text-xl font-semibold text-ink">
                  {formatPrice(
                    activeMarketCard?.close ?? forecastData?.latest_close,
                    currency,
                  )}
                </span>
                <span
                  className={`text-xs font-medium ${
                    (activeMarketCard?.daily_change_pct ?? 0) >= 0
                      ? 'text-bullBright'
                      : 'text-bearBright'
                  }`}
                >
                  {formatSignedPct(activeMarketCard?.daily_change_pct, 2)}
                </span>
              </div>
              <div className="mt-1.5 text-[11px] text-muted tabular-nums">
                Phiên trước:{' '}
                {formatPrice(activeMarketCard?.prev_close, currency)}
              </div>
            </div>

            {/* Card 2: Primary T+1 XGBoost */}
            <div className="rounded-md border border-hairline bg-surface p-3.5">
              <div className="flex items-center justify-between text-[11px] font-medium">
                <span className="text-muted">Dự báo T+1 (XGBoost)</span>
                <span className="h-2 w-2 rounded-full bg-xgb" />
              </div>
              {t1Xgb ? (
                <>
                  <div className="mt-1.5 flex items-center justify-between gap-2 tabular-nums">
                    <span className="text-xl font-semibold text-ink">
                      {formatPrice(t1Xgb.predicted_close, currency)}
                    </span>
                    <TrendBadge
                      trend={t1Xgb.trend_label}
                      pctChange={t1Xgb.expected_pct_change}
                      compact
                    />
                  </div>
                  <div className="mt-1.5 text-[11px] text-muted tabular-nums">
                    Ngày mục tiêu: {formatDateVi(t1Xgb.target_date)}
                  </div>
                </>
              ) : (
                <div className="mt-2 text-xs text-muted">Đang đồng bộ dự báo...</div>
              )}
            </div>

            {/* Card 3: Primary T+1 LSTM-ONNX */}
            <div className="rounded-md border border-hairline bg-surface p-3.5">
              <div className="flex items-center justify-between text-[11px] font-medium">
                <span className="text-muted">Dự báo T+1 (LSTM-ONNX)</span>
                <span className="h-2 w-2 rounded-full bg-lstm" />
              </div>
              {t1Lstm ? (
                <>
                  <div className="mt-1.5 flex items-center justify-between gap-2 tabular-nums">
                    <span className="text-xl font-semibold text-ink">
                      {formatPrice(t1Lstm.predicted_close, currency)}
                    </span>
                    <TrendBadge
                      trend={t1Lstm.trend_label}
                      pctChange={t1Lstm.expected_pct_change}
                      compact
                    />
                  </div>
                  <div className="mt-1.5 text-[11px] text-muted tabular-nums">
                    Ngày mục tiêu: {formatDateVi(t1Lstm.target_date)}
                  </div>
                </>
              ) : (
                <div className="mt-2 text-xs text-muted">Đang đồng bộ dự báo...</div>
              )}
            </div>

            {/* Card 4: RSI (14) Regime */}
            <div className="rounded-md border border-hairline bg-surface p-3.5">
              <div className="text-[11px] font-medium text-muted">
                Chỉ số RSI (14)
              </div>
              <div className="mt-1.5 flex items-center justify-between gap-2 tabular-nums">
                <span className="text-xl font-semibold text-ink">
                  {latestCandle?.rsi_14 !== null && latestCandle?.rsi_14 !== undefined
                    ? formatNumber(latestCandle.rsi_14, 2)
                    : '0,00'}
                </span>
                <span
                  className={`rounded border px-2 py-0.5 text-[11px] font-medium ${
                    rsiRegime.tone === 'bull'
                      ? 'border-bull/35 bg-bull/10 text-bullBright'
                      : rsiRegime.tone === 'bear'
                        ? 'border-bear/35 bg-bear/10 text-bearBright'
                        : 'border-hairline bg-canvas text-muted'
                  }`}
                >
                  {rsiRegime.label}
                </span>
              </div>
              <div className="mt-1.5 text-[11px] text-muted">
                {rsiRegime.detail}
              </div>
            </div>
          </div>

          {/* 3 Clean Sub-Tabs Bar */}
          <div className="flex flex-wrap items-center gap-1 border-b border-hairline pb-2">
            <button
              type="button"
              onClick={() => setActiveTab('forecast')}
              className={`inline-flex items-center gap-1.5 rounded px-3.5 py-2 text-xs font-medium transition-colors ${
                activeTab === 'forecast'
                  ? 'border border-hairline bg-elevated text-ink'
                  : 'text-muted hover:bg-surface hover:text-ink'
              }`}
            >
              <LineChartIcon className="h-3.5 w-3.5 text-sky-400" />
              <span>Giá &amp; Dự báo AI</span>
            </button>

            <button
              type="button"
              onClick={() => setActiveTab('indicators')}
              className={`inline-flex items-center gap-1.5 rounded px-3.5 py-2 text-xs font-medium transition-colors ${
                activeTab === 'indicators'
                  ? 'border border-hairline bg-elevated text-ink'
                  : 'text-muted hover:bg-surface hover:text-ink'
              }`}
            >
              <Activity className="h-3.5 w-3.5 text-bullBright" />
              <span>Chỉ báo kỹ thuật</span>
            </button>

            <button
              type="button"
              onClick={() => setActiveTab('benchmarks')}
              className={`inline-flex items-center gap-1.5 rounded px-3.5 py-2 text-xs font-medium transition-colors ${
                activeTab === 'benchmarks'
                  ? 'border border-hairline bg-elevated text-ink'
                  : 'text-muted hover:bg-surface hover:text-ink'
              }`}
            >
              <GitCompare className="h-3.5 w-3.5 text-amber-400" />
              <span>So sánh mô hình (XGBoost vs. LSTM)</span>
            </button>

            <div className="ml-auto hidden items-center gap-1.5 text-[11px] text-muted md:flex">
              <BarChart3 className="h-3.5 w-3.5" />
              <span>Dữ liệu định lượng chuẩn hóa · Không sử dụng API ngôn ngữ bên ngoài</span>
            </div>
          </div>

          {/* Sub-Tab Views */}
          {activeTab === 'forecast' && (
            <div className="space-y-4">
              <PriceForecastChart
                ticker={selectedTicker}
                currency={currency}
                timeframe={timeframe}
                onChangeTimeframe={setTimeframe}
                candles={ohlcvData?.candles ?? []}
                backtestOverlay={forecastData?.backtest_overlay ?? []}
                futureForecasts={forecastData?.future_forecasts ?? []}
                loading={loadingChart}
              />

              <MultiHorizonSection
                ticker={selectedTicker}
                currency={currency}
                latestTradeDate={forecastData?.latest_trade_date ?? null}
                latestClose={forecastData?.latest_close ?? null}
                futureForecasts={forecastData?.future_forecasts ?? []}
                onBookmarkForecast={handleBookmarkForecast}
              />

              {forecastData && (
                <ReconciledLogSection
                  ticker={selectedTicker}
                  currency={currency}
                  liveMetrics={forecastData.live_metrics}
                  recentLog={forecastData.recent_log}
                  onBookmarkForecast={handleBookmarkForecast}
                />
              )}
            </div>
          )}

          {activeTab === 'indicators' && (
            <TechnicalIndicatorsTab
              ticker={selectedTicker}
              currency={currency}
              candles={ohlcvData?.candles ?? []}
            />
          )}

          {activeTab === 'benchmarks' && (
            <ModelBenchmarksTab ticker={selectedTicker} />
          )}
        </main>
      </div>

      <SaveForecastModal
        target={modalTarget}
        onClose={() => setModalTarget(null)}
        onSaved={(msg) => setToastMsg(msg)}
      />
    </div>
  );
}
