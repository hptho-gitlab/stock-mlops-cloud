import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ColorType,
  CrosshairMode,
  LineStyle,
  createChart,
  type IChartApi,
  type LineData,
  type Time,
} from 'lightweight-charts';
import { Layers } from 'lucide-react';
import type {
  BacktestOverlayPoint,
  FutureHorizonForecastItem,
  OhlcvIndicatorCandle,
  TimeframeCode,
} from '../../types/api';
import {
  formatCompactVolume,
  formatDateVi,
  formatPrice,
} from '../../lib/formatters';

interface PriceForecastChartProps {
  ticker: string;
  currency: string;
  timeframe: TimeframeCode;
  onChangeTimeframe: (tf: TimeframeCode) => void;
  candles: OhlcvIndicatorCandle[];
  backtestOverlay: BacktestOverlayPoint[];
  futureForecasts: FutureHorizonForecastItem[];
  loading?: boolean;
}

const TIMEFRAME_OPTIONS: Array<{ code: TimeframeCode; label: string }> = [
  { code: '60D', label: '60N' },
  { code: '6M', label: '6T' },
  { code: '1Y', label: '1N' },
  { code: 'ALL', label: 'Tất cả' },
];

interface HoverReadout {
  date: string;
  open: number;
  high: number;
  low: number;
  close: number;
  volume: number;
  xgbPred?: number | null;
  lstmPred?: number | null;
}

function dedupeSortLineData(points: Array<{ time: string; value: number }>): LineData<Time>[] {
  const map = new Map<string, number>();
  for (const pt of points) {
    if (pt.time && Number.isFinite(pt.value)) {
      map.set(pt.time, pt.value);
    }
  }
  return Array.from(map.entries())
    .sort((a, b) => a[0].localeCompare(b[0]))
    .map(([time, value]) => ({ time: time as Time, value }));
}

export function PriceForecastChart({
  ticker,
  currency,
  timeframe,
  onChangeTimeframe,
  candles,
  backtestOverlay,
  futureForecasts,
  loading = false,
}: PriceForecastChartProps) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const chartRef = useRef<IChartApi | null>(null);

  const [showSma20, setShowSma20] = useState(false);
  const [showEma, setShowEma] = useState(false);
  const [showBollinger, setShowBollinger] = useState(false);
  const [showBacktestOverlay, setShowBacktestOverlay] = useState(true);
  const [hoverInfo, setHoverInfo] = useState<HoverReadout | null>(null);

  const candleByDate = useMemo(() => {
    const map = new Map<string, OhlcvIndicatorCandle>();
    for (const c of candles) {
      map.set(c.trade_date, c);
    }
    return map;
  }, [candles]);

  const overlayByDate = useMemo(() => {
    const map = new Map<
      string,
      { xgb: number | null; lstm: number | null }
    >();
    for (const pt of backtestOverlay) {
      map.set(pt.target_date, {
        xgb: pt.xgboost_predicted_close,
        lstm: pt.lstm_predicted_close,
      });
    }
    for (const f of futureForecasts) {
      const existing = map.get(f.target_date) ?? { xgb: null, lstm: null };
      if (f.model_name === 'xgboost') {
        existing.xgb = f.predicted_close;
      } else if (f.model_name === 'lstm') {
        existing.lstm = f.predicted_close;
      }
      map.set(f.target_date, existing);
    }
    return map;
  }, [backtestOverlay, futureForecasts]);

  const latestCandle = candles.length > 0 ? candles[candles.length - 1] : null;

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;

    const chart = createChart(el, {
      width: el.clientWidth,
      height: 430,
      layout: {
        background: { type: ColorType.Solid, color: '#121720' },
        textColor: '#8b949e',
        fontFamily: 'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif',
        fontSize: 11,
      },
      grid: {
        vertLines: { color: '#18202c' },
        horzLines: { color: '#18202c' },
      },
      crosshair: {
        mode: CrosshairMode.Normal,
        vertLine: { color: '#334155', width: 1, style: LineStyle.Dashed },
        horzLine: { color: '#334155', width: 1, style: LineStyle.Dashed },
      },
      rightPriceScale: {
        borderColor: '#1c2431',
        scaleMargins: { top: 0.08, bottom: 0.22 },
      },
      timeScale: {
        borderColor: '#1c2431',
        timeVisible: false,
        rightOffset: 7,
        barSpacing: 8,
      },
    });
    chartRef.current = chart;

    // 1. Candlestick Series
    const candleSeries = chart.addCandlestickSeries({
      upColor: '#16a34a',
      downColor: '#dc2626',
      borderVisible: false,
      wickUpColor: '#22c55e',
      wickDownColor: '#ef4444',
    });

    const sortedCandles = [...candles].sort((a, b) =>
      a.trade_date.localeCompare(b.trade_date),
    );

    candleSeries.setData(
      sortedCandles.map((c) => ({
        time: c.trade_date as Time,
        open: c.open,
        high: c.high,
        low: c.low,
        close: c.close,
      })),
    );

    // 2. Volume Histogram Series
    const volumeSeries = chart.addHistogramSeries({
      priceFormat: { type: 'volume' },
      priceScaleId: 'volume_scale',
    });
    chart.priceScale('volume_scale').applyOptions({
      scaleMargins: { top: 0.82, bottom: 0 },
    });
    volumeSeries.setData(
      sortedCandles.map((c) => ({
        time: c.trade_date as Time,
        value: c.volume,
        color:
          c.close >= c.open
            ? 'rgba(22, 163, 74, 0.28)'
            : 'rgba(220, 38, 38, 0.28)',
      })),
    );

    // 3. Optional Technical Overlays
    if (showSma20) {
      const smaSeries = chart.addLineSeries({
        color: '#eab308',
        lineWidth: 1,
        priceLineVisible: false,
        lastValueVisible: false,
      });
      smaSeries.setData(
        dedupeSortLineData(
          sortedCandles
            .filter((c) => c.sma_20 !== null)
            .map((c) => ({ time: c.trade_date, value: c.sma_20 as number })),
        ),
      );
    }

    if (showEma) {
      const ema12Series = chart.addLineSeries({
        color: '#cbd5e1',
        lineWidth: 1,
        priceLineVisible: false,
        lastValueVisible: false,
      });
      ema12Series.setData(
        dedupeSortLineData(
          sortedCandles
            .filter((c) => c.ema_12 !== null)
            .map((c) => ({ time: c.trade_date, value: c.ema_12 as number })),
        ),
      );

      const ema26Series = chart.addLineSeries({
        color: '#2dd4bf',
        lineWidth: 1,
        priceLineVisible: false,
        lastValueVisible: false,
      });
      ema26Series.setData(
        dedupeSortLineData(
          sortedCandles
            .filter((c) => c.ema_26 !== null)
            .map((c) => ({ time: c.trade_date, value: c.ema_26 as number })),
        ),
      );
    }

    if (showBollinger) {
      const bbUpper = chart.addLineSeries({
        color: '#64748b',
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        priceLineVisible: false,
        lastValueVisible: false,
      });
      bbUpper.setData(
        dedupeSortLineData(
          sortedCandles
            .filter((c) => c.bb_upper !== null)
            .map((c) => ({ time: c.trade_date, value: c.bb_upper as number })),
        ),
      );

      const bbLower = chart.addLineSeries({
        color: '#64748b',
        lineWidth: 1,
        lineStyle: LineStyle.Dashed,
        priceLineVisible: false,
        lastValueVisible: false,
      });
      bbLower.setData(
        dedupeSortLineData(
          sortedCandles
            .filter((c) => c.bb_lower !== null)
            .map((c) => ({ time: c.trade_date, value: c.bb_lower as number })),
        ),
      );
    }

    // 4. Historical 60-Session Backtest Overlay (ON by default)
    if (showBacktestOverlay && backtestOverlay.length > 0) {
      const xgbBacktestSeries = chart.addLineSeries({
        color: '#d97706',
        lineWidth: 2,
        priceLineVisible: false,
        lastValueVisible: false,
      });
      xgbBacktestSeries.setData(
        dedupeSortLineData(
          backtestOverlay
            .filter((pt) => pt.xgboost_predicted_close !== null)
            .map((pt) => ({
              time: pt.target_date,
              value: pt.xgboost_predicted_close as number,
            })),
        ),
      );

      const lstmBacktestSeries = chart.addLineSeries({
        color: '#60a5fa',
        lineWidth: 2,
        priceLineVisible: false,
        lastValueVisible: false,
      });
      lstmBacktestSeries.setData(
        dedupeSortLineData(
          backtestOverlay
            .filter((pt) => pt.lstm_predicted_close !== null)
            .map((pt) => ({
              time: pt.target_date,
              value: pt.lstm_predicted_close as number,
            })),
        ),
      );
    }

    // 5. Forward T+1 .. T+5 Forecast Series on Right Edge (clearly dashed)
    if (futureForecasts.length > 0) {
      const anchorCandle =
        sortedCandles.length > 0 ? sortedCandles[sortedCandles.length - 1] : null;

      const xgbFuturePts: Array<{ time: string; value: number }> = [];
      const lstmFuturePts: Array<{ time: string; value: number }> = [];

      if (anchorCandle) {
        xgbFuturePts.push({ time: anchorCandle.trade_date, value: anchorCandle.close });
        lstmFuturePts.push({ time: anchorCandle.trade_date, value: anchorCandle.close });
      }

      for (const f of futureForecasts) {
        if (f.model_name === 'xgboost') {
          xgbFuturePts.push({ time: f.target_date, value: f.predicted_close });
        } else if (f.model_name === 'lstm') {
          lstmFuturePts.push({ time: f.target_date, value: f.predicted_close });
        }
      }

      if (xgbFuturePts.length > 1) {
        const xgbFutureSeries = chart.addLineSeries({
          color: '#f59e0b',
          lineWidth: 2,
          lineStyle: LineStyle.Dashed,
          priceLineVisible: false,
          lastValueVisible: true,
          title: 'XGB T+5',
        });
        xgbFutureSeries.setData(dedupeSortLineData(xgbFuturePts));
      }

      if (lstmFuturePts.length > 1) {
        const lstmFutureSeries = chart.addLineSeries({
          color: '#93c5fd',
          lineWidth: 2,
          lineStyle: LineStyle.Dashed,
          priceLineVisible: false,
          lastValueVisible: true,
          title: 'LSTM T+5',
        });
        lstmFutureSeries.setData(dedupeSortLineData(lstmFuturePts));
      }
    }

    chart.timeScale().fitContent();

    chart.subscribeCrosshairMove((param) => {
      if (!param.time || typeof param.time !== 'string') {
        setHoverInfo(null);
        return;
      }
      const dateStr = param.time;
      const c = candleByDate.get(dateStr);
      const ov = overlayByDate.get(dateStr);
      if (c) {
        setHoverInfo({
          date: dateStr,
          open: c.open,
          high: c.high,
          low: c.low,
          close: c.close,
          volume: c.volume,
          xgbPred: ov?.xgb ?? null,
          lstmPred: ov?.lstm ?? null,
        });
      } else if (ov) {
        const refVal = ov.xgb ?? ov.lstm ?? 0;
        setHoverInfo({
          date: dateStr,
          open: refVal,
          high: refVal,
          low: refVal,
          close: refVal,
          volume: 0,
          xgbPred: ov.xgb,
          lstmPred: ov.lstm,
        });
      } else {
        setHoverInfo(null);
      }
    });

    const resizeObserver = new ResizeObserver((entries) => {
      const entry = entries[0];
      if (entry && chartRef.current) {
        chartRef.current.applyOptions({
          width: Math.max(260, Math.floor(entry.contentRect.width)),
        });
      }
    });
    resizeObserver.observe(el);

    return () => {
      resizeObserver.disconnect();
      chart.remove();
      chartRef.current = null;
    };
  }, [
    candles,
    backtestOverlay,
    futureForecasts,
    showSma20,
    showEma,
    showBollinger,
    showBacktestOverlay,
    candleByDate,
    overlayByDate,
  ]);

  const activeReadout: HoverReadout | null =
    hoverInfo ??
    (latestCandle
      ? {
          date: latestCandle.trade_date,
          open: latestCandle.open,
          high: latestCandle.high,
          low: latestCandle.low,
          close: latestCandle.close,
          volume: latestCandle.volume,
          xgbPred: overlayByDate.get(latestCandle.trade_date)?.xgb ?? null,
          lstmPred: overlayByDate.get(latestCandle.trade_date)?.lstm ?? null,
        }
      : null);

  return (
    <section className="rounded-md border border-hairline bg-surface">
      {/* Toolbar */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline px-4 py-3">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-semibold text-ink">
            Biểu đồ nến &amp; Đối chiếu dự báo ({ticker})
          </span>
          <div className="flex items-center rounded border border-hairline bg-canvas p-0.5">
            {TIMEFRAME_OPTIONS.map((opt) => (
              <button
                key={opt.code}
                type="button"
                onClick={() => onChangeTimeframe(opt.code)}
                className={`rounded px-2.5 py-1 text-xs font-medium transition-colors ${
                  timeframe === opt.code
                    ? 'bg-elevated text-ink'
                    : 'text-muted hover:text-ink'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        {/* Overlay Toggle Buttons */}
        <div className="flex flex-wrap items-center gap-1.5">
          <span className="mr-1 inline-flex items-center gap-1 text-[11px] text-muted">
            <Layers className="h-3.5 w-3.5" />
            <span>Lớp phủ:</span>
          </span>

          <button
            type="button"
            onClick={() => setShowBacktestOverlay((v) => !v)}
            className={`rounded border px-2.5 py-1 text-[11px] font-medium transition-colors ${
              showBacktestOverlay
                ? 'border-amber-500/45 bg-amber-500/15 text-amber-200'
                : 'border-hairline bg-canvas text-muted hover:text-ink'
            }`}
          >
            Đường dự báo đối chiếu (60 phiên)
          </button>

          <button
            type="button"
            onClick={() => setShowSma20((v) => !v)}
            className={`rounded border px-2 py-1 text-[11px] font-medium transition-colors ${
              showSma20
                ? 'border-yellow-500/45 bg-yellow-500/15 text-yellow-200'
                : 'border-hairline bg-canvas text-muted hover:text-ink'
            }`}
          >
            SMA 20
          </button>

          <button
            type="button"
            onClick={() => setShowEma((v) => !v)}
            className={`rounded border px-2 py-1 text-[11px] font-medium transition-colors ${
              showEma
                ? 'border-teal-500/45 bg-teal-500/15 text-teal-200'
                : 'border-hairline bg-canvas text-muted hover:text-ink'
            }`}
          >
            EMA 12/26
          </button>

          <button
            type="button"
            onClick={() => setShowBollinger((v) => !v)}
            className={`rounded border px-2 py-1 text-[11px] font-medium transition-colors ${
              showBollinger
                ? 'border-slate-500/60 bg-slate-500/20 text-slate-200'
                : 'border-hairline bg-canvas text-muted hover:text-ink'
            }`}
          >
            Dải Bollinger
          </button>
        </div>
      </div>

      {/* Live Crosshair OHLCV + Model Legend Strip */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline bg-canvas/55 px-4 py-2 text-[11px] tabular-nums">
        {activeReadout ? (
          <div className="flex flex-wrap items-center gap-x-3.5 gap-y-1">
            <span className="text-muted">
              Phiên: <strong className="text-ink">{formatDateVi(activeReadout.date)}</strong>
            </span>
            {activeReadout.volume > 0 && (
              <>
                <span className="text-muted">
                  Mở: <strong className="text-ink">{formatPrice(activeReadout.open, currency)}</strong>
                </span>
                <span className="text-muted">
                  Cao: <strong className="text-ink">{formatPrice(activeReadout.high, currency)}</strong>
                </span>
                <span className="text-muted">
                  Thấp: <strong className="text-ink">{formatPrice(activeReadout.low, currency)}</strong>
                </span>
                <span className="text-muted">
                  Đóng: <strong className="text-ink">{formatPrice(activeReadout.close, currency)}</strong>
                </span>
                <span className="text-muted">
                  KL: <strong className="text-ink">{formatCompactVolume(activeReadout.volume)}</strong>
                </span>
              </>
            )}
            {activeReadout.xgbPred !== null && activeReadout.xgbPred !== undefined && (
              <span className="text-amber-300">
                XGBoost: <strong>{formatPrice(activeReadout.xgbPred, currency)}</strong>
              </span>
            )}
            {activeReadout.lstmPred !== null && activeReadout.lstmPred !== undefined && (
              <span className="text-sky-300">
                LSTM (ONNX): <strong>{formatPrice(activeReadout.lstmPred, currency)}</strong>
              </span>
            )}
          </div>
        ) : (
          <span className="text-muted">Di chuột trên biểu đồ để tra cứu chi tiết phiên giao dịch</span>
        )}

        <div className="flex flex-wrap items-center gap-3 text-[11px] text-muted">
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-3.5 bg-xgb" />
            <span>XGBoost (60 phiên)</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-3.5 bg-lstm" />
            <span>LSTM-ONNX (60 phiên)</span>
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="inline-block h-0.5 w-3.5 border-t-2 border-dashed border-amber-400" />
            <span>Dự báo T+1..T+5</span>
          </span>
        </div>
      </div>

      {/* Chart Canvas */}
      <div className="relative">
        {loading && (
          <div className="absolute inset-0 z-10 flex items-center justify-center bg-surface/75 text-xs text-muted">
            Đang tải chuỗi dữ liệu nến và đường dự báo...
          </div>
        )}
        <div ref={containerRef} className="h-[430px] w-full" />
      </div>
    </section>
  );
}
