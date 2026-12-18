import { useMemo } from 'react';
import {
  Bar,
  CartesianGrid,
  ComposedChart,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import type { OhlcvIndicatorCandle } from '../../types/api';
import {
  describeRsiRegime,
  formatDateVi,
  formatNumber,
  formatPrice,
  formatShortDateVi,
  formatSignedPct,
} from '../../lib/formatters';

interface TechnicalIndicatorsTabProps {
  ticker: string;
  currency: string;
  candles: OhlcvIndicatorCandle[];
}

export function TechnicalIndicatorsTab({
  ticker,
  currency,
  candles,
}: TechnicalIndicatorsTabProps) {
  const chartRows = useMemo(() => {
    const recent = candles.slice(-90);
    return recent.map((c) => {
      const macdVal = c.macd ?? 0;
      const sigVal = c.macd_signal ?? 0;
      return {
        date: c.trade_date,
        shortDate: formatShortDateVi(c.trade_date),
        rsi: c.rsi_14 !== null ? Number(c.rsi_14.toFixed(2)) : null,
        macd: c.macd !== null ? Number(c.macd.toFixed(4)) : null,
        signal: c.macd_signal !== null ? Number(c.macd_signal.toFixed(4)) : null,
        histogram:
          c.macd !== null && c.macd_signal !== null
            ? Number((macdVal - sigVal).toFixed(4))
            : null,
      };
    });
  }, [candles]);

  const latest = candles.length > 0 ? candles[candles.length - 1] : null;
  const recentTableRows = useMemo(
    () => [...candles].slice(-12).reverse(),
    [candles],
  );
  const rsiRegime = describeRsiRegime(latest?.rsi_14);

  return (
    <div className="space-y-4">
      {/* Compact Latest Quantitative Summary Table / Cards */}
      {latest && (
        <section className="rounded-md border border-hairline bg-surface">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-4 py-3">
            <div>
              <h3 className="text-sm font-semibold text-ink">
                Tổng hợp chỉ báo kỹ thuật phiên gần nhất ({ticker})
              </h3>
              <p className="mt-0.5 text-xs text-muted">
                Cập nhật theo cửa sổ trượt chống rò rỉ dữ liệu · Phiên {formatDateVi(latest.trade_date)}
              </p>
            </div>
            <span
              className={`rounded border px-2.5 py-0.5 text-xs font-medium ${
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

          <div className="grid grid-cols-2 gap-px bg-hairline sm:grid-cols-3 xl:grid-cols-6">
            <div className="bg-surface p-3.5 tabular-nums">
              <div className="text-[11px] text-muted">Lợi suất 1 phiên</div>
              <div
                className={`mt-1 text-sm font-semibold ${
                  (latest.return_1d ?? 0) >= 0 ? 'text-bullBright' : 'text-bearBright'
                }`}
              >
                {formatSignedPct((latest.return_1d ?? 0) * 100, 2)}
              </div>
            </div>

            <div className="bg-surface p-3.5 tabular-nums">
              <div className="text-[11px] text-muted">Lợi suất 5 phiên</div>
              <div
                className={`mt-1 text-sm font-semibold ${
                  (latest.return_5d ?? 0) >= 0 ? 'text-bullBright' : 'text-bearBright'
                }`}
              >
                {formatSignedPct((latest.return_5d ?? 0) * 100, 2)}
              </div>
            </div>

            <div className="bg-surface p-3.5 tabular-nums">
              <div className="text-[11px] text-muted">Biến động khối lượng</div>
              <div
                className={`mt-1 text-sm font-semibold ${
                  (latest.volume_change ?? 0) >= 0 ? 'text-ink' : 'text-muted'
                }`}
              >
                {formatSignedPct((latest.volume_change ?? 0) * 100, 2)}
              </div>
            </div>

            <div className="bg-surface p-3.5 tabular-nums">
              <div className="text-[11px] text-muted">Dải Bollinger trên</div>
              <div className="mt-1 text-sm font-semibold text-ink">
                {formatPrice(latest.bb_upper, currency)}
              </div>
            </div>

            <div className="bg-surface p-3.5 tabular-nums">
              <div className="text-[11px] text-muted">Dải Bollinger dưới</div>
              <div className="mt-1 text-sm font-semibold text-ink">
                {formatPrice(latest.bb_lower, currency)}
              </div>
            </div>

            <div className="bg-surface p-3.5 tabular-nums">
              <div className="text-[11px] text-muted">Trung bình động SMA (20)</div>
              <div className="mt-1 text-sm font-semibold text-ink">
                {formatPrice(latest.sma_20, currency)}
              </div>
            </div>
          </div>
        </section>
      )}

      {/* Charts Grid: RSI (14) and MACD & Signal */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
        {/* RSI (14) */}
        <section className="rounded-md border border-hairline bg-surface p-4">
          <div className="mb-3 flex items-center justify-between">
            <div>
              <h4 className="text-xs font-semibold text-ink">
                Chỉ số sức mạnh tương đối RSI (14)
              </h4>
              <p className="text-[11px] text-muted">
                Ngưỡng tham chiếu quá mua (70) và quá bán (30)
              </p>
            </div>
            {latest?.rsi_14 !== null && latest?.rsi_14 !== undefined && (
              <span className="rounded border border-hairline bg-canvas px-2 py-0.5 text-xs font-semibold text-ink tabular-nums">
                RSI: {formatNumber(latest.rsi_14, 2)}
              </span>
            )}
          </div>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={chartRows} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid stroke="#1c2431" strokeDasharray="3 3" />
                <XAxis
                  dataKey="shortDate"
                  stroke="#8b949e"
                  tick={{ fontSize: 11 }}
                  minTickGap={24}
                />
                <YAxis
                  domain={[0, 100]}
                  ticks={[0, 30, 50, 70, 100]}
                  stroke="#8b949e"
                  tick={{ fontSize: 11 }}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#121720',
                    borderColor: '#1c2431',
                    fontSize: '12px',
                    color: '#e6edf3',
                  }}
                  labelFormatter={(_, payload) =>
                    payload?.[0]?.payload?.date
                      ? `Ngày giao dịch: ${formatDateVi(payload[0].payload.date)}`
                      : ''
                  }
                  formatter={(val: number) => [formatNumber(val, 2), 'Chỉ số RSI (14)']}
                />
                <ReferenceLine y={70} stroke="#dc2626" strokeDasharray="4 4" />
                <ReferenceLine y={30} stroke="#16a34a" strokeDasharray="4 4" />
                <Line
                  type="monotone"
                  dataKey="rsi"
                  stroke="#60a5fa"
                  strokeWidth={1.8}
                  dot={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </section>

        {/* MACD & Signal Line */}
        <section className="rounded-md border border-hairline bg-surface p-4">
          <div className="mb-3 flex items-center justify-between">
            <div>
              <h4 className="text-xs font-semibold text-ink">
                Động lượng MACD &amp; Đường tín hiệu
              </h4>
              <p className="text-[11px] text-muted">
                Hội tụ / Phân kỳ trung bình động EMA (12, 26, 9)
              </p>
            </div>
            <div className="flex items-center gap-3 text-[11px] text-muted">
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-sky-400" />
                MACD
              </span>
              <span className="inline-flex items-center gap-1">
                <span className="h-2 w-2 rounded-full bg-amber-400" />
                Đường tín hiệu
              </span>
            </div>
          </div>

          <div className="h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <ComposedChart data={chartRows} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid stroke="#1c2431" strokeDasharray="3 3" />
                <XAxis
                  dataKey="shortDate"
                  stroke="#8b949e"
                  tick={{ fontSize: 11 }}
                  minTickGap={24}
                />
                <YAxis stroke="#8b949e" tick={{ fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#121720',
                    borderColor: '#1c2431',
                    fontSize: '12px',
                    color: '#e6edf3',
                  }}
                  labelFormatter={(_, payload) =>
                    payload?.[0]?.payload?.date
                      ? `Ngày giao dịch: ${formatDateVi(payload[0].payload.date)}`
                      : ''
                  }
                  formatter={(val: number, name: string) => {
                    const labels: Record<string, string> = {
                      macd: 'Đường MACD',
                      signal: 'Đường tín hiệu',
                      histogram: 'Biểu đồ tần suất (Chênh lệch)',
                    };
                    return [formatNumber(val, 3), labels[name] ?? name];
                  }}
                />
                <ReferenceLine y={0} stroke="#334155" />
                <Bar dataKey="histogram" fill="#334155" isAnimationActive={false} />
                <Line
                  type="monotone"
                  dataKey="macd"
                  stroke="#60a5fa"
                  strokeWidth={1.8}
                  dot={false}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="signal"
                  stroke="#d97706"
                  strokeWidth={1.6}
                  dot={false}
                  isAnimationActive={false}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </section>
      </div>

      {/* Trailing Sessions Quantitative Table */}
      <section className="rounded-md border border-hairline bg-surface">
        <div className="border-b border-hairline px-4 py-3">
          <h4 className="text-xs font-semibold text-ink">
            Bảng chi tiết chỉ báo kỹ thuật các phiên gần đây
          </h4>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[780px] border-collapse text-left text-xs">
            <thead className="border-b border-hairline bg-elevated text-[11px] font-medium text-muted">
              <tr>
                <th className="px-3.5 py-2">Ngày giao dịch</th>
                <th className="px-3.5 py-2 text-right">Giá đóng cửa</th>
                <th className="px-3.5 py-2 text-right">SMA (20)</th>
                <th className="px-3.5 py-2 text-right">EMA (12 / 26)</th>
                <th className="px-3.5 py-2 text-right">RSI (14)</th>
                <th className="px-3.5 py-2 text-right">Dải Bollinger (Dưới – Trên)</th>
                <th className="px-3.5 py-2 text-right">Lợi suất 1 phiên</th>
                <th className="px-3.5 py-2 text-right">Lợi suất 5 phiên</th>
                <th className="px-3.5 py-2 text-right">Biến động KL</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline tabular-nums">
              {recentTableRows.map((row) => (
                <tr key={row.trade_date} className="hover:bg-canvas/45">
                  <td className="px-3.5 py-2 font-medium text-ink">
                    {formatDateVi(row.trade_date)}
                  </td>
                  <td className="px-3.5 py-2 text-right font-semibold text-ink">
                    {formatPrice(row.close, currency)}
                  </td>
                  <td className="px-3.5 py-2 text-right text-muted">
                    {formatPrice(row.sma_20, currency)}
                  </td>
                  <td className="px-3.5 py-2 text-right text-muted">
                    {formatNumber(row.ema_12, 2)} / {formatNumber(row.ema_26, 2)}
                  </td>
                  <td className="px-3.5 py-2 text-right text-ink">
                    {formatNumber(row.rsi_14, 2)}
                  </td>
                  <td className="px-3.5 py-2 text-right text-muted">
                    {formatPrice(row.bb_lower, currency)} – {formatPrice(row.bb_upper, currency)}
                  </td>
                  <td
                    className={`px-3.5 py-2 text-right font-medium ${
                      (row.return_1d ?? 0) >= 0 ? 'text-bullBright' : 'text-bearBright'
                    }`}
                  >
                    {formatSignedPct((row.return_1d ?? 0) * 100, 2)}
                  </td>
                  <td
                    className={`px-3.5 py-2 text-right font-medium ${
                      (row.return_5d ?? 0) >= 0 ? 'text-bullBright' : 'text-bearBright'
                    }`}
                  >
                    {formatSignedPct((row.return_5d ?? 0) * 100, 2)}
                  </td>
                  <td className="px-3.5 py-2 text-right text-muted">
                    {formatSignedPct((row.volume_change ?? 0) * 100, 2)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
