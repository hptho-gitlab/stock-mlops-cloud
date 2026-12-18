import { useEffect, useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Cpu } from 'lucide-react';
import { api, extractApiError } from '../../lib/apiClient';
import type { BenchmarksResponse } from '../../types/api';
import { formatNumber, formatPct } from '../../lib/formatters';

interface ModelBenchmarksTabProps {
  ticker: string;
}

type BenchmarkMetricKey = 'mape' | 'rmse' | 'mae' | 'directional_accuracy';

export function ModelBenchmarksTab({ ticker }: ModelBenchmarksTabProps) {
  const [data, setData] = useState<BenchmarksResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [chartMetric, setChartMetric] = useState<BenchmarkMetricKey>('mape');

  useEffect(() => {
    let active = true;
    setLoading(true);
    setError(null);
    api
      .getBenchmarks(ticker, 'v1')
      .then((res) => {
        if (active) setData(res);
      })
      .catch((err) => {
        if (active) setError(extractApiError(err, 'Không thể tải dữ liệu kiểm định mô hình.'));
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [ticker]);

  const groupedTickers = useMemo(() => {
    if (!data) return [];
    const map = new Map<
      string,
      {
        ticker: string;
        companyName: string;
        xgb?: (typeof data.all_tickers_metrics)[number];
        lstm?: (typeof data.all_tickers_metrics)[number];
      }
    >();

    for (const row of data.all_tickers_metrics) {
      const slot = map.get(row.ticker) ?? {
        ticker: row.ticker,
        companyName: row.company_name,
      };
      if (row.model_name === 'xgboost') slot.xgb = row;
      if (row.model_name === 'lstm') slot.lstm = row;
      map.set(row.ticker, slot);
    }
    return Array.from(map.values());
  }, [data]);

  const barData = useMemo(() => {
    return groupedTickers.map((g) => ({
      ticker: g.ticker,
      XGBoost: g.xgb ? Number(g.xgb[chartMetric].toFixed(3)) : 0,
      'LSTM (ONNX)': g.lstm ? Number(g.lstm[chartMetric].toFixed(3)) : 0,
    }));
  }, [groupedTickers, chartMetric]);

  if (loading) {
    return (
      <div className="rounded-md border border-hairline bg-surface p-8 text-center text-xs text-muted">
        Đang tải bảng đối sánh mô hình trên tập kiểm thử...
      </div>
    );
  }

  if (error || !data) {
    return (
      <div className="rounded-md border border-bear/40 bg-bear/10 p-4 text-xs text-bearBright">
        {error ?? 'Không có dữ liệu đối sánh mô hình.'}
      </div>
    );
  }

  const selectedXgb = data.selected_ticker_metrics.find((m) => m.model_name === 'xgboost');
  const selectedLstm = data.selected_ticker_metrics.find((m) => m.model_name === 'lstm');

  return (
    <div className="space-y-4">
      {/* Selected Ticker Test-Split Comparison */}
      <section className="rounded-md border border-hairline bg-surface">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-4 py-3">
          <div>
            <h3 className="text-sm font-semibold text-ink">
              Kết quả kiểm định tập kiểm thử theo thứ tự thời gian — {data.ticker} ({data.company_name})
            </h3>
            <p className="mt-0.5 text-xs text-muted">
              Đánh giá độc lập trên cùng tập dữ liệu kiểm thử ngoài mẫu (không xáo trộn thời gian, bộ chuẩn hóa khớp riêng trên tập huấn luyện)
            </p>
          </div>
          <span className="rounded border border-hairline bg-canvas px-2.5 py-1 text-[11px] font-medium text-muted">
            Phiên bản mô hình: {data.model_version.toUpperCase()}
          </span>
        </div>

        <div className="grid grid-cols-1 gap-4 p-4 md:grid-cols-2">
          {[selectedXgb, selectedLstm].filter(Boolean).map((m) => {
            const row = m!;
            const isXgb = row.model_name === 'xgboost';
            return (
              <div
                key={row.model_name}
                className="rounded border border-hairline bg-canvas p-4"
              >
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2">
                    <span
                      className={`h-2.5 w-2.5 rounded-full ${
                        isXgb ? 'bg-xgb' : 'bg-lstm'
                      }`}
                    />
                    <span className="text-sm font-semibold text-ink">
                      {row.display_name}
                    </span>
                  </div>
                  <span className="text-[11px] text-muted">
                    {isXgb ? 'Mô hình cây quyết định tăng cường' : 'Mạng nơ-ron chuỗi 30 phiên giao dịch'}
                  </span>
                </div>

                <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-4 tabular-nums">
                  <div>
                    <div className="text-[11px] text-muted">RMSE</div>
                    <div className="mt-0.5 text-sm font-semibold text-ink">
                      ${formatNumber(row.rmse, 2)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-muted">MAE</div>
                    <div className="mt-0.5 text-sm font-semibold text-ink">
                      ${formatNumber(row.mae, 2)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-muted">MAPE</div>
                    <div className="mt-0.5 text-sm font-semibold text-ink">
                      {formatPct(row.mape, 2)}
                    </div>
                  </div>
                  <div>
                    <div className="text-[11px] text-muted">Tỷ lệ đúng xu hướng</div>
                    <div className="mt-0.5 text-sm font-semibold text-ink">
                      {formatPct(row.directional_accuracy, 2)}
                    </div>
                  </div>
                </div>
              </div>
            );
          })}
        </div>
      </section>

      {/* Grouped Bar Chart across all 7 stocks */}
      <section className="rounded-md border border-hairline bg-surface p-4">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h4 className="text-xs font-semibold text-ink">
              Biểu đồ đối sánh hiệu năng trên toàn bộ 7 mã cổ phiếu
            </h4>
            <p className="text-[11px] text-muted">
              So sánh trực tiếp XGBoost và LSTM (ONNX) theo từng thước đo định lượng
            </p>
          </div>

          <div className="flex items-center rounded border border-hairline bg-canvas p-0.5 text-xs">
            {(
              [
                { key: 'mape', label: 'Sai số MAPE (%)' },
                { key: 'rmse', label: 'RMSE ($)' },
                { key: 'mae', label: 'MAE ($)' },
                { key: 'directional_accuracy', label: 'Đúng xu hướng (%)' },
              ] as const
            ).map((opt) => (
              <button
                key={opt.key}
                type="button"
                onClick={() => setChartMetric(opt.key)}
                className={`rounded px-2.5 py-1 font-medium transition-colors ${
                  chartMetric === opt.key
                    ? 'bg-elevated text-ink'
                    : 'text-muted hover:text-ink'
                }`}
              >
                {opt.label}
              </button>
            ))}
          </div>
        </div>

        <div className="h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={barData} margin={{ top: 10, right: 16, left: -8, bottom: 0 }}>
              <CartesianGrid stroke="#1c2431" strokeDasharray="3 3" />
              <XAxis dataKey="ticker" stroke="#8b949e" tick={{ fontSize: 11 }} />
              <YAxis stroke="#8b949e" tick={{ fontSize: 11 }} />
              <Tooltip
                contentStyle={{
                  backgroundColor: '#121720',
                  borderColor: '#1c2431',
                  fontSize: '12px',
                  color: '#e6edf3',
                }}
              />
              <Legend wrapperStyle={{ fontSize: '12px' }} />
              <Bar dataKey="XGBoost" fill="#d97706" radius={[2, 2, 0, 0]} isAnimationActive={false} />
              <Bar dataKey="LSTM (ONNX)" fill="#60a5fa" radius={[2, 2, 0, 0]} isAnimationActive={false} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      {/* Cross-Ticker 7-Stock Summary Table */}
      <section className="rounded-md border border-hairline bg-surface">
        <div className="border-b border-hairline px-4 py-3">
          <h4 className="text-xs font-semibold text-ink">
            Bảng tổng hợp kiểm định toàn danh mục (7 cổ phiếu công nghệ Mỹ)
          </h4>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full min-w-[820px] border-collapse text-left text-xs">
            <thead className="border-b border-hairline bg-elevated text-[11px] font-medium text-muted">
              <tr>
                <th className="px-3.5 py-2.5">Mã CK</th>
                <th className="px-3.5 py-2.5">Doanh nghiệp</th>
                <th className="px-3.5 py-2.5 text-right">RMSE (XGBoost / LSTM)</th>
                <th className="px-3.5 py-2.5 text-right">MAE (XGBoost / LSTM)</th>
                <th className="px-3.5 py-2.5 text-right">MAPE (XGBoost / LSTM)</th>
                <th className="px-3.5 py-2.5 text-right">Đúng xu hướng (XGBoost / LSTM)</th>
                <th className="px-3.5 py-2.5">Mô hình sai số thấp hơn</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline tabular-nums">
              {groupedTickers.map((g) => {
                const xgbBetter =
                  g.xgb && g.lstm ? g.xgb.rmse <= g.lstm.rmse : true;
                return (
                  <tr
                    key={g.ticker}
                    className={
                      g.ticker === ticker ? 'bg-elevated/65' : 'hover:bg-canvas/45'
                    }
                  >
                    <td className="px-3.5 py-2.5 font-semibold text-ink">
                      {g.ticker}
                    </td>
                    <td className="px-3.5 py-2.5 text-muted">{g.companyName}</td>
                    <td className="px-3.5 py-2.5 text-right text-ink">
                      ${formatNumber(g.xgb?.rmse, 2)} / ${formatNumber(g.lstm?.rmse, 2)}
                    </td>
                    <td className="px-3.5 py-2.5 text-right text-ink">
                      ${formatNumber(g.xgb?.mae, 2)} / ${formatNumber(g.lstm?.mae, 2)}
                    </td>
                    <td className="px-3.5 py-2.5 text-right text-ink">
                      {formatPct(g.xgb?.mape, 2)} / {formatPct(g.lstm?.mape, 2)}
                    </td>
                    <td className="px-3.5 py-2.5 text-right text-ink">
                      {formatPct(g.xgb?.directional_accuracy, 1)} /{' '}
                      {formatPct(g.lstm?.directional_accuracy, 1)}
                    </td>
                    <td className="px-3.5 py-2.5">
                      <span
                        className={`rounded border px-2 py-0.5 text-[11px] font-medium ${
                          xgbBetter
                            ? 'border-amber-500/35 bg-amber-500/10 text-amber-300'
                            : 'border-sky-500/35 bg-sky-500/10 text-sky-300'
                        }`}
                      >
                        {xgbBetter ? 'XGBoost' : 'LSTM (ONNX)'}
                      </span>
                    </td>
                  </tr>
                );
              })}

              {/* Cross-ticker average footer */}
              {data.cross_ticker_summary.map((avg) => (
                <tr
                  key={avg.model_name}
                  className="bg-canvas/70 font-medium text-ink"
                >
                  <td className="px-3.5 py-2.5" colSpan={2}>
                    Trung bình toàn danh mục — {avg.display_name} ({avg.tickers_evaluated} mã)
                  </td>
                  <td className="px-3.5 py-2.5 text-right">
                    RMSE TB: ${formatNumber(avg.avg_rmse, 2)}
                  </td>
                  <td className="px-3.5 py-2.5 text-right">
                    MAE TB: ${formatNumber(avg.avg_mae, 2)}
                  </td>
                  <td className="px-3.5 py-2.5 text-right">
                    MAPE TB: {formatPct(avg.avg_mape, 2)}
                  </td>
                  <td className="px-3.5 py-2.5 text-right">
                    Đúng xu hướng TB: {formatPct(avg.avg_directional_accuracy, 1)}
                  </td>
                  <td className="px-3.5 py-2.5 text-muted">
                    Dẫn đầu RMSE: {avg.rmse_wins}/{avg.tickers_evaluated} mã
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      {/* Architectural Serving Note */}
      <div className="flex items-start gap-2.5 rounded-md border border-hairline bg-surface px-4 py-3 text-xs text-muted">
        <Cpu className="mt-0.5 h-4 w-4 shrink-0 text-sky-400" />
        <span>
          Ghi chú kiến trúc MLOps: Cả hai mô hình được huấn luyện ngoại tuyến trên trạm GPU cục bộ
          theo phân tách thời gian nghiêm ngặt Huấn luyện / Kiểm định / Kiểm thử và đóng gói thành
          tệp trọng số phiên bản hóa. Trên máy chủ đám mây, mô hình được suy luận nhẹ trên CPU thông
          qua <strong className="text-ink">ONNX Runtime</strong> (cho mạng chuỗi LSTM) và{' '}
          <strong className="text-ink">Joblib</strong> (cho mô hình XGBoost và bộ chuẩn hóa), tối ưu
          hóa bộ nhớ cho hạ tầng máy chủ 2 GB RAM.
        </span>
      </div>
    </div>
  );
}
