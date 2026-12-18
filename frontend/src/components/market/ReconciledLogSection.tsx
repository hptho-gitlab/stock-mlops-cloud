import { useState } from 'react';
import { BookmarkPlus, CheckCircle2, Clock } from 'lucide-react';
import type {
  LiveModelMetricSummary,
  RecentPredictionLogItem,
} from '../../types/api';
import {
  formatDateVi,
  formatEvaluationStatusLabel,
  formatNumber,
  formatPct,
  formatPrice,
} from '../../lib/formatters';
import { TrendBadge } from '../TrendBadge';
import type { ForecastSnapshotTarget } from '../SaveForecastModal';

interface ReconciledLogSectionProps {
  ticker: string;
  currency: string;
  liveMetrics: Record<string, LiveModelMetricSummary>;
  recentLog: RecentPredictionLogItem[];
  onBookmarkForecast: (target: ForecastSnapshotTarget) => void;
}

export function ReconciledLogSection({
  ticker,
  currency,
  liveMetrics,
  recentLog,
  onBookmarkForecast,
}: ReconciledLogSectionProps) {
  const [modelFilter, setModelFilter] = useState<'all' | 'xgboost' | 'lstm'>('all');

  const xgb = liveMetrics.xgboost;
  const lstm = liveMetrics.lstm;

  const filteredRows = recentLog.filter((row) =>
    modelFilter === 'all' ? true : row.model_name === modelFilter,
  );

  const toSnapshot = (row: RecentPredictionLogItem): ForecastSnapshotTarget => ({
    predictionId: row.id,
    ticker: row.ticker || ticker,
    currency,
    modelDisplayName: row.display_name,
    horizonLabel: `T+${row.horizon_step}`,
    tradeDate: row.trade_date,
    targetDate: row.target_date,
    predictedClose: row.predicted_close,
    expectedPctChange: row.expected_pct_change,
    trendLabel: row.trend_label,
  });

  return (
    <section className="space-y-4">
      {/* 4 Live Reconciled Performance KPI Cards */}
      <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-md border border-hairline bg-surface p-3.5">
          <div className="text-[11px] font-medium text-muted">
            Sai số tuyệt đối trung bình (MAE)
          </div>
          <div className="mt-2 grid grid-cols-2 gap-2 tabular-nums">
            <div>
              <div className="text-[11px] text-amber-300">XGBoost</div>
              <div className="text-base font-semibold text-ink">
                {formatPrice(xgb?.mae ?? 0, currency)}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-sky-300">LSTM (ONNX)</div>
              <div className="text-base font-semibold text-ink">
                {formatPrice(lstm?.mae ?? 0, currency)}
              </div>
            </div>
          </div>
        </div>

        <div className="rounded-md border border-hairline bg-surface p-3.5">
          <div className="text-[11px] font-medium text-muted">
            Sai số phần trăm trung bình (MAPE)
          </div>
          <div className="mt-2 grid grid-cols-2 gap-2 tabular-nums">
            <div>
              <div className="text-[11px] text-amber-300">XGBoost</div>
              <div className="text-base font-semibold text-ink">
                {formatPct(xgb?.mape ?? 0, 2)}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-sky-300">LSTM (ONNX)</div>
              <div className="text-base font-semibold text-ink">
                {formatPct(lstm?.mape ?? 0, 2)}
              </div>
            </div>
          </div>
        </div>

        <div className="rounded-md border border-hairline bg-surface p-3.5">
          <div className="text-[11px] font-medium text-muted">
            Tỷ lệ đúng xu hướng thực tế
          </div>
          <div className="mt-2 grid grid-cols-2 gap-2 tabular-nums">
            <div>
              <div className="text-[11px] text-amber-300">XGBoost</div>
              <div className="text-base font-semibold text-ink">
                {formatPct(xgb?.directional_accuracy ?? 0, 1)}
              </div>
            </div>
            <div>
              <div className="text-[11px] text-sky-300">LSTM (ONNX)</div>
              <div className="text-base font-semibold text-ink">
                {formatPct(lstm?.directional_accuracy ?? 0, 1)}
              </div>
            </div>
          </div>
        </div>

        <div className="rounded-md border border-hairline bg-surface p-3.5">
          <div className="text-[11px] font-medium text-muted">
            Số phiên đã đối chiếu thực tế
          </div>
          <div className="mt-2 grid grid-cols-2 gap-2 tabular-nums">
            <div>
              <div className="text-[11px] text-amber-300">XGBoost</div>
              <div className="text-base font-semibold text-ink">
                {formatNumber(xgb?.reconciled_count ?? 0, 0)} phiên
              </div>
            </div>
            <div>
              <div className="text-[11px] text-sky-300">LSTM (ONNX)</div>
              <div className="text-base font-semibold text-ink">
                {formatNumber(lstm?.reconciled_count ?? 0, 0)} phiên
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Reconciled + Pending T+1 Log Table */}
      <div className="rounded-md border border-hairline bg-surface">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-4 py-3">
          <div>
            <h3 className="text-sm font-semibold text-ink">
              Nhật ký dự báo T+1 &amp; Đối chiếu giá đóng cửa gần đây
            </h3>
            <p className="mt-0.5 text-xs text-muted">
              Kết hợp phiên kế tiếp đang chờ chốt phiên và lịch sử các phiên đã xác thực sai số thực tế
            </p>
          </div>

          <div className="flex items-center rounded border border-hairline bg-canvas p-0.5 text-xs">
            {(
              [
                { key: 'all', label: 'Tất cả mô hình' },
                { key: 'xgboost', label: 'XGBoost' },
                { key: 'lstm', label: 'LSTM (ONNX)' },
              ] as const
            ).map((tab) => (
              <button
                key={tab.key}
                type="button"
                onClick={() => setModelFilter(tab.key)}
                className={`rounded px-2.5 py-1 font-medium transition-colors ${
                  modelFilter === tab.key
                    ? 'bg-elevated text-ink'
                    : 'text-muted hover:text-ink'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto max-h-[420px]">
          <table className="w-full min-w-[820px] border-collapse text-left text-xs">
            <thead className="sticky top-0 z-10 border-b border-hairline bg-elevated text-[11px] font-medium text-muted">
              <tr>
                <th className="px-3.5 py-2.5">Ngày giao dịch cơ sở</th>
                <th className="px-3.5 py-2.5">Ngày mục tiêu</th>
                <th className="px-3.5 py-2.5">Mô hình</th>
                <th className="px-3.5 py-2.5 text-right">Giá dự báo</th>
                <th className="px-3.5 py-2.5">Xu hướng kỳ vọng</th>
                <th className="px-3.5 py-2.5 text-right">Giá đóng cửa thực tế</th>
                <th className="px-3.5 py-2.5 text-right">Sai số tuyệt đối</th>
                <th className="px-3.5 py-2.5 text-right">Sai số (%)</th>
                <th className="px-3.5 py-2.5">Trạng thái</th>
                <th className="px-3.5 py-2.5 text-right">Nhật ký</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-hairline tabular-nums">
              {filteredRows.map((row) => {
                const isEval = row.evaluation_status === 'evaluated';
                return (
                  <tr key={row.id} className="hover:bg-canvas/45">
                    <td className="px-3.5 py-2.5 text-muted">
                      {formatDateVi(row.trade_date)}
                    </td>
                    <td className="px-3.5 py-2.5 font-medium text-ink">
                      {formatDateVi(row.target_date)}
                    </td>
                    <td className="px-3.5 py-2.5">
                      <span
                        className={`inline-flex items-center gap-1.5 font-medium ${
                          row.model_name === 'xgboost'
                            ? 'text-amber-300'
                            : 'text-sky-300'
                        }`}
                      >
                        <span
                          className={`h-1.5 w-1.5 rounded-full ${
                            row.model_name === 'xgboost' ? 'bg-xgb' : 'bg-lstm'
                          }`}
                        />
                        {row.display_name}
                      </span>
                    </td>
                    <td className="px-3.5 py-2.5 text-right font-semibold text-ink">
                      {formatPrice(row.predicted_close, currency)}
                    </td>
                    <td className="px-3.5 py-2.5">
                      <TrendBadge
                        trend={row.trend_label}
                        pctChange={row.expected_pct_change}
                        compact
                      />
                    </td>
                    <td className="px-3.5 py-2.5 text-right text-ink">
                      {isEval && row.actual_close !== null ? (
                        formatPrice(row.actual_close, currency)
                      ) : (
                        <span className="text-[11px] text-muted">Chờ chốt phiên</span>
                      )}
                    </td>
                    <td className="px-3.5 py-2.5 text-right text-ink">
                      {isEval && row.abs_error !== null ? (
                        formatPrice(row.abs_error, currency)
                      ) : (
                        <span className="text-[11px] text-muted">Chờ chốt phiên</span>
                      )}
                    </td>
                    <td className="px-3.5 py-2.5 text-right text-ink">
                      {isEval && row.pct_error !== null ? (
                        formatPct(row.pct_error, 2)
                      ) : (
                        <span className="text-[11px] text-muted">Chờ chốt phiên</span>
                      )}
                    </td>
                    <td className="px-3.5 py-2.5">
                      {isEval ? (
                        <span className="inline-flex items-center gap-1 rounded border border-bull/35 bg-bull/10 px-2 py-0.5 text-[11px] font-medium text-bullBright">
                          <CheckCircle2 className="h-3 w-3" />
                          <span>{formatEvaluationStatusLabel(row.evaluation_status)}</span>
                        </span>
                      ) : (
                        <span className="inline-flex items-center gap-1 rounded border border-amber-500/35 bg-amber-500/10 px-2 py-0.5 text-[11px] font-medium text-amber-300">
                          <Clock className="h-3 w-3" />
                          <span>{formatEvaluationStatusLabel(row.evaluation_status)}</span>
                        </span>
                      )}
                    </td>
                    <td className="px-3.5 py-2.5 text-right">
                      <button
                        type="button"
                        onClick={() => onBookmarkForecast(toSnapshot(row))}
                        className="inline-flex items-center gap-1 rounded border border-hairline bg-canvas px-2 py-1 text-[11px] text-muted hover:border-sky-500/45 hover:text-ink"
                      >
                        <BookmarkPlus className="h-3 w-3 text-sky-400" />
                        <span>Lưu dự báo</span>
                      </button>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
