import { AlertTriangle, BookmarkPlus, Crosshair, GitBranch } from 'lucide-react';
import type { FutureHorizonForecastItem } from '../../types/api';
import { formatDateVi, formatPrice } from '../../lib/formatters';
import { TrendBadge } from '../TrendBadge';
import type { ForecastSnapshotTarget } from '../SaveForecastModal';

interface MultiHorizonSectionProps {
  ticker: string;
  currency: string;
  latestTradeDate: string | null;
  latestClose: number | null;
  futureForecasts: FutureHorizonForecastItem[];
  onBookmarkForecast: (target: ForecastSnapshotTarget) => void;
}

export function MultiHorizonSection({
  ticker,
  currency,
  latestTradeDate,
  latestClose,
  futureForecasts,
  onBookmarkForecast,
}: MultiHorizonSectionProps) {
  const primaryForecasts = futureForecasts.filter((f) => f.is_primary);
  const recursiveSteps = [2, 3, 4, 5]
    .map((step) => {
      const xgb = futureForecasts.find(
        (f) => f.horizon_step === step && f.model_name === 'xgboost',
      );
      const lstm = futureForecasts.find(
        (f) => f.horizon_step === step && f.model_name === 'lstm',
      );
      return {
        step,
        label: `T+${step}`,
        targetDate: xgb?.target_date ?? lstm?.target_date ?? null,
        xgb,
        lstm,
      };
    })
    .filter((row) => row.xgb || row.lstm);

  const toSnapshot = (item: FutureHorizonForecastItem): ForecastSnapshotTarget => ({
    predictionId: item.id,
    ticker: item.ticker || ticker,
    currency,
    modelDisplayName: item.display_name,
    horizonLabel: item.horizon_label,
    tradeDate: item.trade_date,
    targetDate: item.target_date,
    predictedClose: item.predicted_close,
    expectedPctChange: item.expected_pct_change,
    trendLabel: item.trend_label,
  });

  return (
    <section className="rounded-md border border-hairline bg-surface">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-4 py-3">
        <div>
          <h3 className="text-sm font-semibold text-ink">
            Khung Dự báo Ngắn hạn (T+1 đến T+5)
          </h3>
          <p className="mt-0.5 text-xs text-muted">
            Phiên cơ sở: <span className="text-ink tabular-nums">{formatDateVi(latestTradeDate)}</span>
            {latestClose !== null && (
              <>
                {' '}
                · Giá đóng cửa cơ sở:{' '}
                <span className="text-ink tabular-nums">
                  {formatPrice(latestClose, currency)}
                </span>
              </>
            )}
          </p>
        </div>
        <span className="rounded border border-hairline bg-canvas px-2.5 py-1 text-[11px] text-muted">
          Tách biệt dự báo trực tiếp T+1 và ngoại suy đệ quy T+2 – T+5
        </span>
      </div>

      <div className="grid grid-cols-1 gap-4 p-4 xl:grid-cols-12">
        {/* Left: Primary T+1 Direct Forecasts */}
        <div className="space-y-3 xl:col-span-5">
          <div className="flex items-center justify-between">
            <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-ink">
              <Crosshair className="h-3.5 w-3.5 text-bullBright" />
              <span>Dự báo chính phiên kế tiếp (T+1)</span>
            </div>
            <span className="rounded border border-bull/35 bg-bull/10 px-2 py-0.5 text-[10px] font-medium text-bullBright">
              Độ tin cậy chuẩn
            </span>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-1">
            {primaryForecasts.map((item) => {
              const isXgb = item.model_name === 'xgboost';
              return (
                <div
                  key={item.id}
                  className="rounded border border-hairline bg-canvas p-3.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <span
                        className={`inline-block h-2 w-2 rounded-full ${
                          isXgb ? 'bg-xgb' : 'bg-lstm'
                        }`}
                      />
                      <span className="text-xs font-semibold text-ink">
                        {item.display_name}
                      </span>
                      <span className="rounded border border-hairline bg-surface px-1.5 py-0.5 text-[10px] font-medium text-muted tabular-nums">
                        {item.horizon_label}
                      </span>
                    </div>

                    <button
                      type="button"
                      onClick={() => onBookmarkForecast(toSnapshot(item))}
                      className="inline-flex items-center gap-1 rounded border border-hairline bg-surface px-2 py-1 text-[11px] font-medium text-muted transition-colors hover:border-sky-500/45 hover:text-ink"
                    >
                      <BookmarkPlus className="h-3 w-3 text-sky-400" />
                      <span>Lưu dự báo</span>
                    </button>
                  </div>

                  <div className="mt-3 flex items-baseline justify-between gap-2">
                    <div className="text-xl font-semibold tracking-tight text-ink tabular-nums">
                      {formatPrice(item.predicted_close, currency)}
                    </div>
                    <TrendBadge
                      trend={item.trend_label}
                      pctChange={item.expected_pct_change}
                    />
                  </div>

                  <div className="mt-2.5 flex items-center justify-between border-t border-hairline pt-2 text-[11px] text-muted tabular-nums">
                    <span>Ngày mục tiêu: {formatDateVi(item.target_date)}</span>
                    <span>Dữ liệu thực tế 100%</span>
                  </div>
                </div>
              );
            })}

            {primaryForecasts.length === 0 && (
              <div className="rounded border border-hairline bg-canvas p-4 text-xs text-muted">
                Chưa có bản ghi dự báo T+1 cho mã cổ phiếu này.
              </div>
            )}
          </div>
        </div>

        {/* Right: Recursive Short-Term Extrapolation (T+2 .. T+5) */}
        <div className="flex flex-col justify-between space-y-3 xl:col-span-7">
          <div className="space-y-2">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="inline-flex items-center gap-1.5 text-xs font-semibold text-ink">
                <GitBranch className="h-3.5 w-3.5 text-amber-400" />
                <span>Ngoại suy đệ quy ngắn hạn (T+2 – T+5)</span>
              </div>
              <span className="rounded border border-amber-500/35 bg-amber-500/10 px-2 py-0.5 text-[10px] font-medium text-amber-300">
                Sai số tích lũy tăng dần theo bước dự báo
              </span>
            </div>

            <div className="overflow-x-auto rounded border border-hairline bg-canvas">
              <table className="w-full min-w-[540px] border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-hairline bg-surface/70 text-[11px] font-medium text-muted">
                    <th className="px-3 py-2">Kỳ hạn</th>
                    <th className="px-3 py-2">Ngày mục tiêu</th>
                    <th className="px-3 py-2">Dự báo XGBoost</th>
                    <th className="px-3 py-2">Dự báo LSTM (ONNX)</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-hairline tabular-nums">
                  {recursiveSteps.map((row) => (
                    <tr key={row.step} className="hover:bg-surface/40">
                      <td className="px-3 py-2.5 font-semibold text-ink">
                        <span className="rounded border border-hairline bg-surface px-2 py-0.5 text-[11px]">
                          {row.label}
                        </span>
                      </td>
                      <td className="px-3 py-2.5 text-muted">
                        {formatDateVi(row.targetDate)}
                      </td>
                      <td className="px-3 py-2.5">
                        {row.xgb ? (
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex items-center gap-2">
                              <span className="font-semibold text-ink">
                                {formatPrice(row.xgb.predicted_close, currency)}
                              </span>
                              <TrendBadge
                                trend={row.xgb.trend_label}
                                pctChange={row.xgb.expected_pct_change}
                                compact
                              />
                            </div>
                            <button
                              type="button"
                              onClick={() => onBookmarkForecast(toSnapshot(row.xgb!))}
                              title="Lưu dự báo XGBoost"
                              className="inline-flex items-center gap-1 rounded border border-hairline bg-surface px-2 py-0.5 text-[11px] text-muted hover:border-sky-500/45 hover:text-ink"
                            >
                              <BookmarkPlus className="h-3 w-3 text-sky-400" />
                              <span>Lưu dự báo</span>
                            </button>
                          </div>
                        ) : (
                          <span className="text-muted">Chưa có</span>
                        )}
                      </td>
                      <td className="px-3 py-2.5">
                        {row.lstm ? (
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <div className="flex items-center gap-2">
                              <span className="font-semibold text-ink">
                                {formatPrice(row.lstm.predicted_close, currency)}
                              </span>
                              <TrendBadge
                                trend={row.lstm.trend_label}
                                pctChange={row.lstm.expected_pct_change}
                                compact
                              />
                            </div>
                            <button
                              type="button"
                              onClick={() => onBookmarkForecast(toSnapshot(row.lstm!))}
                              title="Lưu dự báo LSTM (ONNX)"
                              className="inline-flex items-center gap-1 rounded border border-hairline bg-surface px-2 py-0.5 text-[11px] text-muted hover:border-sky-500/45 hover:text-ink"
                            >
                              <BookmarkPlus className="h-3 w-3 text-sky-400" />
                              <span>Lưu dự báo</span>
                            </button>
                          </div>
                        ) : (
                          <span className="text-muted">Chưa có</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>

          <div className="flex items-start gap-2 rounded border border-amber-500/25 bg-amber-500/5 px-3 py-2 text-[11px] text-muted">
            <AlertTriangle className="mt-0.5 h-3.5 w-3.5 shrink-0 text-amber-400" />
            <span>
              Lưu ý định lượng: Các bước <strong className="text-ink">T+2 đến T+5</strong> được
              tính bằng phương pháp cuốn chiếu giá dự báo trên bộ nhớ tạm (không ghi đè dữ liệu gốc,
              không huấn luyện lại). Độ bất định tăng dần theo độ dài kỳ hạn nên chỉ sử dụng để
              tham khảo xu hướng ngắn hạn.
            </span>
          </div>
        </div>
      </div>
    </section>
  );
}
