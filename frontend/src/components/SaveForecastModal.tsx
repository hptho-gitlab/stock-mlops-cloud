import { useState, type FormEvent } from 'react';
import { BookmarkPlus, CheckCircle2, X } from 'lucide-react';
import { api, extractApiError } from '../lib/apiClient';
import { formatDateVi, formatPrice } from '../lib/formatters';
import type { TrendLabel } from '../types/api';
import { TrendBadge } from './TrendBadge';

export interface ForecastSnapshotTarget {
  predictionId: number;
  ticker: string;
  currency: string;
  modelDisplayName: string;
  horizonLabel: string;
  tradeDate: string;
  targetDate: string;
  predictedClose: number;
  expectedPctChange: number;
  trendLabel: TrendLabel;
}

interface SaveForecastModalProps {
  target: ForecastSnapshotTarget | null;
  onClose: () => void;
  onSaved?: (message: string) => void;
}

export function SaveForecastModal({ target, onClose, onSaved }: SaveForecastModalProps) {
  const [note, setNote] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!target) return null;

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setSubmitting(true);
    setError(null);
    try {
      const created = await api.createSavedForecast({
        prediction_id: target.predictionId,
        personal_note: note.trim() || null,
      });
      const statusHint =
        created.evaluation_status === 'evaluated'
          ? 'đã tự động đối chiếu với giá đóng cửa thực tế'
          : 'sẽ tự động đối chiếu khi phiên mục tiêu đóng cửa';
      onSaved?.(`Đã lưu dự báo ${target.ticker} (${target.horizonLabel} · ${target.modelDisplayName}) — ${statusHint}.`);
      setNote('');
      onClose();
    } catch (err) {
      setError(extractApiError(err, 'Không thể lưu bản ghi dự báo vào nhật ký.'));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4">
      <div className="w-full max-w-md rounded-md border border-hairline bg-surface p-5 shadow-xl">
        <div className="flex items-start justify-between gap-3 border-b border-hairline pb-3">
          <div className="flex items-center gap-2">
            <BookmarkPlus className="h-4 w-4 text-sky-400" />
            <h3 className="text-sm font-semibold text-ink">
              Lưu dự báo vào Nhật ký cá nhân
            </h3>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded p-1 text-muted hover:bg-elevated hover:text-ink"
            aria-label="Đóng hộp thoại"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <form onSubmit={handleSubmit} className="mt-4 space-y-4">
          <div className="rounded border border-hairline bg-canvas p-3 text-xs space-y-2">
            <div className="flex items-center justify-between">
              <span className="text-muted">Mã cổ phiếu &amp; Kỳ hạn</span>
              <span className="font-semibold text-ink tabular-nums">
                {target.ticker} · {target.horizonLabel} ({target.modelDisplayName})
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-muted">Ngày cơ sở → Ngày mục tiêu</span>
              <span className="text-ink tabular-nums">
                {formatDateVi(target.tradeDate)} → {formatDateVi(target.targetDate)}
              </span>
            </div>
            <div className="flex items-center justify-between">
              <span className="text-muted">Giá dự báo &amp; Xu hướng</span>
              <div className="flex items-center gap-2">
                <span className="font-semibold text-ink tabular-nums">
                  {formatPrice(target.predictedClose, target.currency)}
                </span>
                <TrendBadge
                  trend={target.trendLabel}
                  pctChange={target.expectedPctChange}
                  compact
                />
              </div>
            </div>
          </div>

          <div>
            <label
              htmlFor="forecast-personal-note"
              className="mb-1.5 block text-xs font-medium text-ink"
            >
              Ghi chú nhận định cá nhân (tùy chọn)
            </label>
            <textarea
              id="forecast-personal-note"
              rows={3}
              maxLength={2000}
              value={note}
              onChange={(e) => setNote(e.target.value)}
              placeholder="Ví dụ: Theo dõi phản ứng giá quanh đường SMA 20 trước khi giải ngân..."
              className="w-full rounded border border-hairline bg-canvas px-3 py-2 text-xs text-ink placeholder:text-muted/70 focus:border-sky-500/60 focus:outline-none"
            />
            <p className="mt-1 text-[11px] text-muted">
              Hệ thống sẽ tự động cập nhật giá đóng cửa thực tế và sai số dự báo sau khi phiên mục tiêu kết thúc.
            </p>
          </div>

          {error && (
            <div className="rounded border border-bear/40 bg-bear/10 px-3 py-2 text-xs text-bearBright">
              {error}
            </div>
          )}

          <div className="flex items-center justify-end gap-2 pt-1">
            <button
              type="button"
              onClick={onClose}
              className="rounded border border-hairline bg-canvas px-3 py-1.5 text-xs font-medium text-muted hover:text-ink"
            >
              Hủy bỏ
            </button>
            <button
              type="submit"
              disabled={submitting}
              className="inline-flex items-center gap-1.5 rounded border border-sky-500/40 bg-sky-500/20 px-3.5 py-1.5 text-xs font-medium text-sky-100 hover:bg-sky-500/30 disabled:opacity-50"
            >
              <CheckCircle2 className="h-3.5 w-3.5" />
              <span>{submitting ? 'Đang lưu...' : 'Lưu vào nhật ký'}</span>
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}
