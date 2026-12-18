import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  ArrowUpRight,
  Check,
  CheckCircle2,
  Clock,
  Filter,
  Pencil,
  Plus,
  RefreshCw,
  StarOff,
  Trash2,
  X,
} from 'lucide-react';
import { Link, Navigate } from 'react-router-dom';
import { useAuth } from '../context/AuthContext';
import { api, extractApiError } from '../lib/apiClient';
import {
  formatDateTimeVi,
  formatDateVi,
  formatEvaluationStatusLabel,
  formatMarketLabel,
  formatMarketSectorCaption,
  formatPct,
  formatPrice,
  formatSectorLabel,
  formatSignedPct,
} from '../lib/formatters';
import type {
  MarketTickerItem,
  SavedForecastItem,
  WatchlistItem,
} from '../types/api';
import { TrendBadge } from '../components/TrendBadge';

export function WorkspacePage() {
  const { user, loading: authLoading } = useAuth();

  const [watchlist, setWatchlist] = useState<WatchlistItem[]>([]);
  const [catalog, setCatalog] = useState<MarketTickerItem[]>([]);
  const [savedForecasts, setSavedForecasts] = useState<SavedForecastItem[]>([]);

  const [marketFilter, setMarketFilter] = useState<string>('ALL');
  const [sectorFilter, setSectorFilter] = useState<string>('ALL');
  const [tickerToAdd, setTickerToAdd] = useState<string>('');

  const [editingId, setEditingId] = useState<number | null>(null);
  const [editingNote, setEditingNote] = useState<string>('');
  const [savingNoteId, setSavingNoteId] = useState<number | null>(null);

  const [loading, setLoading] = useState<boolean>(true);
  const [banner, setBanner] = useState<{ type: 'ok' | 'err'; text: string } | null>(null);

  const loadWorkspaceData = useCallback(async () => {
    if (!user) return;
    setLoading(true);
    try {
      const [wlRes, sfRes, catRes] = await Promise.all([
        api.getWatchlist(),
        api.getSavedForecasts(),
        api.getMarketTickers(),
      ]);
      setWatchlist(wlRes.items);
      setSavedForecasts(sfRes.items);
      setCatalog(catRes.tickers);
    } catch (err) {
      setBanner({
        type: 'err',
        text: extractApiError(err, 'Không thể tải dữ liệu không gian cá nhân.'),
      });
    } finally {
      setLoading(false);
    }
  }, [user]);

  useEffect(() => {
    if (user) {
      void loadWorkspaceData();
    }
  }, [user, loadWorkspaceData]);

  useEffect(() => {
    if (!banner) return;
    const id = window.setTimeout(() => setBanner(null), 4500);
    return () => window.clearTimeout(id);
  }, [banner]);

  const availableMarkets = useMemo(() => {
    const set = new Set<string>();
    for (const item of watchlist) set.add(item.market);
    for (const item of catalog) set.add(item.market);
    return Array.from(set);
  }, [watchlist, catalog]);

  const availableSectors = useMemo(() => {
    const set = new Set<string>();
    for (const item of watchlist) set.add(item.sector);
    for (const item of catalog) set.add(item.sector);
    return Array.from(set);
  }, [watchlist, catalog]);

  const unpinnedTickers = useMemo(() => {
    const pinned = new Set(watchlist.map((w) => w.ticker));
    return catalog.filter((t) => !pinned.has(t.ticker));
  }, [watchlist, catalog]);

  const filteredWatchlist = useMemo(() => {
    return watchlist.filter((item) => {
      const matchMarket =
        marketFilter === 'ALL' || item.market.toUpperCase() === marketFilter;
      const matchSector =
        sectorFilter === 'ALL' || item.sector.toUpperCase() === sectorFilter;
      return matchMarket && matchSector;
    });
  }, [watchlist, marketFilter, sectorFilter]);

  if (authLoading) {
    return (
      <div className="mx-auto max-w-[1600px] px-6 py-12 text-center text-xs text-muted">
        Đang xác thực phiên làm việc...
      </div>
    );
  }

  if (!user) {
    return <Navigate to="/login" replace />;
  }

  const handlePinSelected = async () => {
    if (!tickerToAdd) return;
    try {
      const res = await api.pinTicker(tickerToAdd);
      setTickerToAdd('');
      setBanner({ type: 'ok', text: res.message });
      await loadWorkspaceData();
    } catch (err) {
      setBanner({
        type: 'err',
        text: extractApiError(err, 'Không thể thêm mã cổ phiếu vào danh mục.'),
      });
    }
  };

  const handleUnpin = async (ticker: string) => {
    try {
      const res = await api.unpinTicker(ticker);
      setWatchlist((prev) => prev.filter((item) => item.ticker !== ticker));
      setBanner({ type: 'ok', text: res.message });
    } catch (err) {
      setBanner({
        type: 'err',
        text: extractApiError(err, 'Không thể gỡ mã khỏi danh mục theo dõi.'),
      });
    }
  };

  const startEditNote = (entry: SavedForecastItem) => {
    setEditingId(entry.id);
    setEditingNote(entry.personal_note ?? '');
  };

  const cancelEditNote = () => {
    setEditingId(null);
    setEditingNote('');
  };

  const saveEditedNote = async (entryId: number) => {
    setSavingNoteId(entryId);
    try {
      const updated = await api.updateSavedForecastNote(
        entryId,
        editingNote.trim() || null,
      );
      setSavedForecasts((prev) =>
        prev.map((item) => (item.id === entryId ? updated : item)),
      );
      setEditingId(null);
      setBanner({ type: 'ok', text: 'Đã cập nhật ghi chú nhật ký dự báo.' });
    } catch (err) {
      setBanner({
        type: 'err',
        text: extractApiError(err, 'Không thể cập nhật ghi chú cá nhân.'),
      });
    } finally {
      setSavingNoteId(null);
    }
  };

  const handleDeleteForecast = async (entryId: number) => {
    try {
      await api.deleteSavedForecast(entryId);
      setSavedForecasts((prev) => prev.filter((item) => item.id !== entryId));
      setBanner({ type: 'ok', text: 'Đã xóa bản ghi dự báo khỏi nhật ký cá nhân.' });
    } catch (err) {
      setBanner({
        type: 'err',
        text: extractApiError(err, 'Không thể xóa bản ghi nhật ký.'),
      });
    }
  };

  return (
    <div className="mx-auto max-w-[1600px] space-y-6 px-4 py-6 sm:px-6">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-hairline bg-surface px-5 py-4">
        <div>
          <h1 className="text-base font-semibold text-ink">
            Danh mục theo dõi &amp; Nhật ký tự đánh giá dự báo
          </h1>
          <p className="mt-0.5 text-xs text-muted">
            Tài khoản: <span className="text-ink">{user.full_name}</span> ({user.email}) · Tự động
            đối chiếu giá đóng cửa thực tế khi phiên mục tiêu hoàn tất
          </p>
        </div>

        <button
          type="button"
          onClick={() => void loadWorkspaceData()}
          className="inline-flex items-center gap-1.5 rounded border border-hairline bg-canvas px-3 py-1.5 text-xs font-medium text-muted hover:text-ink"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          <span>Làm mới dữ liệu</span>
        </button>
      </div>

      {banner && (
        <div
          className={`rounded border px-4 py-2.5 text-xs ${
            banner.type === 'ok'
              ? 'border-sky-500/40 bg-sky-500/10 text-sky-100'
              : 'border-bear/40 bg-bear/10 text-bearBright'
          }`}
        >
          {banner.text}
        </div>
      )}

      {/* 1. Watchlist Section */}
      <section className="rounded-md border border-hairline bg-surface">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-hairline px-4 py-3.5">
          <div>
            <h2 className="text-sm font-semibold text-ink">
              Danh mục theo dõi cá nhân ({filteredWatchlist.length})
            </h2>
            <p className="mt-0.5 text-xs text-muted">
              Hỗ trợ lọc mở rộng theo thị trường và nhóm ngành kinh tế
            </p>
          </div>

          {/* Market / Sector Filters + Quick Add */}
          <div className="flex flex-wrap items-center gap-2">
            <div className="inline-flex items-center gap-1.5 text-xs text-muted">
              <Filter className="h-3.5 w-3.5" />
              <span>Bộ lọc:</span>
            </div>

            <select
              aria-label="Lọc theo thị trường"
              value={marketFilter}
              onChange={(e) => setMarketFilter(e.target.value)}
              className="rounded border border-hairline bg-canvas px-2.5 py-1.5 text-xs text-ink focus:border-sky-500/60 focus:outline-none"
            >
              <option value="ALL">Tất cả thị trường</option>
              {availableMarkets.map((mkt) => (
                <option key={mkt} value={mkt.toUpperCase()}>
                  Thị trường {formatMarketLabel(mkt)}
                </option>
              ))}
            </select>

            <select
              aria-label="Lọc theo nhóm ngành"
              value={sectorFilter}
              onChange={(e) => setSectorFilter(e.target.value)}
              className="rounded border border-hairline bg-canvas px-2.5 py-1.5 text-xs text-ink focus:border-sky-500/60 focus:outline-none"
            >
              <option value="ALL">Tất cả nhóm ngành</option>
              {availableSectors.map((sec) => (
                <option key={sec} value={sec.toUpperCase()}>
                  Ngành {formatSectorLabel(sec)}
                </option>
              ))}
            </select>

            {unpinnedTickers.length > 0 && (
              <div className="flex items-center gap-1.5">
                <select
                  aria-label="Chọn mã cổ phiếu để thêm"
                  value={tickerToAdd}
                  onChange={(e) => setTickerToAdd(e.target.value)}
                  className="rounded border border-hairline bg-canvas px-2.5 py-1.5 text-xs text-ink focus:border-sky-500/60 focus:outline-none"
                >
                  <option value="">+ Thêm mã theo dõi...</option>
                  {unpinnedTickers.map((t) => (
                    <option key={t.ticker} value={t.ticker}>
                      {t.ticker} — {t.company_name}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  disabled={!tickerToAdd}
                  onClick={() => void handlePinSelected()}
                  className="inline-flex items-center gap-1 rounded border border-sky-500/40 bg-sky-500/15 px-2.5 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/25 disabled:opacity-40"
                >
                  <Plus className="h-3.5 w-3.5" />
                  <span>Ghim</span>
                </button>
              </div>
            )}
          </div>
        </div>

        {filteredWatchlist.length === 0 ? (
          <div className="p-8 text-center text-xs text-muted">
            Chưa có mã cổ phiếu nào phù hợp với bộ lọc hiện tại trong danh mục theo dõi.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[860px] border-collapse text-left text-xs">
              <thead className="border-b border-hairline bg-elevated text-[11px] font-medium text-muted">
                <tr>
                  <th className="px-4 py-2.5">Mã CK &amp; Doanh nghiệp</th>
                  <th className="px-4 py-2.5">Thị trường · Ngành</th>
                  <th className="px-4 py-2.5 text-right">Giá đóng cửa</th>
                  <th className="px-4 py-2.5 text-right">Biến động ngày</th>
                  <th className="px-4 py-2.5">Dự báo T+1 (XGBoost)</th>
                  <th className="px-4 py-2.5">Dự báo T+1 (LSTM-ONNX)</th>
                  <th className="px-4 py-2.5 text-right">Thao tác</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline tabular-nums">
                {filteredWatchlist.map((item) => {
                  const xgb = item.t1_forecasts?.xgboost;
                  const lstm = item.t1_forecasts?.lstm;
                  const pos = (item.daily_change_pct ?? 0) >= 0;

                  return (
                    <tr key={item.ticker} className="hover:bg-canvas/45">
                      <td className="px-4 py-3">
                        <div className="font-semibold text-ink">{item.ticker}</div>
                        <div className="text-[11px] text-muted">{item.company_name}</div>
                      </td>
                      <td className="px-4 py-3 text-muted">
                        {formatMarketSectorCaption(item.market, item.sector)}
                      </td>
                      <td className="px-4 py-3 text-right font-semibold text-ink">
                        {formatPrice(item.close, item.currency)}
                      </td>
                      <td
                        className={`px-4 py-3 text-right font-medium ${
                          pos ? 'text-bullBright' : 'text-bearBright'
                        }`}
                      >
                        {formatSignedPct(item.daily_change_pct, 2)}
                      </td>
                      <td className="px-4 py-3">
                        {xgb ? (
                          <div className="flex items-center gap-2">
                            <span className="font-semibold text-ink">
                              {formatPrice(xgb.predicted_close, item.currency)}
                            </span>
                            <TrendBadge
                              trend={xgb.trend_label}
                              pctChange={xgb.expected_pct_change}
                              compact
                            />
                          </div>
                        ) : (
                          <span className="text-muted">Chưa có</span>
                        )}
                      </td>
                      <td className="px-4 py-3">
                        {lstm ? (
                          <div className="flex items-center gap-2">
                            <span className="font-semibold text-ink">
                              {formatPrice(lstm.predicted_close, item.currency)}
                            </span>
                            <TrendBadge
                              trend={lstm.trend_label}
                              pctChange={lstm.expected_pct_change}
                              compact
                            />
                          </div>
                        ) : (
                          <span className="text-muted">Chưa có</span>
                        )}
                      </td>
                      <td className="px-4 py-3 text-right">
                        <div className="inline-flex items-center gap-2">
                          <Link
                            to={`/?ticker=${encodeURIComponent(item.ticker)}`}
                            className="inline-flex items-center gap-1 rounded border border-hairline bg-canvas px-2.5 py-1 text-[11px] font-medium text-sky-300 hover:border-sky-500/45 hover:text-sky-200"
                          >
                            <span>Xem biểu đồ</span>
                            <ArrowUpRight className="h-3 w-3" />
                          </Link>
                          <button
                            type="button"
                            onClick={() => void handleUnpin(item.ticker)}
                            className="inline-flex items-center gap-1 rounded border border-hairline bg-canvas px-2.5 py-1 text-[11px] font-medium text-muted hover:border-bear/45 hover:text-bearBright"
                          >
                            <StarOff className="h-3 w-3" />
                            <span>Bỏ theo dõi</span>
                          </button>
                        </div>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>

      {/* 2. Saved Forecasts & Self-Evaluation Journal */}
      <section className="rounded-md border border-hairline bg-surface">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-4 py-3.5">
          <div>
            <h2 className="text-sm font-semibold text-ink">
              Nhật ký dự báo đã lưu ({savedForecasts.length})
            </h2>
            <p className="mt-0.5 text-xs text-muted">
              Theo dõi nhận định cá nhân và tự động kiểm chứng sai số sau khi thị trường đóng cửa
            </p>
          </div>
          <Link
            to="/"
            className="inline-flex items-center gap-1 rounded border border-hairline bg-canvas px-3 py-1.5 text-xs font-medium text-sky-300 hover:border-sky-500/45"
          >
            <span>Lưu thêm dự báo từ trang Thị trường</span>
            <ArrowUpRight className="h-3.5 w-3.5" />
          </Link>
        </div>

        {savedForecasts.length === 0 ? (
          <div className="p-8 text-center text-xs text-muted">
            Bạn chưa lưu bản ghi dự báo nào. Hãy chọn nút &ldquo;Lưu dự báo&rdquo; tại trang Thị trường để bắt đầu ghi nhật ký định lượng.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[1040px] border-collapse text-left text-xs">
              <thead className="border-b border-hairline bg-elevated text-[11px] font-medium text-muted">
                <tr>
                  <th className="px-3.5 py-2.5">Ngày lưu</th>
                  <th className="px-3.5 py-2.5">Mã CK</th>
                  <th className="px-3.5 py-2.5">Ngày mục tiêu</th>
                  <th className="px-3.5 py-2.5">Kỳ hạn &amp; Mô hình</th>
                  <th className="px-3.5 py-2.5 text-right">Giá dự báo &amp; Xu hướng</th>
                  <th className="px-3.5 py-2.5 text-right">Giá thực tế</th>
                  <th className="px-3.5 py-2.5 text-right">Sai số</th>
                  <th className="px-3.5 py-2.5">Trạng thái</th>
                  <th className="px-3.5 py-2.5">Ghi chú cá nhân</th>
                  <th className="px-3.5 py-2.5 text-right">Xóa</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline tabular-nums">
                {savedForecasts.map((entry) => {
                  const isEval = entry.evaluation_status === 'evaluated';
                  const isEditing = editingId === entry.id;

                  return (
                    <tr key={entry.id} className="hover:bg-canvas/45">
                      <td className="px-3.5 py-3 text-muted">
                        {formatDateTimeVi(entry.created_at)}
                      </td>
                      <td className="px-3.5 py-3 font-semibold text-ink">
                        <Link
                          to={`/?ticker=${encodeURIComponent(entry.ticker)}`}
                          className="hover:text-sky-300"
                        >
                          {entry.ticker}
                        </Link>
                      </td>
                      <td className="px-3.5 py-3 text-ink">
                        {formatDateVi(entry.target_date)}
                      </td>
                      <td className="px-3.5 py-3">
                        <div className="flex items-center gap-1.5">
                          <span className="rounded border border-hairline bg-canvas px-1.5 py-0.5 text-[11px] font-semibold text-ink">
                            {entry.horizon_label}
                          </span>
                          <span
                            className={`font-medium ${
                              entry.model_name === 'xgboost'
                                ? 'text-amber-300'
                                : 'text-sky-300'
                            }`}
                          >
                            {entry.display_name}
                          </span>
                        </div>
                      </td>
                      <td className="px-3.5 py-3 text-right">
                        <div className="inline-flex flex-col items-end gap-1">
                          <span className="font-semibold text-ink">
                            {formatPrice(entry.predicted_close, 'USD')}
                          </span>
                          <TrendBadge
                            trend={entry.trend_label}
                            pctChange={entry.expected_pct_change}
                            compact
                          />
                        </div>
                      </td>
                      <td className="px-3.5 py-3 text-right text-ink">
                        {isEval && entry.actual_close !== null ? (
                          formatPrice(entry.actual_close, 'USD')
                        ) : (
                          <span className="text-[11px] text-muted">Chờ chốt phiên</span>
                        )}
                      </td>
                      <td className="px-3.5 py-3 text-right text-ink">
                        {isEval && entry.abs_error !== null ? (
                          <div>
                            <div>{formatPrice(entry.abs_error, 'USD')}</div>
                            <div className="text-[11px] text-muted">
                              ({formatPct(entry.pct_error, 2)})
                            </div>
                          </div>
                        ) : (
                          <span className="text-[11px] text-muted">Chờ chốt phiên</span>
                        )}
                      </td>
                      <td className="px-3.5 py-3">
                        {isEval ? (
                          <span className="inline-flex items-center gap-1 rounded border border-bull/35 bg-bull/10 px-2 py-0.5 text-[11px] font-medium text-bullBright">
                            <CheckCircle2 className="h-3 w-3" />
                            <span>{formatEvaluationStatusLabel(entry.evaluation_status)}</span>
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 rounded border border-amber-500/35 bg-amber-500/10 px-2 py-0.5 text-[11px] font-medium text-amber-300">
                            <Clock className="h-3 w-3" />
                            <span>{formatEvaluationStatusLabel(entry.evaluation_status)}</span>
                          </span>
                        )}
                      </td>
                      <td className="max-w-xs px-3.5 py-3 font-sans">
                        {isEditing ? (
                          <div className="flex items-center gap-1.5">
                            <input
                              type="text"
                              value={editingNote}
                              onChange={(e) => setEditingNote(e.target.value)}
                              maxLength={2000}
                              placeholder="Nhập ghi chú..."
                              className="w-48 rounded border border-sky-500/50 bg-canvas px-2 py-1 text-xs text-ink focus:outline-none"
                            />
                            <button
                              type="button"
                              disabled={savingNoteId === entry.id}
                              onClick={() => void saveEditedNote(entry.id)}
                              title="Lưu ghi chú"
                              className="rounded border border-bull/40 bg-bull/15 p-1 text-bullBright hover:bg-bull/25"
                            >
                              <Check className="h-3.5 w-3.5" />
                            </button>
                            <button
                              type="button"
                              onClick={cancelEditNote}
                              title="Hủy chỉnh sửa"
                              className="rounded border border-hairline bg-canvas p-1 text-muted hover:text-ink"
                            >
                              <X className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        ) : (
                          <div className="flex items-start justify-between gap-2">
                            <span className="line-clamp-2 text-xs text-ink/90">
                              {entry.personal_note || (
                                <span className="italic text-muted">Chưa có ghi chú</span>
                              )}
                            </span>
                            <button
                              type="button"
                              onClick={() => startEditNote(entry)}
                              title="Chỉnh sửa ghi chú"
                              className="shrink-0 rounded p-1 text-muted hover:bg-canvas hover:text-ink"
                            >
                              <Pencil className="h-3 w-3" />
                            </button>
                          </div>
                        )}
                      </td>
                      <td className="px-3.5 py-3 text-right">
                        <button
                          type="button"
                          onClick={() => void handleDeleteForecast(entry.id)}
                          title="Xóa bản ghi nhật ký"
                          className="rounded border border-hairline bg-canvas p-1.5 text-muted hover:border-bear/45 hover:text-bearBright"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
