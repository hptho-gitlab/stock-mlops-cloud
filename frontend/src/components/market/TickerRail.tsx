import { Star } from 'lucide-react';
import type { MarketTickerItem } from '../../types/api';
import {
  formatMarketSectorCaption,
  formatPrice,
  formatSignedPct,
} from '../../lib/formatters';

interface TickerRailProps {
  tickers: MarketTickerItem[];
  selectedTicker: string;
  onSelectTicker: (ticker: string) => void;
  pinnedSet: Set<string>;
  isAuthenticated: boolean;
  onToggleWatchlist: (ticker: string) => void;
  busyTicker: string | null;
}

export function TickerRail({
  tickers,
  selectedTicker,
  onSelectTicker,
  pinnedSet,
  isAuthenticated,
  onToggleWatchlist,
  busyTicker,
}: TickerRailProps) {
  return (
    <aside className="w-full shrink-0 lg:w-64 xl:w-72">
      <div className="rounded-md border border-hairline bg-surface">
        <div className="flex items-center justify-between border-b border-hairline px-3.5 py-2.5">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-muted">
            Danh mục mã niêm yết
          </h2>
          <span className="rounded bg-canvas px-1.5 py-0.5 text-[11px] font-medium text-muted tabular-nums">
            {tickers.length} mã
          </span>
        </div>

        <div className="flex gap-2 overflow-x-auto p-2 lg:flex-col lg:gap-1 lg:overflow-visible">
          {tickers.map((item) => {
            const isSelected = item.ticker === selectedTicker;
            const isPinned = pinnedSet.has(item.ticker);
            const chg = item.daily_change_pct ?? 0;
            const isPositive = chg >= 0;

            return (
              <div
                key={item.ticker}
                className={`group relative flex min-w-[200px] items-center justify-between rounded border px-3 py-2.5 transition-colors lg:min-w-0 ${
                  isSelected
                    ? 'border-sky-500/45 bg-elevated'
                    : 'border-transparent bg-canvas/40 hover:border-hairline hover:bg-elevated/60'
                }`}
              >
                <button
                  type="button"
                  onClick={() => onSelectTicker(item.ticker)}
                  className="flex flex-1 items-center justify-between gap-2 text-left"
                >
                  <div className="min-w-0">
                    <div className="flex items-center gap-1.5">
                      <span className="text-sm font-semibold tracking-tight text-ink">
                        {item.ticker}
                      </span>
                      <span className="truncate text-[11px] text-muted">
                        {item.company_name}
                      </span>
                    </div>
                    <div className="mt-0.5 text-[11px] text-muted">
                      {formatMarketSectorCaption(item.market, item.sector)}
                    </div>
                  </div>

                  <div className="shrink-0 text-right tabular-nums">
                    <div className="text-xs font-semibold text-ink">
                      {item.close !== null
                        ? formatPrice(item.close, item.currency)
                        : '0,00'}
                    </div>
                    <div
                      className={`mt-0.5 text-[11px] font-medium ${
                        isPositive ? 'text-bullBright' : 'text-bearBright'
                      }`}
                    >
                      {formatSignedPct(item.daily_change_pct, 2)}
                    </div>
                  </div>
                </button>

                {isAuthenticated && (
                  <button
                    type="button"
                    disabled={busyTicker === item.ticker}
                    onClick={(e) => {
                      e.stopPropagation();
                      onToggleWatchlist(item.ticker);
                    }}
                    title={
                      isPinned
                        ? `Bỏ theo dõi ${item.ticker}`
                        : `Thêm ${item.ticker} vào danh mục theo dõi`
                    }
                    className={`ml-2 rounded p-1 transition-colors ${
                      isPinned
                        ? 'text-amber-400 hover:bg-canvas'
                        : 'text-muted/60 hover:bg-canvas hover:text-ink'
                    }`}
                  >
                    <Star
                      className="h-3.5 w-3.5"
                      fill={isPinned ? 'currentColor' : 'none'}
                    />
                  </button>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </aside>
  );
}
