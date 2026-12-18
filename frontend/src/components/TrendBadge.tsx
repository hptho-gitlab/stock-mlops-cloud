import { TrendingDown, TrendingUp } from 'lucide-react';
import type { TrendLabel } from '../types/api';
import { formatSignedPct } from '../lib/formatters';

interface TrendBadgeProps {
  trend: TrendLabel;
  pctChange?: number | null;
  compact?: boolean;
}

export function TrendBadge({ trend, pctChange, compact = false }: TrendBadgeProps) {
  const isUp = trend === 'Tăng';
  const Icon = isUp ? TrendingUp : TrendingDown;

  return (
    <span
      className={`inline-flex items-center gap-1 rounded border font-medium tabular-nums ${
        compact ? 'px-1.5 py-0.5 text-[11px]' : 'px-2 py-0.5 text-xs'
      } ${
        isUp
          ? 'border-bull/35 bg-bull/10 text-bullBright'
          : 'border-bear/35 bg-bear/10 text-bearBright'
      }`}
    >
      <Icon className={compact ? 'h-3 w-3' : 'h-3.5 w-3.5'} />
      <span>{trend}</span>
      {pctChange !== undefined && pctChange !== null && (
        <span className="opacity-90">({formatSignedPct(pctChange, 2)})</span>
      )}
    </span>
  );
}
