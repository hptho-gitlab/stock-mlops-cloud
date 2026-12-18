import type {
  AiopsTelemetryPoint,
  EvaluationStatus,
  PipelineRunItem,
  PipelineRunStatus,
  UserRole,
} from '../types/api';

const MARKET_NAMES: Record<string, string> = {
  US: 'Mỹ',
  VN: 'Việt Nam',
};

const SECTOR_NAMES: Record<string, string> = {
  TECHNOLOGY: 'Công nghệ',
  FINANCE: 'Tài chính',
  FINANCIALS: 'Tài chính',
  HEALTHCARE: 'Y tế',
  CONSUMER: 'Tiêu dùng',
  ENERGY: 'Năng lượng',
  INDUSTRIALS: 'Công nghiệp',
};

export function formatMarketLabel(market: string | null | undefined): string {
  if (!market) return 'Quốc tế';
  const key = market.trim().toUpperCase();
  return MARKET_NAMES[key] ?? market;
}

export function formatSectorLabel(sector: string | null | undefined): string {
  if (!sector) return 'Đa ngành';
  const key = sector.trim().toUpperCase();
  return SECTOR_NAMES[key] ?? sector;
}

export function formatMarketSectorCaption(
  market: string | null | undefined,
  sector: string | null | undefined,
): string {
  return `${formatMarketLabel(market)} · ${formatSectorLabel(sector)}`;
}

export function formatPrice(
  value: number | null | undefined,
  currency = 'USD',
  decimals = 2,
): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return '0,00';
  }
  const formatted = new Intl.NumberFormat('vi-VN', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(value);
  if (currency.toUpperCase() === 'USD') {
    return `$${formatted}`;
  }
  if (currency.toUpperCase() === 'VND') {
    return `${formatted} ₫`;
  }
  return `${formatted} ${currency}`;
}

export function formatNumber(
  value: number | null | undefined,
  decimals = 2,
): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return '0';
  }
  return new Intl.NumberFormat('vi-VN', {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  }).format(value);
}

export function formatSignedPct(
  value: number | null | undefined,
  decimals = 2,
): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return '0,00%';
  }
  const sign = value > 0 ? '+' : '';
  return `${sign}${formatNumber(value, decimals)}%`;
}

export function formatPct(
  value: number | null | undefined,
  decimals = 2,
): string {
  if (value === null || value === undefined || Number.isNaN(value)) {
    return '0,00%';
  }
  return `${formatNumber(value, decimals)}%`;
}

export function formatCompactVolume(volume: number | null | undefined): string {
  if (volume === null || volume === undefined || Number.isNaN(volume)) {
    return '0';
  }
  if (volume >= 1_000_000_000) {
    return `${formatNumber(volume / 1_000_000_000, 2)} tỷ`;
  }
  if (volume >= 1_000_000) {
    return `${formatNumber(volume / 1_000_000, 2)} tr`;
  }
  if (volume >= 1_000) {
    return `${formatNumber(volume / 1_000, 1)} N`;
  }
  return new Intl.NumberFormat('vi-VN').format(volume);
}

export function formatDateVi(isoDate: string | null | undefined): string {
  if (!isoDate) return 'Chưa ghi nhận';
  const datePart = isoDate.slice(0, 10);
  const parts = datePart.split('-');
  if (parts.length === 3) {
    return `${parts[2]}/${parts[1]}/${parts[0]}`;
  }
  return isoDate;
}

export function formatShortDateVi(isoDate: string | null | undefined): string {
  if (!isoDate) return '';
  const datePart = isoDate.slice(0, 10);
  const parts = datePart.split('-');
  if (parts.length === 3) {
    return `${parts[2]}/${parts[1]}`;
  }
  return isoDate;
}

export function formatDateTimeVi(isoDateTime: string | null | undefined): string {
  if (!isoDateTime) return 'Chưa ghi nhận';
  const normalized = isoDateTime.endsWith('Z') || isoDateTime.includes('+')
    ? isoDateTime
    : `${isoDateTime}Z`;
  const parsed = new Date(normalized);
  if (Number.isNaN(parsed.getTime())) {
    return formatDateVi(isoDateTime);
  }
  return new Intl.DateTimeFormat('vi-VN', {
    day: '2-digit',
    month: '2-digit',
    year: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
    hour12: false,
  }).format(parsed);
}

export function formatTimeShortVi(isoDateTime: string | null | undefined): string {
  if (!isoDateTime) return '';
  const normalized = isoDateTime.endsWith('Z') || isoDateTime.includes('+')
    ? isoDateTime
    : `${isoDateTime}Z`;
  const parsed = new Date(normalized);
  if (Number.isNaN(parsed.getTime())) return '';
  return new Intl.DateTimeFormat('vi-VN', {
    day: '2-digit',
    month: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    hour12: false,
  }).format(parsed);
}

export function formatRoleLabel(role: UserRole): string {
  return role === 'admin' ? 'Quản trị viên' : 'Người dùng';
}

export function formatEvaluationStatusLabel(status: EvaluationStatus): string {
  return status === 'evaluated' ? 'Đã đối chiếu' : 'Chờ chốt phiên';
}

export function describeRsiRegime(rsi: number | null | undefined): {
  label: string;
  tone: 'bull' | 'bear' | 'neutral';
  detail: string;
} {
  if (rsi === null || rsi === undefined || Number.isNaN(rsi)) {
    return {
      label: 'Đang tính toán',
      tone: 'neutral',
      detail: 'Chưa đủ chuỗi phiên',
    };
  }
  if (rsi >= 70) {
    return {
      label: 'Vùng quá mua',
      tone: 'bear',
      detail: 'RSI >= 70 · Áp lực điều chỉnh',
    };
  }
  if (rsi <= 30) {
    return {
      label: 'Vùng quá bán',
      tone: 'bull',
      detail: 'RSI <= 30 · Tín hiệu hồi phục',
    };
  }
  if (rsi >= 55) {
    return {
      label: 'Động lượng tích cực',
      tone: 'bull',
      detail: 'Xu hướng mua chiếm ưu thế',
    };
  }
  if (rsi <= 45) {
    return {
      label: 'Động lượng suy yếu',
      tone: 'bear',
      detail: 'Áp lực bán ngắn hạn',
    };
  }
  return {
    label: 'Trạng thái cân bằng',
    tone: 'neutral',
    detail: 'Biên độ trung tính 45 – 55',
  };
}

export function formatJobTypeLabel(jobType: string): string {
  switch (jobType) {
    case 'etl_daily':
      return 'Đồng bộ dữ liệu ngày (ETL)';
    case 'batch_inference':
      return 'Chạy dự báo AI đa bước';
    case 'aiops_check':
      return 'Kiểm tra sức khỏe AIOps';
    case 'aiops_simulate':
      return 'Giả lập bất thường AIOps';
    default:
      return 'Tác vụ hệ thống';
  }
}

export function formatTriggerSourceLabel(source: string): string {
  switch (source) {
    case 'admin_manual':
    case 'admin_api':
      return 'Quản trị viên kích hoạt';
    case 'cron':
    case 'crontab':
      return 'Lịch tự động (Crontab)';
    case 'airflow':
      return 'Điều phối tự động (Airflow)';
    case 'cli':
      return 'Dòng lệnh máy chủ';
    default:
      return 'Hệ thống nội bộ';
  }
}

export function formatPipelineStatusLabel(status: PipelineRunStatus): string {
  switch (status) {
    case 'running':
      return 'Đang chạy';
    case 'success':
      return 'Hoàn tất';
    case 'failed':
      return 'Thất bại';
    default:
      return 'Không xác định';
  }
}

export function localizePipelineSummary(run: PipelineRunItem): string {
  const raw = (run.summary_message ?? '').trim();
  if (run.status === 'running') {
    return 'Tiến trình đang thực thi ngầm trên máy chủ...';
  }
  if (run.status === 'failed') {
    return 'Tiến trình dừng do lỗi kỹ thuật. Vui lòng kiểm tra nhật ký máy chủ.';
  }
  if (run.job_type === 'etl_daily') {
    return `Đồng bộ dữ liệu giá và làm mới chỉ báo kỹ thuật thành công (${run.records_affected} bản ghi).`;
  }
  if (run.job_type === 'batch_inference') {
    return `Hoàn tất đối soát thực tế và sinh dự báo đa bước T+1 đến T+5 (${run.records_affected} bản ghi).`;
  }
  if (run.job_type === 'aiops_simulate') {
    return 'Đã ghi nhận mẫu giả lập bất thường Isolation Forest và kích hoạt luồng cảnh báo.';
  }
  if (run.job_type === 'aiops_check') {
    return 'Đã thu thập thông số tài nguyên máy chủ và chấm điểm Isolation Forest định kỳ.';
  }
  if (!raw) {
    return `Hoàn tất xử lý (${run.records_affected} bản ghi).`;
  }
  return `Hoàn tất xử lý (${run.records_affected} bản ghi).`;
}

export function localizeDiagnosticSummary(point: AiopsTelemetryPoint): string {
  const raw = point.diagnostic_summary ?? '';
  const isSim = raw.includes('[SIMULATED]');
  const isBaseline = raw.includes('[BASELINE]');

  if (point.is_anomaly) {
    const reasons: string[] = [];
    if (point.cpu_percent >= 80) {
      reasons.push(`CPU tăng cao (${formatNumber(point.cpu_percent, 1)}%)`);
    }
    if (point.ram_percent >= 80) {
      reasons.push(`RAM vượt ngưỡng (${formatNumber(point.ram_percent, 1)}%)`);
    }
    if (point.disk_percent >= 85) {
      reasons.push(`Ổ cứng đầy (${formatNumber(point.disk_percent, 1)}%)`);
    }
    if (point.db_active_connections >= 40) {
      reasons.push(`Đột biến kết nối CSDL (${point.db_active_connections})`);
    }
    if (point.db_long_queries >= 2) {
      reasons.push(`Truy vấn kéo dài (${point.db_long_queries})`);
    }
    if (point.db_locks >= 2) {
      reasons.push(`Khóa chờ CSDL (${point.db_locks})`);
    }
    const detail =
      reasons.length > 0
        ? reasons.join(', ')
        : 'Độ lệch đa biến vượt biên chuẩn Isolation Forest';
    return isSim ? `[Giả lập] Phát hiện bất thường: ${detail}.` : `Cảnh báo bất thường: ${detail}.`;
  }

  const prefix = isBaseline ? '[Mẫu chuẩn] ' : '';
  return `${prefix}Hệ thống ổn định — tải CPU ${formatNumber(point.cpu_percent, 1)}%, RAM ${formatNumber(point.ram_percent, 1)}%, ${point.db_active_connections} kết nối CSDL.`;
}
