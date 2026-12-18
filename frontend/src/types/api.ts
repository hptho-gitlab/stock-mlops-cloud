/**
 * Exact TypeScript contract matching Stage 2 FastAPI Pydantic v2 schemas (`src/api/schemas.py`).
 */

export type UserRole = 'user' | 'admin';
export type TrendLabel = 'Tăng' | 'Giảm';
export type TimeframeCode = '60D' | '6M' | '1Y' | 'ALL';
export type EvaluationStatus = 'pending' | 'evaluated';
export type JobType = 'etl_daily' | 'batch_inference' | 'aiops_check' | 'aiops_simulate';
export type PipelineRunStatus = 'running' | 'success' | 'failed';

export interface UserProfile {
  id: number;
  email: string;
  full_name: string;
  role: UserRole;
  is_locked: boolean;
  created_at: string;
  last_login_at: string | null;
}

export interface AuthTokenResponse {
  access_token: string;
  token_type: string;
  expires_in: number;
  user: UserProfile;
}

export interface T1ModelForecastSummary {
  model_name: string;
  display_name: string;
  model_version: string;
  trade_date: string;
  target_date: string;
  horizon_step: number;
  predicted_close: number;
  expected_pct_change: number;
  trend_label: TrendLabel;
}

export interface MarketTickerItem {
  ticker: string;
  company_name: string;
  market: string;
  sector: string;
  currency: string;
  latest_trade_date: string | null;
  close: number | null;
  prev_close: number | null;
  daily_change: number | null;
  daily_change_pct: number | null;
  volume: number | null;
  t1_forecasts: Record<string, T1ModelForecastSummary>;
}

export interface MarketTickersResponse {
  count: number;
  tickers: MarketTickerItem[];
}

export interface OhlcvIndicatorCandle {
  trade_date: string;
  open: number;
  high: number;
  low: number;
  close: number;
  adj_close: number;
  volume: number;
  sma_20: number | null;
  ema_12: number | null;
  ema_26: number | null;
  rsi_14: number | null;
  macd: number | null;
  macd_signal: number | null;
  bb_upper: number | null;
  bb_lower: number | null;
  return_1d: number | null;
  return_5d: number | null;
  volume_change: number | null;
}

export interface MarketOhlcvResponse {
  ticker: string;
  company_name: string;
  market: string;
  sector: string;
  currency: string;
  timeframe: string;
  count: number;
  candles: OhlcvIndicatorCandle[];
}

export interface BacktestOverlayPoint {
  target_date: string;
  actual_close: number;
  xgboost_predicted_close: number | null;
  lstm_predicted_close: number | null;
  xgboost_abs_error: number | null;
  lstm_abs_error: number | null;
  xgboost_pct_error: number | null;
  lstm_pct_error: number | null;
}

export interface FutureHorizonForecastItem {
  id: number;
  ticker: string;
  model_name: string;
  display_name: string;
  model_version: string;
  trade_date: string;
  target_date: string;
  horizon_step: number;
  horizon_label: string;
  is_primary: boolean;
  is_recursive: boolean;
  uncertainty_note: string;
  reference_close: number | null;
  predicted_close: number;
  expected_pct_change: number;
  trend_label: TrendLabel;
}

export interface RecentPredictionLogItem {
  id: number;
  ticker: string;
  trade_date: string;
  target_date: string;
  horizon_step: number;
  model_name: string;
  display_name: string;
  model_version: string;
  predicted_close: number;
  expected_pct_change: number;
  trend_label: TrendLabel;
  actual_close: number | null;
  abs_error: number | null;
  pct_error: number | null;
  evaluation_status: EvaluationStatus;
  evaluation_status_label: string;
}

export interface LiveModelMetricSummary {
  model_name: string;
  display_name: string;
  rmse: number;
  mae: number;
  mape: number;
  directional_accuracy: number;
  reconciled_count: number;
}

export interface TickerForecastsResponse {
  ticker: string;
  company_name: string;
  market: string;
  sector: string;
  currency: string;
  model_version: string;
  latest_trade_date: string | null;
  latest_close: number | null;
  overlay_days: number;
  log_days: number;
  backtest_overlay: BacktestOverlayPoint[];
  future_forecasts: FutureHorizonForecastItem[];
  recent_log: RecentPredictionLogItem[];
  live_metrics: Record<string, LiveModelMetricSummary>;
}

export interface BenchmarkMetricRow {
  ticker: string;
  company_name: string;
  model_name: string;
  display_name: string;
  model_version: string;
  split_type: string;
  rmse: number;
  mae: number;
  mape: number;
  directional_accuracy: number;
  evaluated_at: string;
}

export interface CrossTickerModelSummary {
  model_name: string;
  display_name: string;
  tickers_evaluated: number;
  avg_rmse: number;
  avg_mae: number;
  avg_mape: number;
  avg_directional_accuracy: number;
  rmse_wins: number;
  mae_wins: number;
  directional_accuracy_wins: number;
}

export interface BenchmarksResponse {
  ticker: string;
  company_name: string;
  model_version: string;
  split_type: string;
  selected_ticker_metrics: BenchmarkMetricRow[];
  cross_ticker_summary: CrossTickerModelSummary[];
  all_tickers_metrics: BenchmarkMetricRow[];
}

export interface WatchlistItem extends MarketTickerItem {
  pinned_at: string;
}

export interface WatchlistResponse {
  count: number;
  items: WatchlistItem[];
}

export interface WatchlistMutationResponse {
  status: 'pinned' | 'unpinned';
  ticker: string;
  message: string;
}

export interface CreateSavedForecastRequest {
  prediction_id?: number;
  ticker?: string;
  trade_date?: string;
  target_date?: string;
  horizon_step?: number;
  model_name?: string;
  model_version?: string;
  predicted_close?: number;
  trend_label?: TrendLabel;
  expected_pct_change?: number;
  personal_note?: string | null;
}

export interface SavedForecastItem {
  id: number;
  user_id: number;
  ticker: string;
  company_name: string;
  trade_date: string;
  target_date: string;
  horizon_step: number;
  horizon_label: string;
  model_name: string;
  display_name: string;
  model_version: string;
  predicted_close: number;
  trend_label: TrendLabel;
  expected_pct_change: number;
  personal_note: string | null;
  actual_close: number | null;
  abs_error: number | null;
  pct_error: number | null;
  evaluation_status: EvaluationStatus;
  evaluation_status_label: string;
  created_at: string;
  reconciled_at: string | null;
}

export interface SavedForecastListResponse {
  count: number;
  items: SavedForecastItem[];
}

export interface AiopsTelemetryPoint {
  id: number;
  recorded_at: string;
  cpu_percent: number;
  ram_percent: number;
  disk_percent: number;
  db_active_connections: number;
  db_long_queries: number;
  db_locks: number;
  db_cache_hit_ratio: number | null;
  db_size_mb: number | null;
  anomaly_score: number;
  is_anomaly: boolean;
  diagnostic_summary: string | null;
  alert_sent: boolean;
}

export interface AiopsSummaryStats {
  system_status: string;
  total_samples: number;
  anomaly_count: number;
  anomaly_rate_pct: number;
  alerts_sent_count: number;
  anomalies_last_24h: number;
  avg_cpu_percent: number;
  avg_ram_percent: number;
  avg_disk_percent: number;
  max_anomaly_score: number;
}

export interface AdminAiopsResponse {
  latest: AiopsTelemetryPoint | null;
  summary: AiopsSummaryStats;
  time_series: AiopsTelemetryPoint[];
}

export interface AdminUsersListResponse {
  count: number;
  users: UserProfile[];
}

export interface LockUserResponse {
  message: string;
  user: UserProfile;
}

export interface PipelineRunItem {
  id: number;
  job_type: string;
  trigger_source: string;
  triggered_by_user_id: number | null;
  triggered_by_email: string | null;
  status: PipelineRunStatus;
  started_at: string;
  finished_at: string | null;
  duration_seconds: number | null;
  records_affected: number;
  summary_message: string | null;
}

export interface AdminOpsRunsResponse {
  count: number;
  active_jobs: string[];
  runs: PipelineRunItem[];
}

export interface OpsTriggerResponse {
  run_id: number;
  job_type: JobType;
  trigger_source: string;
  triggered_by_user_id: number;
  status: string;
  command: string;
  message: string;
  started_at: string;
}
