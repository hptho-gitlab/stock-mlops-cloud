import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Database,
  HardDrive,
  Lock,
  Play,
  RefreshCw,
  Server,
  ShieldAlert,
  Unlock,
  Users,
  Workflow,
} from 'lucide-react';
import { Link, Navigate } from 'react-router-dom';
import {
  Area,
  AreaChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import axios from 'axios';
import { useAuth } from '../context/AuthContext';
import { api, extractApiError } from '../lib/apiClient';
import {
  formatDateTimeVi,
  formatJobTypeLabel,
  formatNumber,
  formatPct,
  formatPipelineStatusLabel,
  formatRoleLabel,
  formatTimeShortVi,
  formatTriggerSourceLabel,
  localizeDiagnosticSummary,
  localizePipelineSummary,
} from '../lib/formatters';
import type {
  AdminAiopsResponse,
  AdminOpsRunsResponse,
  JobType,
  UserProfile,
} from '../types/api';

type AdminTab = 'aiops' | 'users' | 'mlops';

const MLOPS_ACTIONS: Array<{
  jobType: JobType;
  title: string;
  subtitle: string;
  tone: 'default' | 'warn';
}> = [
  {
    jobType: 'etl_daily',
    title: 'Đồng bộ dữ liệu ngày (ETL)',
    subtitle: 'Trích xuất giá đóng cửa mới nhất và cập nhật chuỗi 100 phiên chỉ báo kỹ thuật.',
    tone: 'default',
  },
  {
    jobType: 'batch_inference',
    title: 'Chạy dự báo AI',
    subtitle: 'Đối soát giá thực tế và sinh dự báo đa bước T+1 đến T+5 bằng ONNX Runtime & Joblib.',
    tone: 'default',
  },
  {
    jobType: 'aiops_check',
    title: 'Kiểm tra AIOps ngay',
    subtitle: 'Thu thập tức thời thông số máy chủ & PostgreSQL, chấm điểm mô hình Isolation Forest.',
    tone: 'default',
  },
  {
    jobType: 'aiops_simulate',
    title: 'Giả lập bất thường AIOps',
    subtitle: 'Mô phỏng đột biến tải tài nguyên để kiểm định quy trình phát hiện & cảnh báo Telegram.',
    tone: 'warn',
  },
];

export function AdminConsolePage() {
  const { user, loading: authLoading } = useAuth();

  const [activeTab, setActiveTab] = useState<AdminTab>('aiops');
  const [aiops, setAiops] = useState<AdminAiopsResponse | null>(null);
  const [users, setUsers] = useState<UserProfile[]>([]);
  const [opsRuns, setOpsRuns] = useState<AdminOpsRunsResponse | null>(null);

  const [loading, setLoading] = useState<boolean>(true);
  const [triggeringJob, setTriggeringJob] = useState<JobType | null>(null);
  const [lockingUserId, setLockingUserId] = useState<number | null>(null);
  const [feedback, setFeedback] = useState<{
    tone: 'ok' | 'conflict' | 'err';
    text: string;
  } | null>(null);

  const loadAllAdminData = useCallback(async () => {
    if (!user || user.role !== 'admin') return;
    setLoading(true);
    try {
      const [aiopsRes, usersRes, runsRes] = await Promise.all([
        api.getAdminAiops(100),
        api.getAdminUsers(),
        api.getOpsRuns(50),
      ]);
      setAiops(aiopsRes);
      setUsers(usersRes.users);
      setOpsRuns(runsRes);
    } catch (err) {
      setFeedback({
        tone: 'err',
        text: extractApiError(err, 'Không thể tải dữ liệu trung tâm quản trị.'),
      });
    } finally {
      setLoading(false);
    }
  }, [user]);

  useEffect(() => {
    if (user?.role === 'admin') {
      void loadAllAdminData();
    }
  }, [user, loadAllAdminData]);

  // Auto-poll pipeline runs & AIOps telemetry while background jobs are running
  useEffect(() => {
    if (user?.role !== 'admin' || !opsRuns) return;
    const hasRunning =
      opsRuns.active_jobs.length > 0 ||
      opsRuns.runs.some((r) => r.status === 'running');
    if (!hasRunning) return;

    const timer = window.setInterval(() => {
      Promise.all([api.getOpsRuns(50), api.getAdminAiops(100)])
        .then(([runsRes, aiopsRes]) => {
          setOpsRuns(runsRes);
          setAiops(aiopsRes);
        })
        .catch(() => {
          // Silent background poll
        });
    }, 2500);

    return () => window.clearInterval(timer);
  }, [user, opsRuns]);

  useEffect(() => {
    if (!feedback) return;
    const id = window.setTimeout(() => setFeedback(null), 6000);
    return () => window.clearTimeout(id);
  }, [feedback]);

  const telemetryChartData = useMemo(() => {
    if (!aiops) return [];
    return aiops.time_series.map((pt) => ({
      id: pt.id,
      recordedAt: pt.recorded_at,
      timeLabel: formatTimeShortVi(pt.recorded_at),
      cpu: pt.cpu_percent,
      ram: pt.ram_percent,
      disk: pt.disk_percent,
      score: Number(pt.anomaly_score.toFixed(4)),
    }));
  }, [aiops]);

  const telemetryTableRows = useMemo(() => {
    if (!aiops) return [];
    return [...aiops.time_series].reverse();
  }, [aiops]);

  if (authLoading) {
    return (
      <div className="mx-auto max-w-[1600px] px-6 py-12 text-center text-xs text-muted">
        Đang kiểm tra phân quyền quản trị...
      </div>
    );
  }

  if (!user) {
    return <Navigate to="/login" replace />;
  }

  // Strict UI 403 panel for non-admin standard users (server-side /api/admin/* also enforces 403)
  if (user.role !== 'admin') {
    return (
      <div className="mx-auto flex min-h-[calc(100vh-8rem)] max-w-lg items-center justify-center px-4 py-12">
        <div className="w-full rounded-md border border-bear/40 bg-surface p-6 text-center">
          <div className="mx-auto flex h-11 w-11 items-center justify-center rounded-full border border-bear/40 bg-bear/10 text-bearBright">
            <ShieldAlert className="h-5 w-5" />
          </div>
          <h1 className="mt-4 text-base font-semibold text-ink">
            403 — Không có quyền truy cập
          </h1>
          <p className="mt-2 text-xs leading-relaxed text-muted">
            Khu vực Giám sát hạ tầng AIOps, Quản lý người dùng và Vận hành MLOps được
            cô lập nghiêm ngặt và chỉ dành cho tài khoản Quản trị viên hệ thống.
          </p>
          <div className="mt-5 flex items-center justify-center gap-3">
            <Link
              to="/"
              className="rounded border border-hairline bg-elevated px-4 py-2 text-xs font-medium text-ink hover:bg-canvas"
            >
              Quay về trang Thị trường
            </Link>
            <Link
              to="/workspace"
              className="rounded border border-sky-500/40 bg-sky-500/15 px-4 py-2 text-xs font-medium text-sky-200 hover:bg-sky-500/25"
            >
              Mở Danh mục cá nhân
            </Link>
          </div>
        </div>
      </div>
    );
  }

  const handleToggleLock = async (target: UserProfile) => {
    setLockingUserId(target.id);
    try {
      const res = await api.toggleUserLock(target.id, !target.is_locked);
      setUsers((prev) =>
        prev.map((u) => (u.id === target.id ? res.user : u)),
      );
      setFeedback({ tone: 'ok', text: res.message });
    } catch (err) {
      setFeedback({
        tone: 'err',
        text: extractApiError(err, 'Không thể thay đổi trạng thái khóa tài khoản.'),
      });
    } finally {
      setLockingUserId(null);
    }
  };

  const handleTriggerJob = async (jobType: JobType) => {
    setTriggeringJob(jobType);
    try {
      const res = await api.triggerOpsJob(jobType);
      setFeedback({
        tone: 'ok',
        text: `Đã kích hoạt tiến trình "${formatJobTypeLabel(res.job_type)}" chạy ngầm thành công (Phiên #${res.run_id}).`,
      });
      const runsRes = await api.getOpsRuns(50);
      setOpsRuns(runsRes);
    } catch (err) {
      if (axios.isAxiosError(err) && err.response?.status === 409) {
        setFeedback({
          tone: 'conflict',
          text: extractApiError(
            err,
            'Tiến trình cùng loại đang chạy ngầm. Vui lòng đợi tiến trình hiện tại hoàn tất trước khi kích hoạt lại.',
          ),
        });
      } else {
        setFeedback({
          tone: 'err',
          text: extractApiError(err, 'Không thể kích hoạt tác vụ vận hành.'),
        });
      }
    } finally {
      setTriggeringJob(null);
    }
  };

  const latest = aiops?.latest ?? null;
  const summary = aiops?.summary ?? null;

  return (
    <div className="mx-auto max-w-[1600px] space-y-5 px-4 py-6 sm:px-6">
      {/* Top Admin Header */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-md border border-hairline bg-surface px-5 py-4">
        <div>
          <div className="flex items-center gap-2">
            <h1 className="text-base font-semibold text-ink">
              Trung tâm Quản trị Hệ thống, AIOps &amp; Vận hành MLOps
            </h1>
            {summary && (
              <span
                className={`rounded border px-2 py-0.5 text-[11px] font-medium ${
                  latest?.is_anomaly
                    ? 'border-bear/40 bg-bear/10 text-bearBright'
                    : 'border-bull/35 bg-bull/10 text-bullBright'
                }`}
              >
                {summary.system_status}
              </span>
            )}
          </div>
          <p className="mt-0.5 text-xs text-muted">
            Phân vùng bảo mật dành riêng cho Quản trị viên · Giám sát tài nguyên nội bộ bằng
            Isolation Forest &amp; điều phối tác vụ nền phân tách quyền CSDL
          </p>
        </div>

        <button
          type="button"
          onClick={() => void loadAllAdminData()}
          className="inline-flex items-center gap-1.5 rounded border border-hairline bg-canvas px-3 py-1.5 text-xs font-medium text-muted hover:text-ink"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          <span>Làm mới toàn bộ</span>
        </button>
      </div>

      {/* Feedback Banner (Success / 409 Conflict / Error) */}
      {feedback && (
        <div
          className={`flex items-center justify-between rounded border px-4 py-2.5 text-xs ${
            feedback.tone === 'ok'
              ? 'border-bull/40 bg-bull/10 text-bullBright'
              : feedback.tone === 'conflict'
                ? 'border-amber-500/45 bg-amber-500/10 text-amber-200'
                : 'border-bear/40 bg-bear/10 text-bearBright'
          }`}
        >
          <div className="flex items-center gap-2">
            {feedback.tone === 'ok' ? (
              <CheckCircle2 className="h-4 w-4 shrink-0" />
            ) : (
              <AlertTriangle className="h-4 w-4 shrink-0" />
            )}
            <span>{feedback.text}</span>
          </div>
          <button
            type="button"
            onClick={() => setFeedback(null)}
            className="ml-4 text-muted hover:text-ink"
          >
            Đóng
          </button>
        </div>
      )}

      {/* 3 Internal Admin Tabs */}
      <div className="flex flex-wrap items-center gap-1.5 border-b border-hairline pb-2">
        <button
          type="button"
          onClick={() => setActiveTab('aiops')}
          className={`inline-flex items-center gap-1.5 rounded px-3.5 py-2 text-xs font-medium transition-colors ${
            activeTab === 'aiops'
              ? 'border border-hairline bg-elevated text-ink'
              : 'text-muted hover:bg-surface hover:text-ink'
          }`}
        >
          <Server className="h-3.5 w-3.5 text-sky-400" />
          <span>Giám sát hạ tầng &amp; AIOps</span>
        </button>

        <button
          type="button"
          onClick={() => setActiveTab('users')}
          className={`inline-flex items-center gap-1.5 rounded px-3.5 py-2 text-xs font-medium transition-colors ${
            activeTab === 'users'
              ? 'border border-hairline bg-elevated text-ink'
              : 'text-muted hover:bg-surface hover:text-ink'
          }`}
        >
          <Users className="h-3.5 w-3.5 text-bullBright" />
          <span>Quản lý người dùng ({users.length})</span>
        </button>

        <button
          type="button"
          onClick={() => setActiveTab('mlops')}
          className={`inline-flex items-center gap-1.5 rounded px-3.5 py-2 text-xs font-medium transition-colors ${
            activeTab === 'mlops'
              ? 'border border-hairline bg-elevated text-ink'
              : 'text-muted hover:bg-surface hover:text-ink'
          }`}
        >
          <Workflow className="h-3.5 w-3.5 text-amber-400" />
          <span>Vận hành MLOps</span>
          {(opsRuns?.active_jobs.length ?? 0) > 0 && (
            <span className="ml-1 rounded bg-amber-500/20 px-1.5 py-0.5 text-[10px] text-amber-300 tabular-nums">
              {opsRuns!.active_jobs.length} đang chạy
            </span>
          )}
        </button>
      </div>

      {/* TAB 1: Infrastructure & AIOps Monitor */}
      {activeTab === 'aiops' && (
        <div className="space-y-4">
          {/* 6 Grafana-Style Telemetry KPI Cards */}
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 xl:grid-cols-6">
            <div className="rounded-md border border-hairline bg-surface p-3.5 tabular-nums">
              <div className="flex items-center justify-between text-[11px] text-muted">
                <span>CPU hiện tại</span>
                <Cpu className="h-3.5 w-3.5 text-sky-400" />
              </div>
              <div className="mt-2 text-xl font-semibold text-ink">
                {formatPct(latest?.cpu_percent ?? 0, 1)}
              </div>
              <div className="mt-1 text-[11px] text-muted">
                TB: {formatPct(summary?.avg_cpu_percent ?? 0, 1)}
              </div>
            </div>

            <div className="rounded-md border border-hairline bg-surface p-3.5 tabular-nums">
              <div className="flex items-center justify-between text-[11px] text-muted">
                <span>Bộ nhớ RAM</span>
                <Activity className="h-3.5 w-3.5 text-amber-400" />
              </div>
              <div className="mt-2 text-xl font-semibold text-ink">
                {formatPct(latest?.ram_percent ?? 0, 1)}
              </div>
              <div className="mt-1 text-[11px] text-muted">
                TB: {formatPct(summary?.avg_ram_percent ?? 0, 1)}
              </div>
            </div>

            <div className="rounded-md border border-hairline bg-surface p-3.5 tabular-nums">
              <div className="flex items-center justify-between text-[11px] text-muted">
                <span>Ổ cứng lưu trữ</span>
                <HardDrive className="h-3.5 w-3.5 text-slate-300" />
              </div>
              <div className="mt-2 text-xl font-semibold text-ink">
                {formatPct(latest?.disk_percent ?? 0, 1)}
              </div>
              <div className="mt-1 text-[11px] text-muted">
                Dung lượng CSDL: {formatNumber(latest?.db_size_mb ?? 0, 1)} MB
              </div>
            </div>

            <div className="rounded-md border border-hairline bg-surface p-3.5 tabular-nums">
              <div className="flex items-center justify-between text-[11px] text-muted">
                <span>Kết nối CSDL</span>
                <Database className="h-3.5 w-3.5 text-bullBright" />
              </div>
              <div className="mt-2 text-xl font-semibold text-ink">
                {latest?.db_active_connections ?? 0}
              </div>
              <div className="mt-1 text-[11px] text-muted">
                Chậm: {latest?.db_long_queries ?? 0} · Khóa chờ: {latest?.db_locks ?? 0}
              </div>
            </div>

            <div className="rounded-md border border-hairline bg-surface p-3.5 tabular-nums">
              <div className="flex items-center justify-between text-[11px] text-muted">
                <span>Tỷ lệ trúng bộ nhớ đệm</span>
                <CheckCircle2 className="h-3.5 w-3.5 text-bullBright" />
              </div>
              <div className="mt-2 text-xl font-semibold text-ink">
                {formatPct(latest?.db_cache_hit_ratio ?? 100, 2)}
              </div>
              <div className="mt-1 text-[11px] text-muted">
                Hiệu suất đọc PostgreSQL
              </div>
            </div>

            <div className="rounded-md border border-hairline bg-surface p-3.5 tabular-nums">
              <div className="flex items-center justify-between text-[11px] text-muted">
                <span>Số cảnh báo bất thường</span>
                <AlertTriangle className="h-3.5 w-3.5 text-bearBright" />
              </div>
              <div className="mt-2 text-xl font-semibold text-ink">
                {summary?.anomaly_count ?? 0}{' '}
                <span className="text-xs font-normal text-muted">
                  / {summary?.total_samples ?? 0} mẫu
                </span>
              </div>
              <div className="mt-1 text-[11px] text-muted">
                24h qua: {summary?.anomalies_last_24h ?? 0} · Đã gửi Telegram:{' '}
                {summary?.alerts_sent_count ?? 0}
              </div>
            </div>
          </div>

          {/* 2 Recharts Time-Series Panels */}
          <div className="grid grid-cols-1 gap-4 xl:grid-cols-2">
            {/* Host Utilization Series */}
            <section className="rounded-md border border-hairline bg-surface p-4">
              <div className="mb-3">
                <h3 className="text-xs font-semibold text-ink">
                  Chuỗi thời gian tải tài nguyên máy chủ (CPU / RAM / Ổ cứng %)
                </h3>
                <p className="text-[11px] text-muted">
                  Thu thập định kỳ từ cảm biến nội bộ máy chủ (không truyền dữ liệu ra bên ngoài)
                </p>
              </div>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart
                    data={telemetryChartData}
                    margin={{ top: 8, right: 12, left: -12, bottom: 0 }}
                  >
                    <CartesianGrid stroke="#1c2431" strokeDasharray="3 3" />
                    <XAxis
                      dataKey="timeLabel"
                      stroke="#8b949e"
                      tick={{ fontSize: 11 }}
                      minTickGap={26}
                    />
                    <YAxis domain={[0, 100]} stroke="#8b949e" tick={{ fontSize: 11 }} />
                    <Tooltip
                      contentStyle={{
                        backgroundColor: '#121720',
                        borderColor: '#1c2431',
                        fontSize: '12px',
                        color: '#e6edf3',
                      }}
                      labelFormatter={(_, payload) =>
                        payload?.[0]?.payload?.recordedAt
                          ? `Thời điểm: ${formatDateTimeVi(payload[0].payload.recordedAt)}`
                          : ''
                      }
                      formatter={(val: number, name: string) => {
                        const map: Record<string, string> = {
                          cpu: 'Tải CPU',
                          ram: 'Bộ nhớ RAM',
                          disk: 'Dung lượng ổ cứng',
                        };
                        return [`${formatNumber(val, 1)}%`, map[name] ?? name];
                      }}
                    />
                    <Legend
                      wrapperStyle={{ fontSize: '12px' }}
                      formatter={(val) =>
                        val === 'cpu' ? 'CPU (%)' : val === 'ram' ? 'RAM (%)' : 'Ổ cứng (%)'
                      }
                    />
                    <Line
                      type="monotone"
                      dataKey="cpu"
                      stroke="#60a5fa"
                      strokeWidth={1.8}
                      dot={false}
                      isAnimationActive={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="ram"
                      stroke="#d97706"
                      strokeWidth={1.8}
                      dot={false}
                      isAnimationActive={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="disk"
                      stroke="#94a3b8"
                      strokeWidth={1.4}
                      dot={false}
                      isAnimationActive={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </section>

            {/* Isolation Forest Anomaly Score Series */}
            <section className="rounded-md border border-hairline bg-surface p-4">
              <div className="mb-3 flex items-center justify-between">
                <div>
                  <h3 className="text-xs font-semibold text-ink">
                    Điểm bất thường Isolation Forest theo thời gian
                  </h3>
                  <p className="text-[11px] text-muted">
                    Ngưỡng quyết định = 0,00 (Giá trị &gt; 0 kích hoạt cờ cảnh báo bất thường)
                  </p>
                </div>
                <span className="rounded border border-hairline bg-canvas px-2 py-0.5 text-[11px] text-muted tabular-nums">
                  Đỉnh điểm: {formatNumber(summary?.max_anomaly_score ?? 0, 3)}
                </span>
              </div>
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <AreaChart
                    data={telemetryChartData}
                    margin={{ top: 8, right: 12, left: -12, bottom: 0 }}
                  >
                    <CartesianGrid stroke="#1c2431" strokeDasharray="3 3" />
                    <XAxis
                      dataKey="timeLabel"
                      stroke="#8b949e"
                      tick={{ fontSize: 11 }}
                      minTickGap={26}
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
                        payload?.[0]?.payload?.recordedAt
                          ? `Thời điểm: ${formatDateTimeVi(payload[0].payload.recordedAt)}`
                          : ''
                      }
                      formatter={(val: number) => [
                        formatNumber(val, 4),
                        'Điểm bất thường Isolation Forest',
                      ]}
                    />
                    <ReferenceLine
                      y={0}
                      stroke="#dc2626"
                      strokeDasharray="4 4"
                    />
                    <Area
                      type="monotone"
                      dataKey="score"
                      stroke="#d97706"
                      fill="#d97706"
                      fillOpacity={0.14}
                      strokeWidth={1.8}
                      isAnimationActive={false}
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </section>
          </div>

          {/* Telemetry History Table */}
          <section className="rounded-md border border-hairline bg-surface">
            <div className="border-b border-hairline px-4 py-3">
              <h3 className="text-xs font-semibold text-ink">
                Nhật ký đo lường hạ tầng &amp; Chẩn đoán AIOps gần nhất
              </h3>
            </div>
            <div className="max-h-[380px] overflow-x-auto">
              <table className="w-full min-w-[940px] border-collapse text-left text-xs">
                <thead className="sticky top-0 border-b border-hairline bg-elevated text-[11px] font-medium text-muted">
                  <tr>
                    <th className="px-3.5 py-2.5">Thời điểm ghi nhận</th>
                    <th className="px-3.5 py-2.5 text-right">CPU</th>
                    <th className="px-3.5 py-2.5 text-right">RAM</th>
                    <th className="px-3.5 py-2.5 text-right">Ổ cứng</th>
                    <th className="px-3.5 py-2.5 text-right">Kết nối đang hoạt động</th>
                    <th className="px-3.5 py-2.5 text-right">Điểm bất thường</th>
                    <th className="px-3.5 py-2.5">Trạng thái bất thường</th>
                    <th className="px-3.5 py-2.5">Cảnh báo Telegram</th>
                    <th className="px-3.5 py-2.5">Chẩn đoán hệ thống</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-hairline tabular-nums">
                  {telemetryTableRows.map((pt) => (
                    <tr
                      key={pt.id}
                      className={
                        pt.is_anomaly ? 'bg-bear/5 hover:bg-bear/10' : 'hover:bg-canvas/45'
                      }
                    >
                      <td className="px-3.5 py-2.5 text-muted">
                        {formatDateTimeVi(pt.recorded_at)}
                      </td>
                      <td className="px-3.5 py-2.5 text-right text-ink">
                        {formatPct(pt.cpu_percent, 1)}
                      </td>
                      <td className="px-3.5 py-2.5 text-right text-ink">
                        {formatPct(pt.ram_percent, 1)}
                      </td>
                      <td className="px-3.5 py-2.5 text-right text-ink">
                        {formatPct(pt.disk_percent, 1)}
                      </td>
                      <td className="px-3.5 py-2.5 text-right text-ink">
                        {pt.db_active_connections}
                      </td>
                      <td
                        className={`px-3.5 py-2.5 text-right font-semibold ${
                          pt.is_anomaly ? 'text-bearBright' : 'text-ink'
                        }`}
                      >
                        {formatNumber(pt.anomaly_score, 4)}
                      </td>
                      <td className="px-3.5 py-2.5">
                        {pt.is_anomaly ? (
                          <span className="rounded border border-bear/40 bg-bear/10 px-2 py-0.5 text-[11px] font-medium text-bearBright">
                            Bất thường
                          </span>
                        ) : (
                          <span className="rounded border border-bull/35 bg-bull/10 px-2 py-0.5 text-[11px] font-medium text-bullBright">
                            Bình thường
                          </span>
                        )}
                      </td>
                      <td className="px-3.5 py-2.5 text-muted">
                        {pt.alert_sent ? 'Đã gửi thông báo' : 'Không kích hoạt'}
                      </td>
                      <td className="max-w-md px-3.5 py-2.5 font-sans text-ink/90">
                        {localizeDiagnosticSummary(pt)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}

      {/* TAB 2: User Management */}
      {activeTab === 'users' && (
        <section className="rounded-md border border-hairline bg-surface">
          <div className="border-b border-hairline px-4 py-3.5">
            <h2 className="text-sm font-semibold text-ink">
              Danh sách tài khoản người dùng ({users.length})
            </h2>
            <p className="mt-0.5 text-xs text-muted">
              Khóa tài khoản sẽ thu hồi ngay lập tức quyền đăng nhập và từ chối mọi mã xác thực đang hoạt động ở phía máy chủ
            </p>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full min-w-[820px] border-collapse text-left text-xs">
              <thead className="border-b border-hairline bg-elevated text-[11px] font-medium text-muted">
                <tr>
                  <th className="px-4 py-2.5">Họ tên</th>
                  <th className="px-4 py-2.5">Email</th>
                  <th className="px-4 py-2.5">Vai trò</th>
                  <th className="px-4 py-2.5">Trạng thái</th>
                  <th className="px-4 py-2.5">Ngày tạo</th>
                  <th className="px-4 py-2.5">Đăng nhập gần nhất</th>
                  <th className="px-4 py-2.5 text-right">Thao tác bảo mật</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-hairline">
                {users.map((u) => {
                  const isSelf = u.id === user.id;
                  return (
                    <tr key={u.id} className="hover:bg-canvas/45">
                      <td className="px-4 py-3 font-medium text-ink">{u.full_name}</td>
                      <td className="px-4 py-3 text-muted">{u.email}</td>
                      <td className="px-4 py-3">
                        <span
                          className={`rounded border px-2 py-0.5 text-[11px] font-medium ${
                            u.role === 'admin'
                              ? 'border-amber-500/35 bg-amber-500/10 text-amber-300'
                              : 'border-sky-500/35 bg-sky-500/10 text-sky-300'
                          }`}
                        >
                          {formatRoleLabel(u.role)}
                        </span>
                      </td>
                      <td className="px-4 py-3">
                        {u.is_locked ? (
                          <span className="rounded border border-bear/40 bg-bear/10 px-2 py-0.5 text-[11px] font-medium text-bearBright">
                            Đã khóa
                          </span>
                        ) : (
                          <span className="rounded border border-bull/35 bg-bull/10 px-2 py-0.5 text-[11px] font-medium text-bullBright">
                            Hoạt động
                          </span>
                        )}
                      </td>
                      <td className="px-4 py-3 text-muted tabular-nums">
                        {formatDateTimeVi(u.created_at)}
                      </td>
                      <td className="px-4 py-3 text-muted tabular-nums">
                        {formatDateTimeVi(u.last_login_at)}
                      </td>
                      <td className="px-4 py-3 text-right">
                        <button
                          type="button"
                          disabled={isSelf || lockingUserId === u.id}
                          onClick={() => void handleToggleLock(u)}
                          title={
                            isSelf
                              ? 'Không thể tự khóa tài khoản quản trị hiện tại'
                              : u.is_locked
                                ? 'Mở khóa tài khoản này'
                                : 'Khóa tài khoản này'
                          }
                          className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-1 text-[11px] font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-40 ${
                            u.is_locked
                              ? 'border-bull/40 bg-bull/15 text-bullBright hover:bg-bull/25'
                              : 'border-bear/40 bg-bear/10 text-bearBright hover:bg-bear/20'
                          }`}
                        >
                          {u.is_locked ? (
                            <>
                              <Unlock className="h-3 w-3" />
                              <span>Mở khóa</span>
                            </>
                          ) : (
                            <>
                              <Lock className="h-3 w-3" />
                              <span>Khóa tài khoản</span>
                            </>
                          )}
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {/* TAB 3: MLOps Operations Console */}
      {activeTab === 'mlops' && (
        <div className="space-y-4">
          {/* 4 Manual Job Trigger Cards */}
          <div className="grid grid-cols-1 gap-3 md:grid-cols-2 xl:grid-cols-4">
            {MLOPS_ACTIONS.map((action) => {
              const isRunning =
                opsRuns?.active_jobs.includes(action.jobType) ||
                triggeringJob === action.jobType;

              return (
                <div
                  key={action.jobType}
                  className="flex flex-col justify-between rounded-md border border-hairline bg-surface p-4"
                >
                  <div>
                    <div className="text-xs font-semibold text-ink">
                      {action.title}
                    </div>
                    <p className="mt-1.5 text-[11px] leading-relaxed text-muted">
                      {action.subtitle}
                    </p>
                  </div>

                  <button
                    type="button"
                    disabled={triggeringJob === action.jobType}
                    onClick={() => void handleTriggerJob(action.jobType)}
                    className={`mt-4 inline-flex w-full items-center justify-center gap-1.5 rounded border px-3 py-2 text-xs font-medium transition-colors disabled:opacity-50 ${
                      action.tone === 'warn'
                        ? 'border-amber-500/45 bg-amber-500/15 text-amber-200 hover:bg-amber-500/25'
                        : 'border-sky-500/45 bg-sky-500/15 text-sky-100 hover:bg-sky-500/25'
                    }`}
                  >
                    {isRunning ? (
                      <>
                        <RefreshCw className="h-3.5 w-3.5 animate-spin" />
                        <span>Đang thực thi ngầm...</span>
                      </>
                    ) : (
                      <>
                        <Play className="h-3.5 w-3.5" />
                        <span>Kích hoạt ngay</span>
                      </>
                    )}
                  </button>
                </div>
              );
            })}
          </div>

          {/* Pipeline Runs Execution History */}
          <section className="rounded-md border border-hairline bg-surface">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-hairline px-4 py-3.5">
              <div>
                <h2 className="text-sm font-semibold text-ink">
                  Lịch sử chạy hệ thống ({opsRuns?.count ?? 0})
                </h2>
                <p className="mt-0.5 text-xs text-muted">
                  Ghi nhận đầy đủ cả tiến trình định kỳ và tác vụ kích hoạt thủ công bởi Quản trị viên
                </p>
              </div>
              <button
                type="button"
                onClick={() =>
                  api.getOpsRuns(50).then(setOpsRuns).catch(() => undefined)
                }
                className="inline-flex items-center gap-1.5 rounded border border-hairline bg-canvas px-3 py-1.5 text-xs font-medium text-muted hover:text-ink"
              >
                <RefreshCw className="h-3.5 w-3.5" />
                <span>Làm mới lịch sử</span>
              </button>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full min-w-[960px] border-collapse text-left text-xs">
                <thead className="border-b border-hairline bg-elevated text-[11px] font-medium text-muted">
                  <tr>
                    <th className="px-3.5 py-2.5">Phiên</th>
                    <th className="px-3.5 py-2.5">Loại tác vụ</th>
                    <th className="px-3.5 py-2.5">Nguồn kích hoạt</th>
                    <th className="px-3.5 py-2.5">Người thực hiện</th>
                    <th className="px-3.5 py-2.5">Trạng thái</th>
                    <th className="px-3.5 py-2.5">Thời điểm bắt đầu</th>
                    <th className="px-3.5 py-2.5 text-right">Thời lượng</th>
                    <th className="px-3.5 py-2.5 text-right">Số bản ghi</th>
                    <th className="px-3.5 py-2.5">Thông điệp kết quả</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-hairline tabular-nums">
                  {(opsRuns?.runs ?? []).map((run) => (
                    <tr key={run.id} className="hover:bg-canvas/45">
                      <td className="px-3.5 py-2.5 font-semibold text-ink">
                        #{run.id}
                      </td>
                      <td className="px-3.5 py-2.5 font-medium text-ink">
                        {formatJobTypeLabel(run.job_type)}
                      </td>
                      <td className="px-3.5 py-2.5 text-muted">
                        {formatTriggerSourceLabel(run.trigger_source)}
                      </td>
                      <td className="px-3.5 py-2.5 text-muted">
                        {run.triggered_by_email ?? 'Hệ thống tự động'}
                      </td>
                      <td className="px-3.5 py-2.5">
                        <span
                          className={`rounded border px-2 py-0.5 text-[11px] font-medium ${
                            run.status === 'success'
                              ? 'border-bull/35 bg-bull/10 text-bullBright'
                              : run.status === 'running'
                                ? 'border-amber-500/40 bg-amber-500/10 text-amber-300'
                                : 'border-bear/40 bg-bear/10 text-bearBright'
                          }`}
                        >
                          {formatPipelineStatusLabel(run.status)}
                        </span>
                      </td>
                      <td className="px-3.5 py-2.5 text-muted">
                        {formatDateTimeVi(run.started_at)}
                      </td>
                      <td className="px-3.5 py-2.5 text-right text-muted">
                        {run.duration_seconds !== null
                          ? `${formatNumber(run.duration_seconds, 1)} giây`
                          : 'Đang chạy...'}
                      </td>
                      <td className="px-3.5 py-2.5 text-right font-medium text-ink">
                        {formatNumber(run.records_affected, 0)}
                      </td>
                      <td className="max-w-md px-3.5 py-2.5 font-sans text-ink/90">
                        {localizePipelineSummary(run)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </div>
      )}
    </div>
  );
}
