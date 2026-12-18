import axios, { AxiosError } from 'axios';
import type {
  AdminAiopsResponse,
  AdminOpsRunsResponse,
  AdminUsersListResponse,
  AuthTokenResponse,
  BenchmarksResponse,
  CreateSavedForecastRequest,
  JobType,
  LockUserResponse,
  MarketOhlcvResponse,
  MarketTickersResponse,
  OpsTriggerResponse,
  SavedForecastItem,
  SavedForecastListResponse,
  TickerForecastsResponse,
  TimeframeCode,
  UserProfile,
  WatchlistMutationResponse,
  WatchlistResponse,
} from '../types/api';

export const TOKEN_STORAGE_KEY = 'stock_mlops_access_token';
export const AUTH_EXPIRED_EVENT = 'stock_mlops:auth_expired';

export const http = axios.create({
  baseURL: '',
  timeout: 20000,
  headers: {
    'Content-Type': 'application/json',
  },
});

http.interceptors.request.use((config) => {
  const token = localStorage.getItem(TOKEN_STORAGE_KEY);
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

http.interceptors.response.use(
  (response) => response,
  (error: AxiosError) => {
    const status = error.response?.status;
    const reqUrl = error.config?.url ?? '';
    const isAuthAttempt =
      reqUrl.includes('/api/auth/login') || reqUrl.includes('/api/auth/register');

    if (status === 401 && !isAuthAttempt) {
      localStorage.removeItem(TOKEN_STORAGE_KEY);
      window.dispatchEvent(new CustomEvent(AUTH_EXPIRED_EVENT));
    }
    return Promise.reject(error);
  },
);

export function extractApiError(error: unknown, fallback = 'Đã xảy ra lỗi kết nối máy chủ.'): string {
  if (axios.isAxiosError(error)) {
    const data = error.response?.data as
      | { detail?: string | Array<{ msg?: string }> }
      | undefined;

    if (typeof data?.detail === 'string' && data.detail.trim()) {
      return data.detail;
    }
    if (Array.isArray(data?.detail) && data.detail.length > 0) {
      const firstMsg = data.detail[0]?.msg ?? '';
      if (firstMsg.toLowerCase().includes('at least 6')) {
        return 'Mật khẩu phải có ít nhất 6 ký tự.';
      }
      if (firstMsg.toLowerCase().includes('email')) {
        return 'Địa chỉ email không đúng định dạng.';
      }
      return 'Dữ liệu gửi lên chưa hợp lệ. Vui lòng kiểm tra lại các trường thông tin.';
    }
    if (error.response?.status === 403) {
      return 'Bạn không có quyền truy cập chức năng này.';
    }
    if (error.response?.status === 409) {
      return 'Tiến trình tương ứng đang được thực thi. Vui lòng đợi hoàn tất.';
    }
  }
  return fallback;
}

export const api = {
  // 1. Auth
  async login(email: string, password: string): Promise<AuthTokenResponse> {
    const { data } = await http.post<AuthTokenResponse>('/api/auth/login', {
      email,
      password,
    });
    return data;
  },

  async register(
    email: string,
    password: string,
    fullName: string,
  ): Promise<AuthTokenResponse> {
    const { data } = await http.post<AuthTokenResponse>('/api/auth/register', {
      email,
      password,
      full_name: fullName,
    });
    return data;
  },

  async getMe(): Promise<UserProfile> {
    const { data } = await http.get<UserProfile>('/api/auth/me');
    return data;
  },

  // 2. Public Market, Indicators, Forecasts & Benchmarks
  async getMarketTickers(params?: {
    market?: string;
    sector?: string;
    model_version?: string;
  }): Promise<MarketTickersResponse> {
    const { data } = await http.get<MarketTickersResponse>('/api/market/tickers', {
      params,
    });
    return data;
  },

  async getTickerOhlcv(
    ticker: string,
    timeframe: TimeframeCode = '60D',
  ): Promise<MarketOhlcvResponse> {
    const { data } = await http.get<MarketOhlcvResponse>(
      `/api/market/ohlcv/${encodeURIComponent(ticker)}`,
      { params: { timeframe } },
    );
    return data;
  },

  async getTickerForecasts(
    ticker: string,
    params?: {
      model_version?: string;
      overlay_days?: number;
      log_days?: number;
    },
  ): Promise<TickerForecastsResponse> {
    const { data } = await http.get<TickerForecastsResponse>(
      `/api/forecasts/${encodeURIComponent(ticker)}`,
      {
        params: {
          model_version: params?.model_version ?? 'v1',
          overlay_days: params?.overlay_days ?? 60,
          log_days: params?.log_days ?? 30,
        },
      },
    );
    return data;
  },

  async getBenchmarks(
    ticker = 'AAPL',
    modelVersion = 'v1',
  ): Promise<BenchmarksResponse> {
    const { data } = await http.get<BenchmarksResponse>('/api/benchmarks', {
      params: { ticker, model_version: modelVersion },
    });
    return data;
  },

  // 3. Authenticated User Watchlist & Saved Forecasts
  async getWatchlist(): Promise<WatchlistResponse> {
    const { data } = await http.get<WatchlistResponse>('/api/user/watchlist');
    return data;
  },

  async pinTicker(ticker: string): Promise<WatchlistMutationResponse> {
    const { data } = await http.post<WatchlistMutationResponse>(
      `/api/user/watchlist/${encodeURIComponent(ticker)}`,
    );
    return data;
  },

  async unpinTicker(ticker: string): Promise<WatchlistMutationResponse> {
    const { data } = await http.delete<WatchlistMutationResponse>(
      `/api/user/watchlist/${encodeURIComponent(ticker)}`,
    );
    return data;
  },

  async getSavedForecasts(): Promise<SavedForecastListResponse> {
    const { data } = await http.get<SavedForecastListResponse>(
      '/api/user/saved-forecasts',
    );
    return data;
  },

  async createSavedForecast(
    payload: CreateSavedForecastRequest,
  ): Promise<SavedForecastItem> {
    const { data } = await http.post<SavedForecastItem>(
      '/api/user/saved-forecasts',
      payload,
    );
    return data;
  },

  async updateSavedForecastNote(
    entryId: number,
    personalNote: string | null,
  ): Promise<SavedForecastItem> {
    const { data } = await http.patch<SavedForecastItem>(
      `/api/user/saved-forecasts/${entryId}`,
      { personal_note: personalNote },
    );
    return data;
  },

  async deleteSavedForecast(entryId: number): Promise<void> {
    await http.delete(`/api/user/saved-forecasts/${entryId}`);
  },

  // 4. Strictly Admin-Only Endpoints
  async getAdminAiops(limit = 100): Promise<AdminAiopsResponse> {
    const { data } = await http.get<AdminAiopsResponse>('/api/admin/aiops', {
      params: { limit },
    });
    return data;
  },

  async getAdminUsers(): Promise<AdminUsersListResponse> {
    const { data } = await http.get<AdminUsersListResponse>('/api/admin/users');
    return data;
  },

  async toggleUserLock(
    userId: number,
    isLocked?: boolean,
  ): Promise<LockUserResponse> {
    const body = isLocked === undefined ? undefined : { is_locked: isLocked };
    const { data } = await http.patch<LockUserResponse>(
      `/api/admin/users/${userId}/lock`,
      body,
    );
    return data;
  },

  async getOpsRuns(limit = 50): Promise<AdminOpsRunsResponse> {
    const { data } = await http.get<AdminOpsRunsResponse>('/api/admin/ops/runs', {
      params: { limit },
    });
    return data;
  },

  async triggerOpsJob(jobType: JobType): Promise<OpsTriggerResponse> {
    const { data } = await http.post<OpsTriggerResponse>(
      '/api/admin/ops/trigger',
      { job_type: jobType },
    );
    return data;
  },
};
