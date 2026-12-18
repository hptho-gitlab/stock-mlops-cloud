import { useState, type FormEvent } from 'react';
import { AlertCircle, Lock, LogIn, Mail } from 'lucide-react';
import { Link, Navigate, useNavigate } from 'react-router-dom';
import { useAuth } from '../context/AuthContext';
import { extractApiError } from '../lib/apiClient';

export function LoginPage() {
  const { user, loading, login } = useAuth();
  const navigate = useNavigate();

  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!loading && user) {
    return <Navigate to={user.role === 'admin' ? '/admin' : '/workspace'} replace />;
  }

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);

    const trimmedEmail = email.trim();
    if (!trimmedEmail || !trimmedEmail.includes('@')) {
      setError('Vui lòng nhập địa chỉ email hợp lệ.');
      return;
    }
    if (!password) {
      setError('Vui lòng nhập mật khẩu đăng nhập.');
      return;
    }

    setSubmitting(true);
    try {
      const profile = await login(trimmedEmail, password);
      navigate(profile.role === 'admin' ? '/admin' : '/workspace', {
        replace: true,
      });
    } catch (err) {
      setError(extractApiError(err, 'Không thể xác thực thông tin đăng nhập.'));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="flex min-h-[calc(100vh-7rem)] items-center justify-center px-4 py-10">
      <div className="w-full max-w-md rounded-md border border-hairline bg-surface p-6">
        <div className="border-b border-hairline pb-4">
          <h1 className="text-base font-semibold text-ink">
            Đăng nhập hệ thống
          </h1>
          <p className="mt-1 text-xs text-muted">
            Truy cập danh mục theo dõi cá nhân và nhật ký đối chiếu dự báo định lượng
          </p>
        </div>

        <form onSubmit={handleSubmit} className="mt-5 space-y-4" noValidate>
          {error && (
            <div className="flex items-start gap-2 rounded border border-bear/40 bg-bear/10 px-3 py-2.5 text-xs text-bearBright">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
              <span>{error}</span>
            </div>
          )}

          <div>
            <label
              htmlFor="login-email"
              className="mb-1.5 block text-xs font-medium text-ink"
            >
              Địa chỉ Email
            </label>
            <div className="relative">
              <Mail className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-muted" />
              <input
                id="login-email"
                type="email"
                autoComplete="email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="nhadautu@tenmien.vn"
                className="w-full rounded border border-hairline bg-canvas py-2 pl-9 pr-3 text-xs text-ink placeholder:text-muted/65 focus:border-sky-500/60 focus:outline-none"
              />
            </div>
          </div>

          <div>
            <label
              htmlFor="login-password"
              className="mb-1.5 block text-xs font-medium text-ink"
            >
              Mật khẩu
            </label>
            <div className="relative">
              <Lock className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-muted" />
              <input
                id="login-password"
                type="password"
                autoComplete="current-password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Nhập mật khẩu tài khoản"
                className="w-full rounded border border-hairline bg-canvas py-2 pl-9 pr-3 text-xs text-ink placeholder:text-muted/65 focus:border-sky-500/60 focus:outline-none"
              />
            </div>
          </div>

          <button
            type="submit"
            disabled={submitting}
            className="inline-flex w-full items-center justify-center gap-1.5 rounded border border-sky-500/45 bg-sky-500/20 px-4 py-2 text-xs font-semibold text-sky-100 transition-colors hover:bg-sky-500/30 disabled:opacity-50"
          >
            <LogIn className="h-3.5 w-3.5" />
            <span>{submitting ? 'Đang xác thực...' : 'Đăng nhập'}</span>
          </button>
        </form>

        <div className="mt-5 border-t border-hairline pt-4 text-center text-xs text-muted">
          Chưa có tài khoản cá nhân?{' '}
          <Link
            to="/register"
            className="font-medium text-sky-400 hover:text-sky-300"
          >
            Đăng ký tài khoản mới
          </Link>
        </div>
      </div>
    </div>
  );
}
