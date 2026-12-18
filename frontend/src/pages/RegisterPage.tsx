import { useState, type FormEvent } from 'react';
import { AlertCircle, Lock, Mail, User, UserPlus } from 'lucide-react';
import { Link, Navigate, useNavigate } from 'react-router-dom';
import { useAuth } from '../context/AuthContext';
import { extractApiError } from '../lib/apiClient';

export function RegisterPage() {
  const { user, loading, register } = useAuth();
  const navigate = useNavigate();

  const [fullName, setFullName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (!loading && user) {
    return <Navigate to="/workspace" replace />;
  }

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    setError(null);

    const trimmedName = fullName.trim();
    const trimmedEmail = email.trim();

    if (!trimmedName) {
      setError('Vui lòng nhập họ và tên hiển thị.');
      return;
    }
    if (!trimmedEmail || !trimmedEmail.includes('@')) {
      setError('Vui lòng nhập địa chỉ email hợp lệ.');
      return;
    }
    if (password.length < 6) {
      setError('Mật khẩu phải có độ dài tối thiểu 6 ký tự.');
      return;
    }
    if (password !== confirmPassword) {
      setError('Mật khẩu xác nhận không trùng khớp.');
      return;
    }

    setSubmitting(true);
    try {
      await register(trimmedEmail, password, trimmedName);
      navigate('/workspace', { replace: true });
    } catch (err) {
      setError(extractApiError(err, 'Không thể khởi tạo tài khoản mới.'));
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <div className="flex min-h-[calc(100vh-7rem)] items-center justify-center px-4 py-10">
      <div className="w-full max-w-md rounded-md border border-hairline bg-surface p-6">
        <div className="border-b border-hairline pb-4">
          <h1 className="text-base font-semibold text-ink">
            Đăng ký tài khoản Nhà đầu tư
          </h1>
          <p className="mt-1 text-xs text-muted">
            Tạo không gian lưu trữ danh mục theo dõi và nhật ký tự đánh giá sai số dự báo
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
              htmlFor="register-fullname"
              className="mb-1.5 block text-xs font-medium text-ink"
            >
              Họ và tên
            </label>
            <div className="relative">
              <User className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-muted" />
              <input
                id="register-fullname"
                type="text"
                autoComplete="name"
                value={fullName}
                onChange={(e) => setFullName(e.target.value)}
                placeholder="Nguyễn Văn A"
                className="w-full rounded border border-hairline bg-canvas py-2 pl-9 pr-3 text-xs text-ink placeholder:text-muted/65 focus:border-sky-500/60 focus:outline-none"
              />
            </div>
          </div>

          <div>
            <label
              htmlFor="register-email"
              className="mb-1.5 block text-xs font-medium text-ink"
            >
              Địa chỉ Email
            </label>
            <div className="relative">
              <Mail className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-muted" />
              <input
                id="register-email"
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
              htmlFor="register-password"
              className="mb-1.5 block text-xs font-medium text-ink"
            >
              Mật khẩu (tối thiểu 6 ký tự)
            </label>
            <div className="relative">
              <Lock className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-muted" />
              <input
                id="register-password"
                type="password"
                autoComplete="new-password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder="Tối thiểu 6 ký tự"
                className="w-full rounded border border-hairline bg-canvas py-2 pl-9 pr-3 text-xs text-ink placeholder:text-muted/65 focus:border-sky-500/60 focus:outline-none"
              />
            </div>
          </div>

          <div>
            <label
              htmlFor="register-confirm-password"
              className="mb-1.5 block text-xs font-medium text-ink"
            >
              Xác nhận mật khẩu
            </label>
            <div className="relative">
              <Lock className="pointer-events-none absolute left-3 top-2.5 h-4 w-4 text-muted" />
              <input
                id="register-confirm-password"
                type="password"
                autoComplete="new-password"
                value={confirmPassword}
                onChange={(e) => setConfirmPassword(e.target.value)}
                placeholder="Nhập lại mật khẩu"
                className="w-full rounded border border-hairline bg-canvas py-2 pl-9 pr-3 text-xs text-ink placeholder:text-muted/65 focus:border-sky-500/60 focus:outline-none"
              />
            </div>
          </div>

          <button
            type="submit"
            disabled={submitting}
            className="inline-flex w-full items-center justify-center gap-1.5 rounded border border-sky-500/45 bg-sky-500/20 px-4 py-2 text-xs font-semibold text-sky-100 transition-colors hover:bg-sky-500/30 disabled:opacity-50"
          >
            <UserPlus className="h-3.5 w-3.5" />
            <span>{submitting ? 'Đang khởi tạo...' : 'Đăng ký tài khoản'}</span>
          </button>
        </form>

        <div className="mt-5 border-t border-hairline pt-4 text-center text-xs text-muted">
          Đã có tài khoản?{' '}
          <Link
            to="/login"
            className="font-medium text-sky-400 hover:text-sky-300"
          >
            Đăng nhập ngay
          </Link>
        </div>
      </div>
    </div>
  );
}
