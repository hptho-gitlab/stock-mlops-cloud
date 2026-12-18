import {
  Activity,
  BookmarkCheck,
  LineChart,
  LogIn,
  LogOut,
  ShieldCheck,
  UserPlus,
} from 'lucide-react';
import { Link, NavLink, useNavigate } from 'react-router-dom';
import { useAuth } from '../context/AuthContext';
import { formatRoleLabel } from '../lib/formatters';

export function Navbar() {
  const { user, logout } = useAuth();
  const navigate = useNavigate();

  const handleLogout = () => {
    logout();
    navigate('/');
  };

  const navLinkClass = ({ isActive }: { isActive: boolean }) =>
    `inline-flex items-center gap-1.5 rounded px-3 py-1.5 text-xs font-medium transition-colors ${
      isActive
        ? 'bg-elevated text-ink border border-hairline'
        : 'text-muted hover:text-ink hover:bg-surface'
    }`;

  return (
    <header className="sticky top-0 z-30 border-b border-hairline bg-canvas/95 backdrop-blur">
      <div className="mx-auto flex h-14 max-w-[1600px] items-center justify-between gap-4 px-4 sm:px-6">
        {/* Brand Mark */}
        <Link to="/" className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded border border-hairline bg-surface text-sky-400">
            <Activity className="h-4 w-4" />
          </div>
          <div className="leading-tight">
            <div className="flex items-center gap-2">
              <span className="text-sm font-semibold tracking-tight text-ink">
                StockMLOps
              </span>
              <span className="hidden rounded border border-hairline bg-surface px-1.5 py-0.5 text-[10px] font-medium text-muted sm:inline-block">
                ONNX · MLOps
              </span>
            </div>
            <p className="hidden text-[11px] text-muted md:block">
              Hệ thống Phân tích &amp; Dự báo Chứng khoán
            </p>
          </div>
        </Link>

        {/* Center Navigation */}
        <nav className="flex items-center gap-1">
          <NavLink to="/" end className={navLinkClass}>
            <LineChart className="h-3.5 w-3.5" />
            <span>Thị trường</span>
          </NavLink>

          {user && (
            <NavLink to="/workspace" className={navLinkClass}>
              <BookmarkCheck className="h-3.5 w-3.5" />
              <span>Danh mục &amp; Nhật ký</span>
            </NavLink>
          )}

          {user?.role === 'admin' && (
            <NavLink to="/admin" className={navLinkClass}>
              <ShieldCheck className="h-3.5 w-3.5 text-amber-400" />
              <span>Quản trị hệ thống</span>
            </NavLink>
          )}
        </nav>

        {/* Right Account Controls */}
        <div className="flex items-center gap-2.5">
          {user ? (
            <>
              <div className="hidden items-center gap-2 sm:flex">
                <div className="text-right leading-tight">
                  <div className="text-xs font-medium text-ink">{user.full_name}</div>
                  <div className="text-[11px] text-muted">{user.email}</div>
                </div>
                <span
                  className={`rounded border px-2 py-0.5 text-[11px] font-medium ${
                    user.role === 'admin'
                      ? 'border-amber-500/35 bg-amber-500/10 text-amber-300'
                      : 'border-sky-500/30 bg-sky-500/10 text-sky-300'
                  }`}
                >
                  {formatRoleLabel(user.role)}
                </span>
              </div>
              <button
                type="button"
                onClick={handleLogout}
                className="inline-flex items-center gap-1.5 rounded border border-hairline bg-surface px-2.5 py-1.5 text-xs font-medium text-muted transition-colors hover:border-slate-700 hover:text-ink"
              >
                <LogOut className="h-3.5 w-3.5" />
                <span>Đăng xuất</span>
              </button>
            </>
          ) : (
            <>
              <Link
                to="/login"
                className="inline-flex items-center gap-1.5 rounded border border-hairline bg-surface px-3 py-1.5 text-xs font-medium text-ink transition-colors hover:bg-elevated"
              >
                <LogIn className="h-3.5 w-3.5" />
                <span>Đăng nhập</span>
              </Link>
              <Link
                to="/register"
                className="inline-flex items-center gap-1.5 rounded border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 text-xs font-medium text-sky-200 transition-colors hover:bg-sky-500/25"
              >
                <UserPlus className="h-3.5 w-3.5" />
                <span className="hidden sm:inline">Đăng ký</span>
              </Link>
            </>
          )}
        </div>
      </div>
    </header>
  );
}
