import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { AuthProvider } from './context/AuthContext';
import { Navbar } from './components/Navbar';
import { AdminConsolePage } from './pages/AdminConsolePage';
import { LoginPage } from './pages/LoginPage';
import { MarketDashboardPage } from './pages/MarketDashboardPage';
import { RegisterPage } from './pages/RegisterPage';
import { WorkspacePage } from './pages/WorkspacePage';

export function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <div className="flex min-h-screen flex-col bg-canvas text-ink">
          <Navbar />

          <div className="flex-1">
            <Routes>
              <Route path="/" element={<MarketDashboardPage />} />
              <Route path="/login" element={<LoginPage />} />
              <Route path="/register" element={<RegisterPage />} />
              <Route path="/workspace" element={<WorkspacePage />} />
              <Route path="/admin" element={<AdminConsolePage />} />
              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </div>

          <footer className="border-t border-hairline bg-surface/60 py-3.5 text-xs text-muted">
            <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-2 px-4 sm:px-6">
              <span>
                StockMLOps — Nền tảng Kỹ thuật Dữ liệu, Dự báo Định lượng (XGBoost &amp; LSTM-ONNX)
                và Giám sát AIOps trên Microsoft Azure
              </span>
              <span>
                Phân tích dữ liệu lịch sử &amp; học máy nội bộ · Chỉ phục vụ mục đích nghiên cứu học thuật
              </span>
            </div>
          </footer>
        </div>
      </AuthProvider>
    </BrowserRouter>
  );
}
