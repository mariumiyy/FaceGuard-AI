import React, { useEffect, useState } from 'react';
import {
  LayoutDashboard,
  UserPlus,
  ScanFace,
  ClipboardList,
  ShieldAlert,
  BarChart3,
  Users,
  Settings,
  ShieldCheck,
  LogIn,
  LogOut,
} from 'lucide-react';
import { apiFetch, AuthUser, setToken } from './api';
import { useToast } from './components/ToastContext';
import { DashboardPage } from './pages/DashboardPage';
import { EnrollPage } from './pages/EnrollPage';
import { ScannerPage } from './pages/ScannerPage';
import { RecordsPage } from './pages/RecordsPage';
import { AntiSpoofPage } from './pages/AntiSpoofPage';
import { EvaluationPage } from './pages/EvaluationPage';
import { StudentsPage } from './pages/StudentsPage';
import { SettingsPage } from './pages/SettingsPage';

const NAV_ITEMS = [
  { id: 'dashboard', label: 'Overview Dashboard', icon: LayoutDashboard },
  { id: 'enroll', label: 'Student Enrollment', icon: UserPlus },
  { id: 'scanner', label: 'Live Attendance Scanner', icon: ScanFace },
  { id: 'records', label: 'Attendance Records', icon: ClipboardList },
  { id: 'antispoof', label: 'Anti-Spoofing Analysis', icon: ShieldAlert },
  { id: 'evaluation', label: 'Model Evaluation', icon: BarChart3 },
  { id: 'students', label: 'Student Management', icon: Users },
  { id: 'settings', label: 'Admin Settings', icon: Settings },
];

export const App: React.FC = () => {
  const toast = useToast();
  const [page, setPage] = useState('dashboard');
  const [user, setUser] = useState<AuthUser>({ authenticated: false, username: null, role: 'guest' });
  const [showLogin, setShowLogin] = useState(false);
  const [loginUser, setLoginUser] = useState('admin');
  const [loginPass, setLoginPass] = useState('');

  useEffect(() => {
    apiFetch<AuthUser>('/api/auth/me')
      .then(setUser)
      .catch(() => {});
  }, []);

  const handleLogin = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      const res = await apiFetch<{ token: string; username: string; role: string }>('/api/auth/login', {
        method: 'POST',
        body: JSON.stringify({ username: loginUser, password: loginPass }),
      });
      setToken(res.token);
      setUser({ authenticated: true, username: res.username, role: res.role });
      setLoginPass('');
      setShowLogin(false);
      toast.success('Signed In', `Welcome back, ${res.username} (${res.role.toUpperCase()}).`);
    } catch (err: any) {
      toast.error('Sign-In Failed', err.message);
    }
  };

  const handleLogout = async () => {
    await apiFetch('/api/auth/logout', { method: 'POST' }).catch(() => {});
    setToken(null);
    setUser({ authenticated: false, username: null, role: 'guest' });
    toast.info('Signed Out', 'You are now viewing as a guest operator.');
  };

  const activeNav = NAV_ITEMS.find((n) => n.id === page) || NAV_ITEMS[0];

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="sidebar-brand">
          <div className="brand-mark">
            <ShieldCheck size={19} />
          </div>
          <div>
            <div className="brand-title">FaceGuard</div>
            <div className="brand-sub">Biometric Attendance</div>
          </div>
        </div>

        <nav className="sidebar-nav">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                className={`nav-item ${page === item.id ? 'active' : ''}`}
                onClick={() => setPage(item.id)}
              >
                <Icon size={17} />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="sidebar-footer">
          <div style={{ fontWeight: 600, color: '#101828', marginBottom: 2 }}>MTCNN + FaceNet 512-D</div>
          <div>Fernet Encrypted · Blink + LBP</div>
        </div>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div className="topbar-title">{activeNav.label}</div>
          <div className="topbar-right">
            <span className={`pill ${user.role === 'admin' ? 'pill-ok' : 'pill-neutral'}`}>
              {user.authenticated ? `${user.username} (${user.role.toUpperCase()})` : 'OPERATOR · GUEST'}
            </span>
            {user.authenticated ? (
              <button className="btn btn-sm" onClick={handleLogout}>
                <LogOut size={14} /> Sign Out
              </button>
            ) : (
              <button className="btn btn-sm btn-primary" onClick={() => setShowLogin(true)}>
                <LogIn size={14} /> Admin Sign In
              </button>
            )}
          </div>
        </header>

        <main className="page-content">
          <div key={page} className="page-animate">
            {page === 'dashboard' && <DashboardPage onNavigate={setPage} />}
            {page === 'enroll' && <EnrollPage />}
            {page === 'scanner' && <ScannerPage />}
            {page === 'records' && <RecordsPage user={user} onOpenLogin={() => setShowLogin(true)} />}
            {page === 'antispoof' && <AntiSpoofPage />}
            {page === 'evaluation' && <EvaluationPage />}
            {page === 'students' && <StudentsPage user={user} onOpenLogin={() => setShowLogin(true)} />}
            {page === 'settings' && (
              <SettingsPage user={user} onOpenLogin={() => setShowLogin(true)} onLogout={handleLogout} />
            )}
          </div>
        </main>
      </div>

      {showLogin && (
        <div className="modal-backdrop" onClick={() => setShowLogin(false)}>
          <div className="modal-card" onClick={(e) => e.stopPropagation()}>
            <h2 style={{ margin: '0 0 6px 0', fontSize: 20 }}>Sign In</h2>
            <p style={{ margin: '0 0 18px 0', fontSize: 13, color: '#64748b' }}>
              Default Admin: <span className="mono">admin</span> / <span className="mono">ChangeMe123!</span>
            </p>
            <form onSubmit={handleLogin}>
              <div className="field">
                <label>Username</label>
                <input className="input" value={loginUser} onChange={(e) => setLoginUser(e.target.value)} required />
              </div>
              <div className="field">
                <label>Password</label>
                <input
                  type="password"
                  className="input"
                  value={loginPass}
                  onChange={(e) => setLoginPass(e.target.value)}
                  required
                />
              </div>
              <div style={{ display: 'flex', gap: 8, justifyContent: 'flex-end', marginTop: 16 }}>
                <button type="button" className="btn" onClick={() => setShowLogin(false)}>
                  Cancel
                </button>
                <button type="submit" className="btn btn-primary">
                  Sign In
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </div>
  );
};

export default App;

