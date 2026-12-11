import React, { useEffect, useState } from 'react';
import { Save, Trash2, UserPlus, LogOut, Shield } from 'lucide-react';
import { apiFetch, AuthUser } from '../api';
import { useToast } from '../components/ToastContext';

interface SettingsPageProps {
  user: AuthUser;
  onOpenLogin: () => void;
  onLogout: () => void;
}

export const SettingsPage: React.FC<SettingsPageProps> = ({ user, onOpenLogin, onLogout }) => {
  const toast = useToast();
  const [tab, setTab] = useState<'thresh' | 'users' | 'logs'>('thresh');
  const [settings, setSettings] = useState({
    recognition_threshold: 0.64,
    review_threshold: 0.48,
    ear_threshold: 0.21,
    lbp_threshold: 0.5,
    min_detection_prob: 0.8,
    retention_days: 180,
  });
  const [health, setHealth] = useState<any>(null);
  const [logs, setLogs] = useState<any[]>([]);
  const [newUser, setNewUser] = useState({ username: '', password: '', role: 'operator' });

  const isAdmin = user.authenticated && user.role === 'admin';

  useEffect(() => {
    apiFetch('/api/settings').then((s) => setSettings((prev) => ({ ...prev, ...s }))).catch(() => {});
    apiFetch('/api/health').then(setHealth).catch(() => {});
  }, []);

  useEffect(() => {
    if (tab === 'logs' && isAdmin) {
      apiFetch('/api/logs?limit=200').then((r) => setLogs(r.logs || [])).catch(() => {});
    }
  }, [tab, isAdmin]);

  const handleSave = async () => {
    try {
      await apiFetch('/api/settings', { method: 'PUT', body: JSON.stringify(settings) });
      toast.success('Settings Saved', 'Active thresholds and retention policy persisted to SQLite.');
    } catch (e: any) {
      toast.error('Save Failed', e.message);
    }
  };

  const handlePurge = async () => {
    try {
      const res = await apiFetch('/api/settings/purge', {
        method: 'POST',
        body: JSON.stringify({ retention_days: Number(settings.retention_days) }),
      });
      toast.success(
        'Retention Purge Complete',
        `Removed ${res.templates_purged} expired template(s) and ${res.logs_purged} old audit log(s).`
      );
    } catch (e: any) {
      toast.error('Purge Failed', e.message);
    }
  };

  const handleCreateUser = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      await apiFetch('/api/auth/users', { method: 'POST', body: JSON.stringify(newUser) });
      toast.success('Account Created', `Created ${newUser.role} account '${newUser.username}'.`);
      setNewUser({ username: '', password: '', role: 'operator' });
    } catch (err: any) {
      toast.error('Account Creation Failed', err.message);
    }
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>Admin Settings & Security Governance</h1>
          <p>Configure persistent recognition thresholds, biometric retention policy, user accounts, and audit logs.</p>
        </div>
        {user.authenticated ? (
          <button className="btn" onClick={onLogout}>
            <LogOut size={15} /> Sign Out ({user.username})
          </button>
        ) : (
          <button className="btn btn-primary" onClick={onOpenLogin}>
            <Shield size={15} /> Sign In
          </button>
        )}
      </div>

      {health && (
        <div className="grid-4" style={{ marginBottom: 18 }}>
          <div className="kpi-card">
            <div className="kpi-label">SQLite Database</div>
            <div className="kpi-value mono">{health.db_size_kb} KB</div>
            <div className="kpi-sub">attendance.db</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Fernet Encryption Key</div>
            <div className="kpi-value" style={{ color: '#067647', fontSize: 18 }}>
              {health.key_active ? 'Active' : 'Missing'}
            </div>
            <div className="kpi-sub">biometric.key</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">LBP Anti-Spoof Model</div>
            <div className="kpi-value" style={{ fontSize: 18 }}>
              {health.lbp_trained ? 'Trained' : 'Untrained'}
            </div>
            <div className="kpi-sub">{health.device}</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Process Memory (RSS)</div>
            <div className="kpi-value mono">{health.rss_memory_mb} MB</div>
            <div className="kpi-sub">Raw photos disabled</div>
          </div>
        </div>
      )}

      <div className="card">
        <div className="tabs">
          <button className={`tab-btn ${tab === 'thresh' ? 'active' : ''}`} onClick={() => setTab('thresh')}>
            Thresholds & Data Retention
          </button>
          <button className={`tab-btn ${tab === 'users' ? 'active' : ''}`} onClick={() => setTab('users')}>
            User Accounts (RBAC)
          </button>
          <button className={`tab-btn ${tab === 'logs' ? 'active' : ''}`} onClick={() => setTab('logs')}>
            Security Audit Logs
          </button>
        </div>

        {tab === 'thresh' && (
          <div>
            <div className="grid-2">
              <div className="field">
                <label>Cosine Recognition Threshold: <span className="mono">{Number(settings.recognition_threshold).toFixed(2)}</span></label>
                <input
                  type="range"
                  min="0.35"
                  max="0.90"
                  step="0.01"
                  value={settings.recognition_threshold}
                  onChange={(e) => setSettings({ ...settings, recognition_threshold: Number(e.target.value) })}
                />
              </div>
              <div className="field">
                <label>Manual Review Threshold: <span className="mono">{Number(settings.review_threshold).toFixed(2)}</span></label>
                <input
                  type="range"
                  min="0.25"
                  max={settings.recognition_threshold}
                  step="0.01"
                  value={settings.review_threshold}
                  onChange={(e) => setSettings({ ...settings, review_threshold: Number(e.target.value) })}
                />
              </div>
              <div className="field">
                <label>Blink EAR Threshold: <span className="mono">{Number(settings.ear_threshold).toFixed(2)}</span></label>
                <input
                  type="range"
                  min="0.14"
                  max="0.30"
                  step="0.01"
                  value={settings.ear_threshold}
                  onChange={(e) => setSettings({ ...settings, ear_threshold: Number(e.target.value) })}
                />
              </div>
              <div className="field">
                <label>LBP Texture Threshold: <span className="mono">{Number(settings.lbp_threshold).toFixed(2)}</span></label>
                <input
                  type="range"
                  min="0.15"
                  max="0.85"
                  step="0.05"
                  value={settings.lbp_threshold}
                  onChange={(e) => setSettings({ ...settings, lbp_threshold: Number(e.target.value) })}
                />
              </div>
              <div className="field">
                <label>MTCNN Min Detection Prob: <span className="mono">{Number(settings.min_detection_prob).toFixed(2)}</span></label>
                <input
                  type="range"
                  min="0.60"
                  max="0.98"
                  step="0.01"
                  value={settings.min_detection_prob}
                  onChange={(e) => setSettings({ ...settings, min_detection_prob: Number(e.target.value) })}
                />
              </div>
              <div className="field">
                <label>Biometric Retention Period (Days)</label>
                <input
                  type="number"
                  className="input mono"
                  min={7}
                  max={730}
                  value={Math.round(settings.retention_days)}
                  onChange={(e) => setSettings({ ...settings, retention_days: Number(e.target.value) })}
                />
              </div>
            </div>

            <div style={{ display: 'flex', gap: 10, marginTop: 12 }}>
              <button className="btn btn-primary" onClick={handleSave}>
                <Save size={15} /> Save Persistent Settings
              </button>
              <button className="btn btn-danger" disabled={!isAdmin} onClick={handlePurge}>
                <Trash2 size={15} /> Enforce Retention Purge (Admin)
              </button>
            </div>
          </div>
        )}

        {tab === 'users' && (
          <div>
            {!isAdmin ? (
              <div className="alert alert-warn">Sign in as an Admin (`admin` / `ChangeMe123!`) to create new accounts.</div>
            ) : (
              <form onSubmit={handleCreateUser} className="grid-4" style={{ alignItems: 'end' }}>
                <div className="field" style={{ marginBottom: 0 }}>
                  <label>Username</label>
                  <input className="input" value={newUser.username} onChange={(e) => setNewUser({ ...newUser, username: e.target.value })} required />
                </div>
                <div className="field" style={{ marginBottom: 0 }}>
                  <label>Password</label>
                  <input type="password" className="input" value={newUser.password} onChange={(e) => setNewUser({ ...newUser, password: e.target.value })} required />
                </div>
                <div className="field" style={{ marginBottom: 0 }}>
                  <label>Role</label>
                  <select className="select" value={newUser.role} onChange={(e) => setNewUser({ ...newUser, role: e.target.value })}>
                    <option value="operator">operator</option>
                    <option value="admin">admin</option>
                  </select>
                </div>
                <button className="btn btn-primary" type="submit">
                  <UserPlus size={15} /> Create Account
                </button>
              </form>
            )}
          </div>
        )}

        {tab === 'logs' && (
          <div>
            {!isAdmin ? (
              <div className="alert alert-warn">Sign in as an Admin to inspect security audit logs.</div>
            ) : (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Time (UTC)</th>
                      <th>Actor</th>
                      <th>Role</th>
                      <th>Action</th>
                      <th>Target</th>
                      <th>Details</th>
                    </tr>
                  </thead>
                  <tbody>
                    {logs.map((l) => (
                      <tr key={l.id}>
                        <td className="mono" style={{ fontSize: 12 }}>{l.timestamp}</td>
                        <td>{l.actor}</td>
                        <td><span className="pill pill-neutral">{l.role}</span></td>
                        <td className="mono" style={{ fontSize: 12 }}>{l.action}</td>
                        <td className="mono" style={{ fontSize: 12 }}>{l.target_id || '—'}</td>
                        <td style={{ fontSize: 12.5 }}>{l.details}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};

