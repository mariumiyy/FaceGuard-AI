import React, { useEffect, useState } from 'react';
import { BarChart, Bar, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid } from 'recharts';
import { Users, CheckCircle2, AlertTriangle, ShieldCheck, ArrowRight } from 'lucide-react';
import { apiFetch } from '../api';
import { useToast } from '../components/ToastContext';

interface DashboardPageProps {
  onNavigate: (page: string) => void;
}

export const DashboardPage: React.FC<DashboardPageProps> = ({ onNavigate }) => {
  const toast = useToast();
  const today = new Date().toISOString().slice(0, 10);
  const [dateFilter, setDateFilter] = useState(today);
  const [courseFilter, setCourseFilter] = useState('ALL');
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);

  const load = async () => {
    setLoading(true);
    try {
      const res = await apiFetch(
        `/api/dashboard?attendance_date=${encodeURIComponent(dateFilter)}&course=${encodeURIComponent(courseFilter)}`
      );
      setData(res);
    } catch (e: any) {
      toast.error('Failed to Load Dashboard', e.message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [dateFilter, courseFilter]);

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>Overview Dashboard</h1>
          <p>Real-time attendance summary, biometric security status, and pending manual reviews.</p>
        </div>
        <div style={{ display: 'flex', gap: 10, alignItems: 'center' }}>
          <input
            type="date"
            className="input"
            style={{ width: 155 }}
            value={dateFilter}
            onChange={(e) => setDateFilter(e.target.value)}
          />
          <select
            className="select"
            style={{ width: 165 }}
            value={courseFilter}
            onChange={(e) => setCourseFilter(e.target.value)}
          >
            <option value="ALL">All Courses</option>
            {(data?.courses || []).map((c: any) => (
              <option key={c.course_code} value={c.course_code}>
                {c.course_code}
              </option>
            ))}
          </select>
        </div>
      </div>

      {loading && !data && <div className="card">Loading dashboard metrics...</div>}

      {data && (
        <>
          <div className="grid-4" style={{ marginBottom: 18 }}>
            <div className="kpi-card">
              <div className="kpi-label">Enrolled Students</div>
              <div className="kpi-value">{data.total_enrolled}</div>
              <div className="kpi-sub">{data.counts.templates} encrypted templates active</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Present Today</div>
              <div className="kpi-value" style={{ color: '#067647' }}>
                {data.present_count}
              </div>
              <div className="kpi-sub">{data.attendance_pct}% attendance rate</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Absent / Unmarked</div>
              <div className="kpi-value" style={{ color: data.absent_count > 0 ? '#b42318' : '#101828' }}>
                {data.absent_count}
              </div>
              <div className="kpi-sub">Date: {data.date}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Pending Manual Reviews</div>
              <div className="kpi-value" style={{ color: data.counts.pending_reviews > 0 ? '#b54708' : '#101828' }}>
                {data.counts.pending_reviews}
              </div>
              <div className="kpi-sub">Uncertain similarity band</div>
            </div>
          </div>

          <div className="grid-2">
            <div className="card">
              <div className="card-header">
                <h2 className="card-title">
                  <CheckCircle2 size={16} /> Course Attendance Breakdown
                </h2>
                <span className="pill pill-neutral">{data.courses.length} course(s)</span>
              </div>
              {data.course_stats.length > 0 ? (
                <div style={{ width: '100%', height: 240 }}>
                  <ResponsiveContainer>
                    <BarChart data={data.course_stats} layout="vertical" margin={{ left: 12, right: 16 }}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#e4e7ec" horizontal={false} />
                      <XAxis type="number" domain={[0, 100]} unit="%" tick={{ fontSize: 12, fill: '#475467' }} />
                      <YAxis type="category" dataKey="course" width={90} tick={{ fontSize: 12, fill: '#101828' }} />
                      <Tooltip />
                      <Bar dataKey="present_pct" name="Present %" stackId="a" fill="#166534" radius={[0, 3, 3, 0]} />
                      <Bar dataKey="absent_pct" name="Absent %" stackId="a" fill="#e4e7ec" />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="alert alert-info">
                  No courses or enrolled students yet. Enroll your first student to populate attendance analytics.
                </div>
              )}
            </div>

            <div className="card">
              <div className="card-header">
                <h2 className="card-title">
                  <ShieldCheck size={16} /> Pipeline & Security Status
                </h2>
                <span className="pill pill-ok">{data.device}</span>
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                <div className="alert alert-info" style={{ marginBottom: 0 }}>
                  <Users size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                  <div>
                    <strong>Recognition Engine:</strong> MTCNN + FaceNet (512-D) · Accept &ge;{' '}
                    <span className="mono">{Number(data.thresholds.recognition_threshold).toFixed(2)}</span> · Review &ge;{' '}
                    <span className="mono">{Number(data.thresholds.review_threshold).toFixed(2)}</span>
                  </div>
                </div>
                <div className={`alert ${data.lbp_trained ? 'alert-ok' : 'alert-warn'}`} style={{ marginBottom: 0 }}>
                  <ShieldCheck size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                  <div>
                    <strong>Anti-Spoofing Gate:</strong> Adaptive EAR Blink + LBP Texture Classifier (
                    {data.lbp_trained ? 'Trained & Active' : 'Untrained'}).
                  </div>
                </div>
                <div className="alert alert-info" style={{ marginBottom: 0 }}>
                  <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
                  <div>
                    <strong>Privacy-by-Design:</strong> {data.counts.templates} Fernet-encrypted template(s) stored; raw
                    photos never saved. Retention: {Math.round(data.thresholds.retention_days)} days.
                  </div>
                </div>
              </div>

              <div style={{ display: 'flex', gap: 8, marginTop: 14, flexWrap: 'wrap' }}>
                <button className="btn btn-primary btn-sm" onClick={() => onNavigate('enroll')}>
                  Enroll Student <ArrowRight size={14} />
                </button>
                <button className="btn btn-sm" onClick={() => onNavigate('scanner')}>
                  Open Live Scanner <ArrowRight size={14} />
                </button>
                <button className="btn btn-sm" onClick={() => onNavigate('records')}>
                  Attendance Records <ArrowRight size={14} />
                </button>
              </div>
            </div>
          </div>

          <div className="card">
            <div className="card-header">
              <h2 className="card-title">Recent Attendance Activity</h2>
              <button className="btn btn-sm" onClick={() => onNavigate('records')}>
                View All
              </button>
            </div>
            {data.recent_attendance.length === 0 ? (
              <p style={{ color: '#667085', margin: 0 }}>
                No attendance records yet. Run a live scan to record verified attendance.
              </p>
            ) : (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Date</th>
                      <th>Student ID</th>
                      <th>Name</th>
                      <th>Course</th>
                      <th>Session</th>
                      <th>Similarity</th>
                      <th>Liveness</th>
                      <th>Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.recent_attendance.map((r: any) => (
                      <tr key={r.id}>
                        <td className="mono">{r.attendance_date}</td>
                        <td className="mono">{r.student_id}</td>
                        <td>{r.student_name}</td>
                        <td>{r.course}</td>
                        <td>{r.session_label}</td>
                        <td className="mono">{Number(r.confidence).toFixed(3)}</td>
                        <td>{r.liveness_method}</td>
                        <td>
                          <span className={`pill ${r.status === 'PRESENT' ? 'pill-ok' : 'pill-warn'}`}>
                            {r.status}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </>
      )}
    </div>
  );
};

