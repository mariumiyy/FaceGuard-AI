import React, { useEffect, useState } from 'react';
import { Download, ClipboardList, Check, X } from 'lucide-react';
import { apiFetch, AuthUser, downloadCsv } from '../api';
import { useToast } from '../components/ToastContext';

interface RecordsPageProps {
  user: AuthUser;
  onOpenLogin: () => void;
}

export const RecordsPage: React.FC<RecordsPageProps> = ({ user, onOpenLogin }) => {
  const toast = useToast();
  const [tab, setTab] = useState<'records' | 'reviews'>('records');
  const [course, setCourse] = useState('ALL');
  const [student, setStudent] = useState('');
  const [status, setStatus] = useState('ALL');
  const [dateFrom, setDateFrom] = useState('');
  const [dateTo, setDateTo] = useState('');

  const [courses, setCourses] = useState<string[]>([]);
  const [records, setRecords] = useState<any[]>([]);
  const [reviews, setReviews] = useState<any[]>([]);

  const isAdmin = user.authenticated && user.role === 'admin';

  const loadRecords = async () => {
    const qs = new URLSearchParams({
      course,
      student,
      status,
      ...(dateFrom ? { date_from: dateFrom } : {}),
      ...(dateTo ? { date_to: dateTo } : {}),
    });
    const res = await apiFetch(`/api/attendance?${qs.toString()}`);
    setRecords(res.records || []);
  };

  const loadReviews = async () => {
    const res = await apiFetch('/api/reviews?status=PENDING');
    setReviews(res.reviews || []);
  };

  useEffect(() => {
    apiFetch('/api/courses')
      .then((r) => setCourses((r.courses || []).map((c: any) => c.course_code)))
      .catch(() => {});
  }, []);

  useEffect(() => {
    loadRecords().catch(() => {});
    loadReviews().catch(() => {});
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [course, student, status, dateFrom, dateTo]);

  const handleCorrect = async (id: number, newStatus: string) => {
    try {
      await apiFetch(`/api/attendance/${id}`, {
        method: 'PATCH',
        body: JSON.stringify({ status: newStatus, notes: 'Updated by Admin in Records view' }),
      });
      toast.success('Attendance Updated', `Record #${id} changed to ${newStatus}.`);
      loadRecords();
    } catch (e: any) {
      toast.error('Update Failed', e.message);
    }
  };

  const handleResolveReview = async (id: number, decision: 'APPROVED' | 'REJECTED') => {
    try {
      const res = await apiFetch(`/api/reviews/${id}/resolve`, {
        method: 'POST',
        body: JSON.stringify({ decision, notes: 'Resolved by Admin' }),
      });
      toast.success(`Review ${decision}`, res.message);
      loadReviews();
      loadRecords();
    } catch (e: any) {
      toast.error('Review Action Failed', e.message);
    }
  };

  const handleExport = async () => {
    try {
      const qs = new URLSearchParams({
        course,
        student,
        status,
        ...(dateFrom ? { date_from: dateFrom } : {}),
        ...(dateTo ? { date_to: dateTo } : {}),
      });
      await downloadCsv(`/api/attendance/export?${qs.toString()}`, `attendance_${new Date().toISOString().slice(0, 10)}.csv`);
      toast.success('CSV Exported', 'Attendance report downloaded and logged in audit trail.');
    } catch (e: any) {
      toast.error('Export Failed', e.message);
    }
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>Attendance Records & Manual Review Queue</h1>
          <p>Search and filter attendance history, correct entries, resolve flagged matches, and export CSV reports.</p>
        </div>
        {isAdmin ? (
          <button className="btn btn-primary" onClick={handleExport}>
            <Download size={15} /> Export Filtered CSV
          </button>
        ) : (
          <button className="btn" onClick={onOpenLogin}>
            Admin Sign In to Edit / Export
          </button>
        )}
      </div>

      <div className="card">
        <div className="tabs">
          <button className={`tab-btn ${tab === 'records' ? 'active' : ''}`} onClick={() => setTab('records')}>
            Attendance History ({records.length})
          </button>
          <button className={`tab-btn ${tab === 'reviews' ? 'active' : ''}`} onClick={() => setTab('reviews')}>
            Manual Review Queue ({reviews.length})
          </button>
        </div>

        {tab === 'records' ? (
          <>
            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(5, minmax(0, 1fr))', gap: 10, marginBottom: 14 }}>
              <select className="select" value={course} onChange={(e) => setCourse(e.target.value)}>
                <option value="ALL">All Courses</option>
                {courses.map((c) => (
                  <option key={c} value={c}>
                    {c}
                  </option>
                ))}
              </select>
              <input
                className="input"
                placeholder="Search ID or Name..."
                value={student}
                onChange={(e) => setStudent(e.target.value)}
              />
              <select className="select" value={status} onChange={(e) => setStatus(e.target.value)}>
                <option value="ALL">All Statuses</option>
                <option value="PRESENT">PRESENT</option>
                <option value="LATE">LATE</option>
                <option value="ABSENT">ABSENT</option>
                <option value="EXCUSED">EXCUSED</option>
              </select>
              <input type="date" className="input" value={dateFrom} onChange={(e) => setDateFrom(e.target.value)} />
              <input type="date" className="input" value={dateTo} onChange={(e) => setDateTo(e.target.value)} />
            </div>

            {records.length === 0 ? (
              <div className="alert alert-info">
                <ClipboardList size={16} /> No attendance records match the current filters.
              </div>
            ) : (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>ID</th>
                      <th>Date</th>
                      <th>Student ID</th>
                      <th>Name</th>
                      <th>Course</th>
                      <th>Session</th>
                      <th>Cosine</th>
                      <th>Liveness</th>
                      <th>Status</th>
                      {isAdmin && <th>Correct</th>}
                    </tr>
                  </thead>
                  <tbody>
                    {records.map((r) => (
                      <tr key={r.id}>
                        <td className="mono">#{r.id}</td>
                        <td className="mono">{r.attendance_date}</td>
                        <td className="mono">{r.student_id}</td>
                        <td style={{ fontWeight: 500 }}>{r.student_name}</td>
                        <td>{r.course}</td>
                        <td>{r.session_label}</td>
                        <td className="mono">{Number(r.confidence).toFixed(3)}</td>
                        <td>{r.liveness_method}</td>
                        <td>
                          <span
                            className={`pill ${
                              r.status === 'PRESENT' ? 'pill-ok' : r.status === 'ABSENT' ? 'pill-err' : 'pill-warn'
                            }`}
                          >
                            {r.status}
                          </span>
                        </td>
                        {isAdmin && (
                          <td>
                            <select
                              className="select"
                              style={{ padding: '4px 6px', fontSize: 12, width: 105 }}
                              value={r.status}
                              onChange={(e) => handleCorrect(r.id, e.target.value)}
                            >
                              <option value="PRESENT">PRESENT</option>
                              <option value="LATE">LATE</option>
                              <option value="ABSENT">ABSENT</option>
                              <option value="EXCUSED">EXCUSED</option>
                            </select>
                          </td>
                        )}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </>
        ) : (
          <>
            {reviews.length === 0 ? (
              <div className="alert alert-ok">No uncertain matches pending manual review.</div>
            ) : (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Review #</th>
                      <th>Candidate</th>
                      <th>Course / Session</th>
                      <th>Similarity</th>
                      <th>Captured At</th>
                      <th>Notes</th>
                      <th>Action</th>
                    </tr>
                  </thead>
                  <tbody>
                    {reviews.map((rev) => (
                      <tr key={rev.id}>
                        <td className="mono">#{rev.id}</td>
                        <td>
                          <strong>{rev.candidate_name}</strong>
                          <div className="mono" style={{ fontSize: 11.5, color: '#667085' }}>
                            {rev.candidate_student_id || '—'}
                          </div>
                        </td>
                        <td>
                          {rev.course} · {rev.session_label}
                        </td>
                        <td className="mono">{Number(rev.similarity_score).toFixed(4)}</td>
                        <td className="mono" style={{ fontSize: 12 }}>
                          {rev.capture_timestamp}
                        </td>
                        <td style={{ fontSize: 12.5 }}>{rev.notes}</td>
                        <td>
                          {isAdmin ? (
                            <div style={{ display: 'flex', gap: 6 }}>
                              <button
                                className="btn btn-primary btn-sm"
                                onClick={() => handleResolveReview(rev.id, 'APPROVED')}
                              >
                                <Check size={13} /> Approve
                              </button>
                              <button
                                className="btn btn-danger btn-sm"
                                onClick={() => handleResolveReview(rev.id, 'REJECTED')}
                              >
                                <X size={13} /> Reject
                              </button>
                            </div>
                          ) : (
                            <span className="pill pill-neutral">Admin Required</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </>
        )}
      </div>
    </div>
  );
};

