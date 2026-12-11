import React, { useEffect, useState } from 'react';
import { Trash2, Plus, ShieldOff } from 'lucide-react';
import { apiFetch, AuthUser } from '../api';
import { useToast } from '../components/ToastContext';

interface StudentsPageProps {
  user: AuthUser;
  onOpenLogin: () => void;
}

export const StudentsPage: React.FC<StudentsPageProps> = ({ user, onOpenLogin }) => {
  const toast = useToast();
  const [tab, setTab] = useState<'roster' | 'courses' | 'consents'>('roster');
  const [students, setStudents] = useState<any[]>([]);
  const [courses, setCourses] = useState<any[]>([]);
  const [consents, setConsents] = useState<any[]>([]);
  const [query, setQuery] = useState('');

  const [courseCode, setCourseCode] = useState('');
  const [courseName, setCourseName] = useState('');
  const [instructor, setInstructor] = useState('');

  const isAdmin = user.authenticated && user.role === 'admin';

  const loadAll = async () => {
    const [s, c, cn] = await Promise.all([
      apiFetch('/api/students'),
      apiFetch('/api/courses'),
      apiFetch('/api/consents'),
    ]);
    setStudents(s.students || []);
    setCourses(c.courses || []);
    setConsents(cn.consents || []);
  };

  useEffect(() => {
    loadAll().catch(() => {});
  }, []);

  const filtered = students.filter(
    (s) =>
      !query.trim() ||
      s.student_id.toLowerCase().includes(query.toLowerCase()) ||
      s.full_name.toLowerCase().includes(query.toLowerCase()) ||
      s.course.toLowerCase().includes(query.toLowerCase())
  );

  const handleDeleteTemplate = async (sid: string) => {
    try {
      await apiFetch(`/api/students/${encodeURIComponent(sid)}/template`, { method: 'DELETE' });
      toast.success('Biometric Template Wiped', `Encrypted template removed and consent revoked for ${sid}.`);
      loadAll();
    } catch (e: any) {
      toast.error('Deletion Failed', e.message);
    }
  };

  const handleDeleteStudent = async (sid: string) => {
    if (!window.confirm(`Permanently delete student ${sid} and all attendance/biometric records?`)) return;
    try {
      await apiFetch(`/api/students/${encodeURIComponent(sid)}`, { method: 'DELETE' });
      toast.success('Student Deleted', `Removed ${sid} and cascaded all linked records.`);
      loadAll();
    } catch (e: any) {
      toast.error('Deletion Failed', e.message);
    }
  };

  const handleAddCourse = async (e: React.FormEvent) => {
    e.preventDefault();
    try {
      await apiFetch('/api/courses', {
        method: 'POST',
        body: JSON.stringify({ course_code: courseCode, course_name: courseName, instructor }),
      });
      const savedCode = courseCode;
      setCourseCode('');
      setCourseName('');
      setInstructor('');
      toast.success('Course Saved', `${savedCode} added to course catalog.`);
      loadAll();
    } catch (err: any) {
      toast.error('Could Not Save Course', err.message);
    }
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>Student Management & Privacy Controls</h1>
          <p>Directory of enrolled students, course catalog, informed consent ledger, and right-to-deletion controls.</p>
        </div>
        {!isAdmin && (
          <button className="btn" onClick={onOpenLogin}>
            Admin Sign In for Deletion
          </button>
        )}
      </div>

      <div className="card">
        <div className="tabs">
          <button className={`tab-btn ${tab === 'roster' ? 'active' : ''}`} onClick={() => setTab('roster')}>
            Enrolled Students ({students.length})
          </button>
          <button className={`tab-btn ${tab === 'courses' ? 'active' : ''}`} onClick={() => setTab('courses')}>
            Courses ({courses.length})
          </button>
          <button className={`tab-btn ${tab === 'consents' ? 'active' : ''}`} onClick={() => setTab('consents')}>
            Consent Ledger ({consents.length})
          </button>
        </div>

        {tab === 'roster' && (
          <>
            <input
              className="input"
              placeholder="Search by Student ID, Full Name, or Course..."
              style={{ maxWidth: 360, marginBottom: 14 }}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            {filtered.length === 0 ? (
              <div className="alert alert-info">No enrolled students match your search.</div>
            ) : (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Student ID</th>
                      <th>Full Name</th>
                      <th>Course</th>
                      <th>Samples</th>
                      <th>Template</th>
                      <th>Updated</th>
                      {isAdmin && <th>Privacy Deletion</th>}
                    </tr>
                  </thead>
                  <tbody>
                    {filtered.map((s) => (
                      <tr key={s.student_id}>
                        <td className="mono">{s.student_id}</td>
                        <td style={{ fontWeight: 600 }}>{s.full_name}</td>
                        <td>{s.course}</td>
                        <td className="mono">{s.num_samples}</td>
                        <td>
                          <span className={`pill ${s.has_template ? 'pill-ok' : 'pill-warn'}`}>
                            {s.has_template ? 'Encrypted Active' : 'Revoked / None'}
                          </span>
                        </td>
                        <td className="mono" style={{ fontSize: 12 }}>{s.updated_at}</td>
                        {isAdmin && (
                          <td>
                            <div style={{ display: 'flex', gap: 6 }}>
                              <button
                                className="btn btn-sm"
                                title="Delete biometric template only"
                                disabled={!s.has_template}
                                onClick={() => handleDeleteTemplate(s.student_id)}
                              >
                                <ShieldOff size={13} /> Wipe Template
                              </button>
                              <button
                                className="btn btn-sm btn-danger"
                                title="Delete student & all records"
                                onClick={() => handleDeleteStudent(s.student_id)}
                              >
                                <Trash2 size={13} /> Delete All
                              </button>
                            </div>
                          </td>
                        )}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </>
        )}

        {tab === 'courses' && (
          <div>
            <form onSubmit={handleAddCourse} className="grid-4" style={{ alignItems: 'end', marginBottom: 16 }}>
              <div className="field" style={{ marginBottom: 0 }}>
                <label>Course Code</label>
                <input className="input" placeholder="e.g., CS-401" value={courseCode} onChange={(e) => setCourseCode(e.target.value)} required />
              </div>
              <div className="field" style={{ marginBottom: 0 }}>
                <label>Course Title</label>
                <input className="input" placeholder="Artificial Intelligence" value={courseName} onChange={(e) => setCourseName(e.target.value)} required />
              </div>
              <div className="field" style={{ marginBottom: 0 }}>
                <label>Instructor</label>
                <input className="input" placeholder="Dr. Sara Ahmed" value={instructor} onChange={(e) => setInstructor(e.target.value)} />
              </div>
              <button className="btn btn-primary" type="submit">
                <Plus size={15} /> Save Course
              </button>
            </form>
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Code</th>
                    <th>Course Name</th>
                    <th>Instructor</th>
                    <th>Created</th>
                  </tr>
                </thead>
                <tbody>
                  {courses.map((c) => (
                    <tr key={c.course_code}>
                      <td className="mono">{c.course_code}</td>
                      <td style={{ fontWeight: 500 }}>{c.course_name}</td>
                      <td>{c.instructor || '—'}</td>
                      <td className="mono" style={{ fontSize: 12 }}>{c.created_at}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}

        {tab === 'consents' && (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>ID</th>
                  <th>Student ID</th>
                  <th>Consent</th>
                  <th>Granted At</th>
                  <th>Revoked At</th>
                </tr>
              </thead>
              <tbody>
                {consents.map((c) => (
                  <tr key={c.id}>
                    <td className="mono">#{c.id}</td>
                    <td className="mono">{c.student_id}</td>
                    <td><span className="pill pill-ok">{c.consent_given ? 'Granted' : 'No'}</span></td>
                    <td className="mono" style={{ fontSize: 12 }}>{c.consent_timestamp}</td>
                    <td className="mono" style={{ fontSize: 12 }}>{c.revoked_at || '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};

