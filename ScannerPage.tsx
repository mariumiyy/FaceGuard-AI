import React, { useEffect, useRef, useState } from 'react';
import { ScanFace, Upload, ShieldCheck, CheckCircle2 } from 'lucide-react';
import { apiFetch } from '../api';
import { LiveCamera, LiveCameraHandle } from '../components/LiveCamera';
import { useToast } from '../components/ToastContext';

export const ScannerPage: React.FC = () => {
  const toast = useToast();
  const camRef = useRef<LiveCameraHandle | null>(null);
  const today = new Date().toISOString().slice(0, 10);

  const [markAttendance, setMarkAttendance] = useState(true);
  const [course, setCourse] = useState('BSCS-AI');
  const [courses, setCourses] = useState<string[]>([]);
  const [sessionLabel, setSessionLabel] = useState('Lecture-01');
  const [attDate, setAttDate] = useState(today);
  const [livenessMode, setLivenessMode] = useState('combined');

  const [recThresh, setRecThresh] = useState(0.64);
  const [revThresh, setRevThresh] = useState(0.48);

  const [tab, setTab] = useState<'webcam' | 'upload'>('webcam');
  const [scanning, setScanning] = useState(false);
  const [progress, setProgress] = useState<number | null>(null);
  const [hudText, setHudText] = useState('SCANNER READY');

  const [result, setResult] = useState<any>(null);

  const announceScanResult = (res: any) => {
    if (res.mode === 'attendance') {
      if (res.liveness && !res.liveness.passed) {
        toast.error('Attendance Blocked — Liveness Failed', res.liveness.reason);
        return;
      }
      const marked = (res.outcomes || []).filter((o: any) => o.action === 'MARKED');
      const dups = (res.outcomes || []).filter((o: any) => o.action === 'DUPLICATE_PREVENTED');
      const reviews = (res.outcomes || []).filter((o: any) => o.action === 'FLAGGED_FOR_REVIEW');
      const unknowns = (res.outcomes || []).filter((o: any) => o.action === 'REJECTED_UNKNOWN');

      if (marked.length > 0) {
        const names = marked.map((m: any) => m.student_name).join(', ');
        toast.success('Attendance Marked', `${names} recorded for ${course} (${sessionLabel}).`);
      } else if (dups.length > 0) {
        toast.info('Already Marked', dups[0].message);
      } else if (reviews.length > 0) {
        toast.warning('Flagged for Manual Review', reviews[0].message);
      } else if (unknowns.length > 0) {
        toast.warning('Unknown Person Rejected', unknowns[0].message);
      } else {
        toast.warning('No Face Detected', 'Ensure good lighting and look directly at the camera.');
      }
    } else {
      const n = res.faces_detected || 0;
      if (n === 0) toast.warning('No Faces Detected', 'Try better lighting or move closer to the camera.');
      else toast.success('Recognition Preview Complete', `Detected ${n} face(s) in frame.`);
    }
  };

  useEffect(() => {
    apiFetch('/api/settings')
      .then((s) => {
        if (s.recognition_threshold) setRecThresh(Number(s.recognition_threshold));
        if (s.review_threshold) setRevThresh(Number(s.review_threshold));
      })
      .catch(() => {});
    apiFetch('/api/courses')
      .then((c) => {
        const list = (c.courses || []).map((x: any) => x.course_code);
        setCourses(list);
        if (list.length > 0) setCourse(list[0]);
      })
      .catch(() => {});
  }, []);

  const handleLiveScan = async () => {
    setResult(null);
    setScanning(true);
    setProgress(0);
    try {
      const count = markAttendance ? 20 : 4;
      const interval = markAttendance ? 85 : 70;
      setHudText(markAttendance ? 'BLINK NATURALLY ONCE...' : 'CAPTURING PREVIEW...');
      const frames = await camRef.current?.captureBurst(count, interval, (i, total) => {
        setProgress(i / total);
        setHudText(
          markAttendance
            ? `BLINK NATURALLY ONCE (${i}/${total})`
            : `CAPTURING PREVIEW (${i}/${total})`
        );
      });

      if (!frames || frames.length === 0) {
        toast.error('Webcam Unavailable', 'Click Start Camera and allow webcam permissions.');
        return;
      }

      setHudText('VERIFYING LIVENESS & IDENTITY...');
      const res = await apiFetch('/api/recognize/scan', {
        method: 'POST',
        body: JSON.stringify({
          frames_b64: frames,
          mark_attendance: markAttendance,
          course: course.trim() || 'BSCS-AI',
          session_label: sessionLabel.trim() || 'Lecture-01',
          attendance_date: attDate,
          liveness_mode: livenessMode,
          recognition_threshold: recThresh,
          review_threshold: revThresh,
        }),
      });
      setResult(res);
      announceScanResult(res);
    } catch (e: any) {
      toast.error('Scan Failed', e.message);
    } finally {
      setScanning(false);
      setProgress(null);
      setHudText('SCANNER READY');
    }
  };

  const handleUploadScan = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;
    setResult(null);
    setScanning(true);

    try {
      const fd = new FormData();
      for (const f of Array.from(files)) fd.append('files', f);
      fd.append('mark_attendance', String(markAttendance));
      fd.append('course', course.trim() || 'BSCS-AI');
      fd.append('session_label', sessionLabel.trim() || 'Lecture-01');
      fd.append('attendance_date', attDate);
      fd.append('liveness_mode', livenessMode);
      fd.append('recognition_threshold', String(recThresh));
      fd.append('review_threshold', String(revThresh));

      const res = await apiFetch('/api/recognize/upload', { method: 'POST', body: fd });
      setResult(res);
      announceScanResult(res);
    } catch (err: any) {
      toast.error('Upload Scan Failed', err.message);
    } finally {
      setScanning(false);
      e.target.value = '';
    }
  };

  const matchedCnt = (result?.outcomes || []).filter((o: any) => o.status === 'MATCHED').length;
  const markedCnt = (result?.outcomes || []).filter((o: any) => o.action === 'MARKED').length;

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>Live Face Recognition & Attendance Scanner</h1>
          <p>4-stage pipeline: Face Detection → FaceNet Recognition → Liveness Gate → Duplicate-Safe Attendance.</p>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h2 className="card-title">
            <ShieldCheck size={16} /> 1. Session & Verification Settings
          </h2>
          <div style={{ display: 'flex', gap: 8 }}>
            <button
              className={`btn btn-sm ${markAttendance ? 'btn-primary' : ''}`}
              onClick={() => setMarkAttendance(true)}
            >
              Mark Attendance (Liveness Gate)
            </button>
            <button
              className={`btn btn-sm ${!markAttendance ? 'btn-primary' : ''}`}
              onClick={() => setMarkAttendance(false)}
            >
              Recognition Preview Only
            </button>
          </div>
        </div>

        <div className="grid-4">
          <div className="field">
            <label>Course Code</label>
            <input
              className="input"
              list="course-list"
              value={course}
              onChange={(e) => setCourse(e.target.value)}
            />
            <datalist id="course-list">
              {courses.map((c) => (
                <option key={c} value={c} />
              ))}
            </datalist>
          </div>
          <div className="field">
            <label>Session Label</label>
            <input className="input" value={sessionLabel} onChange={(e) => setSessionLabel(e.target.value)} />
          </div>
          <div className="field">
            <label>Attendance Date</label>
            <input type="date" className="input" value={attDate} onChange={(e) => setAttDate(e.target.value)} />
          </div>
          <div className="field">
            <label>Liveness Strategy</label>
            <select
              className="select"
              value={livenessMode}
              onChange={(e) => setLivenessMode(e.target.value)}
              disabled={!markAttendance}
            >
              <option value="combined">Combined (Blink + LBP Texture)</option>
              <option value="blink_only">Blink Detection Only (EAR)</option>
              <option value="lbp_only">LBP Texture Only (Single Photo OK)</option>
            </select>
          </div>
        </div>

        <div className="grid-2" style={{ marginTop: 4 }}>
          <div className="field" style={{ marginBottom: 0 }}>
            <label>
              Recognition Accept Threshold: <span className="mono">{recThresh.toFixed(2)}</span>
            </label>
            <input
              type="range"
              min="0.35"
              max="0.90"
              step="0.01"
              value={recThresh}
              onChange={(e) => {
                const v = Number(e.target.value);
                setRecThresh(v);
                if (revThresh > v) setRevThresh(v);
              }}
            />
          </div>
          <div className="field" style={{ marginBottom: 0 }}>
            <label>
              Manual Review Threshold: <span className="mono">{revThresh.toFixed(2)}</span>
            </label>
            <input
              type="range"
              min="0.25"
              max={recThresh}
              step="0.01"
              value={revThresh}
              onChange={(e) => setRevThresh(Number(e.target.value))}
            />
          </div>
        </div>
      </div>

      <div className="card">
        <div className="card-header">
          <h2 className="card-title">
            <ScanFace size={16} /> 2. Camera Feed or Classroom Photo / Video
          </h2>
        </div>

        <div className="tabs">
          <button className={`tab-btn ${tab === 'webcam' ? 'active' : ''}`} onClick={() => setTab('webcam')}>
            Live Webcam Scan
          </button>
          <button className={`tab-btn ${tab === 'upload' ? 'active' : ''}`} onClick={() => setTab('upload')}>
            Upload Class Photo / Video
          </button>
        </div>

        {tab === 'webcam' ? (
          <div className="grid-2">
            <div>
              <LiveCamera ref={camRef} hudTitle={hudText} hudRight={livenessMode} progress={progress} />
            </div>
            <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
              <div className="alert alert-info" style={{ marginBottom: 0 }}>
                Click <strong>Live Scan & Mark Attendance</strong> below. Look at the camera and{' '}
                <strong>blink naturally once</strong> during the 1.7-second scan. The sharpest eyes-open frame is
                selected automatically for FaceNet recognition.
              </div>
              <button className="btn btn-primary" onClick={handleLiveScan} disabled={scanning}>
                <ScanFace size={16} />
                {scanning
                  ? 'Scanning & Verifying...'
                  : markAttendance
                  ? 'Live Scan & Mark Attendance (1.7s)'
                  : 'Capture & Recognize Preview'}
              </button>
            </div>
          </div>
        ) : (
          <div>
            <div className="alert alert-info">
              Upload a multi-face classroom photo (`.jpg`/`.png`) or short video clip (`.mp4`/`.avi`/`.mov`). Single
              static photos automatically use LBP Texture anti-spoofing when marking attendance.
            </div>
            <label className="btn btn-primary" style={{ cursor: 'pointer' }}>
              <Upload size={16} />
              {scanning ? 'Processing Upload...' : 'Upload Class Photo or Video'}
              <input
                type="file"
                accept="image/png,image/jpeg,video/mp4,video/avi,video/quicktime"
                multiple
                style={{ display: 'none' }}
                onChange={handleUploadScan}
                disabled={scanning}
              />
            </label>
          </div>
        )}
      </div>

      {result && (
        <div className="card page-animate">
          <div className="card-header">
            <h2 className="card-title">
              <CheckCircle2 size={16} /> 4-Stage Verification Output
            </h2>
            <span className="pill pill-neutral mono">Frame #{result.reference_frame_index + 1}</span>
          </div>

          {result.mode_note && <div className="alert alert-info">{result.mode_note}</div>}

          <div className="grid-4" style={{ marginBottom: 16 }}>
            <div className="kpi-card">
              <div className="kpi-label">1. Face Detection</div>
              <div className="kpi-value">{result.faces_detected}</div>
              <div className="kpi-sub">MTCNN aligned</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">2. Face Recognition</div>
              <div className="kpi-value">{matchedCnt}</div>
              <div className="kpi-sub">Cosine &ge; {recThresh.toFixed(2)}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">3. Liveness Gate</div>
              <div style={{ marginTop: 4 }}>
                {result.liveness ? (
                  <span className={`pill ${result.liveness.passed ? 'pill-ok' : 'pill-err'}`}>
                    {result.liveness.status}
                  </span>
                ) : (
                  <span className="pill pill-neutral">PREVIEW ONLY</span>
                )}
              </div>
              <div className="kpi-sub">
                {result.liveness ? `${result.liveness.processing_time_ms} ms` : 'Liveness skipped'}
              </div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">4. Attendance Marked</div>
              <div className="kpi-value" style={{ color: '#067647' }}>
                {markedCnt}
              </div>
              <div className="kpi-sub">
                {course} · {sessionLabel}
              </div>
            </div>
          </div>

          {result.liveness && (
            <div className={`alert ${result.liveness.passed ? 'alert-ok' : 'alert-err'}`}>
              <strong>{result.liveness.passed ? 'Liveness Verified:' : 'Attendance Blocked (Spoof/Liveness):'}</strong>{' '}
              {result.liveness.reason}
            </div>
          )}

          <div className="grid-2">
            <div>
              <img
                src={result.annotated_image_b64}
                alt="Annotated Scanner Output"
                style={{ width: '100%', borderRadius: 8, border: '1px solid #e4e7ec' }}
              />
            </div>
            <div>
              {result.outcomes.length === 0 ? (
                <div className="alert alert-warn">No faces matched or recorded in this scan.</div>
              ) : (
                <div className="table-wrap">
                  <table className="data-table">
                    <thead>
                      <tr>
                        <th>Action</th>
                        <th>Student</th>
                        <th>Cosine</th>
                        <th>Details</th>
                      </tr>
                    </thead>
                    <tbody>
                      {result.outcomes.map((o: any, i: number) => (
                        <tr key={i}>
                          <td>
                            <span
                              className={`pill ${
                                o.action === 'MARKED' || o.action === 'MATCHED'
                                  ? 'pill-ok'
                                  : o.action === 'FLAGGED_FOR_REVIEW' ||
                                    o.action === 'MANUAL_REVIEW' ||
                                    o.action === 'DUPLICATE_PREVENTED'
                                  ? 'pill-warn'
                                  : 'pill-err'
                              }`}
                            >
                              {o.action}
                            </span>
                          </td>
                          <td>
                            <div style={{ fontWeight: 600 }}>{o.student_name}</div>
                            <div className="mono" style={{ fontSize: 11.5, color: '#667085' }}>
                              {o.student_id || 'Unenrolled'}
                            </div>
                          </td>
                          <td className="mono">{Number(o.similarity).toFixed(3)}</td>
                          <td style={{ fontSize: 12.5 }}>{o.message}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
};

