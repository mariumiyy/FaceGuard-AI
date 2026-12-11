import React, { useRef, useState } from 'react';
import { UserPlus, Upload, Trash2, CheckCircle2, Camera, Shield } from 'lucide-react';
import { apiFetch } from '../api';
import { LiveCamera, LiveCameraHandle } from '../components/LiveCamera';
import { useToast } from '../components/ToastContext';

interface SampleItem {
  id: string;
  label: string;
  crop_b64: string;
  message: string;
}

const POSE_PROMPTS = [
  'Look straight at the camera',
  'Hold steady — front view',
  'Turn head slightly LEFT',
  'Turn head slightly RIGHT',
  'Tilt chin slightly UP',
  'Tilt chin slightly DOWN',
  'Natural smile — front view',
  'Neutral expression',
  'Slight left angle',
  'Final front view',
];

export const EnrollPage: React.FC = () => {
  const toast = useToast();
  const camRef = useRef<LiveCameraHandle | null>(null);

  const [studentId, setStudentId] = useState('');
  const [fullName, setFullName] = useState('');
  const [course, setCourse] = useState('BSCS-AI');
  const [consent, setConsent] = useState(false);

  const [tab, setTab] = useState<'webcam' | 'upload'>('webcam');
  const [samples, setSamples] = useState<SampleItem[]>([]);
  const [capturing, setCapturing] = useState(false);
  const [hudPrompt, setHudPrompt] = useState('Ready for guided capture');
  const [progress, setProgress] = useState<number | null>(null);

  const [submitting, setSubmitting] = useState(false);

  const validateAndAdd = async (imageB64: string, label: string, quietWarn = false): Promise<boolean> => {
    const res = await apiFetch('/api/enroll/validate-frame', {
      method: 'POST',
      body: JSON.stringify({ image_b64: imageB64 }),
    });
    if (res.ok && res.embedding_id) {
      setSamples((prev) => [
        ...prev,
        { id: res.embedding_id, label, crop_b64: res.crop_b64, message: res.message },
      ]);
      return true;
    }
    if (!quietWarn) {
      toast.warning(`${label} Rejected`, res.message);
    }
    return false;
  };

  const handleSingleSnapshot = async () => {
    const frame = camRef.current?.captureFrame();
    if (!frame) {
      toast.error('Camera Not Started', 'Click Start Camera first before taking a snapshot.');
      return;
    }
    setCapturing(true);
    try {
      const ok = await validateAndAdd(frame, `Snap #${samples.length + 1}`);
      if (ok) toast.success('Sample Added', 'Face validated and added to in-memory samples.');
    } catch (e: any) {
      toast.error('Snapshot Error', e.message);
    } finally {
      setCapturing(false);
    }
  };

  const handleGuidedCapture = async () => {
    const needed = Math.max(1, 10 - samples.length);
    setCapturing(true);
    let added = 0;
    let attempts = 0;
    const maxAttempts = needed * 4;

    try {
      if (!camRef.current?.isActive()) {
        const warmup = await camRef.current?.captureBurst(1, 100);
        if (!warmup || warmup.length === 0) {
          toast.error('Camera Unavailable', 'Click Start Camera and allow webcam permissions.');
          return;
        }
      }

      while (added < needed && attempts < maxAttempts) {
        attempts += 1;
        const prompt = POSE_PROMPTS[(samples.length + added) % POSE_PROMPTS.length];
        setHudPrompt(`${prompt} (${added}/${needed})`);
        setProgress(added / needed);

        const frame = camRef.current?.captureFrame();
        if (frame) {
          const ok = await validateAndAdd(frame, `Guided #${samples.length + added + 1}`, true);
          if (ok) {
            added += 1;
            setProgress(added / needed);
            await new Promise((r) => setTimeout(r, 380));
            continue;
          }
        }
        await new Promise((r) => setTimeout(r, 200));
      }

      if (added > 0) {
        toast.success('Guided Capture Complete', `Added ${added} sharp face sample(s). Ready to enroll.`);
      } else {
        toast.error('No Clear Face Detected', 'Ensure good lighting and look directly at the camera.');
      }
    } catch (e: any) {
      toast.error('Capture Failed', e.message);
    } finally {
      setCapturing(false);
      setProgress(null);
      setHudPrompt('Capture complete');
    }
  };

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;
    setCapturing(true);
    let added = 0;
    let rejected = 0;

    try {
      for (const file of Array.from(files)) {
        const b64 = await new Promise<string>((resolve, reject) => {
          const reader = new FileReader();
          reader.onload = () => resolve(String(reader.result));
          reader.onerror = () => reject(new Error('Failed to read file'));
          reader.readAsDataURL(file);
        });
        const ok = await validateAndAdd(b64, file.name, true);
        if (ok) added += 1;
        else rejected += 1;
      }
      if (added > 0) {
        toast.success('Upload Processed', `${added} face sample(s) accepted${rejected ? `, ${rejected} rejected` : ''}.`);
      } else {
        toast.warning('No Valid Faces Found', `All ${rejected} uploaded image(s) were rejected.`);
      }
    } catch (err: any) {
      toast.error('Upload Error', err.message);
    } finally {
      setCapturing(false);
      e.target.value = '';
    }
  };

  const handleCompleteEnrollment = async () => {
    setSubmitting(true);
    try {
      const summary = await apiFetch('/api/enroll/complete', {
        method: 'POST',
        body: JSON.stringify({
          student_id: studentId.trim(),
          full_name: fullName.trim(),
          course: course.trim(),
          consent_given: consent,
          embedding_ids: samples.map((s) => s.id),
        }),
      });
      setSamples([]);
      setStudentId('');
      setFullName('');
      toast.success(
        `Enrolled ${summary.full_name} (${summary.student_id})`,
        `${summary.num_samples} samples · Consistency ${Number(summary.mean_consistency).toFixed(4)} · ${summary.encrypted_bytes}B encrypted.`
      );
    } catch (e: any) {
      toast.error('Enrollment Failed', e.message);
    } finally {
      setSubmitting(false);
    }
  };

  const ready = samples.length >= 10 && studentId.trim() && fullName.trim() && course.trim() && consent;

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>Student Biometric Enrollment</h1>
          <p>Capture 10+ varied face samples. Only Fernet-encrypted 512-D embeddings are stored—raw photos are discarded.</p>
        </div>
        <span className={`pill ${samples.length >= 10 ? 'pill-ok' : 'pill-warn'}`}>
          {samples.length} / 10 Samples Ready
        </span>
      </div>

      <div className="card">
        <div className="card-header">
          <h2 className="card-title">
            <Shield size={16} /> 1. Student Details & Informed Biometric Consent
          </h2>
        </div>
        <div className="grid-3">
          <div className="field">
            <label>Student ID</label>
            <input
              className="input mono"
              placeholder="e.g., BSCS-2023-042"
              value={studentId}
              onChange={(e) => setStudentId(e.target.value)}
            />
          </div>
          <div className="field">
            <label>Full Name</label>
            <input
              className="input"
              placeholder="e.g., Ayesha Khan"
              value={fullName}
              onChange={(e) => setFullName(e.target.value)}
            />
          </div>
          <div className="field">
            <label>Course / Program</label>
            <input
              className="input"
              placeholder="e.g., BSCS-AI"
              value={course}
              onChange={(e) => setCourse(e.target.value)}
            />
          </div>
        </div>
        <label style={{ display: 'flex', alignItems: 'center', gap: 9, cursor: 'pointer', marginTop: 4 }}>
          <input type="checkbox" checked={consent} onChange={(e) => setConsent(e.target.checked)} />
          <span style={{ fontSize: 13.5, color: '#344054' }}>
            I confirm informed biometric consent has been granted to extract and store an encrypted 512-D facial template
            (raw photos discarded immediately; deletable on request).
          </span>
        </label>
      </div>

      {!consent ? (
        <div className="alert alert-warn">
          Confirm informed biometric consent above to unlock webcam capture and image upload.
        </div>
      ) : (
        <div className="card">
          <div className="card-header">
            <h2 className="card-title">
              <Camera size={16} /> 2. Capture or Upload Varied Face Images (Minimum 10)
            </h2>
            {samples.length > 0 && (
              <button className="btn btn-sm btn-danger" onClick={() => setSamples([])}>
                <Trash2 size={13} /> Clear Samples
              </button>
            )}
          </div>

          <div className="tabs">
            <button className={`tab-btn ${tab === 'webcam' ? 'active' : ''}`} onClick={() => setTab('webcam')}>
              Live Webcam (Guided 10-Sample)
            </button>
            <button className={`tab-btn ${tab === 'upload' ? 'active' : ''}`} onClick={() => setTab('upload')}>
              Upload Multiple Images
            </button>
          </div>

          {tab === 'webcam' ? (
            <div className="grid-2">
              <div>
                <LiveCamera
                  ref={camRef}
                  hudTitle={capturing ? hudPrompt : 'ENROLLMENT CAMERA'}
                  hudRight={`${samples.length}/10`}
                  progress={progress}
                />
              </div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                <div className="alert alert-info" style={{ marginBottom: 0 }}>
                  Click <strong>Guided 10-Sample Capture</strong> to automatically collect 10 sharp, varied poses in ~4
                  seconds. Follow the on-screen head-angle prompts.
                </div>
                <button
                  className="btn btn-primary"
                  onClick={handleGuidedCapture}
                  disabled={capturing || samples.length >= 15}
                >
                  <UserPlus size={16} />
                  {capturing
                    ? 'Capturing Varied Samples...'
                    : `Guided Capture (${Math.max(1, 10 - samples.length)} Needed)`}
                </button>
                <button className="btn" onClick={handleSingleSnapshot} disabled={capturing}>
                  <Camera size={16} /> Capture Single Snapshot
                </button>
              </div>
            </div>
          ) : (
            <div>
              <div className="alert alert-info">
                Select 10 or more clear photos of this student (varied lighting, slight angles, expressions). Each photo
                must contain exactly 1 face.
              </div>
              <label className="btn btn-primary" style={{ cursor: 'pointer' }}>
                <Upload size={16} />
                {capturing ? 'Validating Images...' : 'Choose Face Images (PNG/JPG)'}
                <input
                  type="file"
                  accept="image/png,image/jpeg"
                  multiple
                  style={{ display: 'none' }}
                  onChange={handleFileUpload}
                  disabled={capturing}
                />
              </label>
            </div>
          )}

          {samples.length > 0 && (
            <div style={{ marginTop: 18 }}>
              <div style={{ fontSize: 13, fontWeight: 600, color: '#475467' }}>
                Validated Samples (In-Memory Only — Never Written to Disk)
              </div>
              <div className="thumb-grid">
                {samples.map((s, idx) => (
                  <div className="thumb-item" key={s.id}>
                    <img src={s.crop_b64} alt={s.label} />
                    <span>
                      #{idx + 1} · {s.label.slice(0, 14)}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div
            style={{
              marginTop: 20,
              paddingTop: 16,
              borderTop: '1px solid #e4e7ec',
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 12,
            }}
          >
            <span className={`pill ${ready ? 'pill-ok' : 'pill-warn'}`}>
              {ready
                ? 'Ready to Generate Encrypted Template'
                : `Need ${Math.max(0, 10 - samples.length)} more sample(s) & profile details`}
            </span>
            <button
              className="btn btn-primary"
              disabled={!ready || submitting}
              onClick={handleCompleteEnrollment}
            >
              <CheckCircle2 size={16} />
              {submitting ? 'Encrypting & Saving...' : 'Complete Student Enrollment'}
            </button>
          </div>
        </div>
      )}
    </div>
  );
};

