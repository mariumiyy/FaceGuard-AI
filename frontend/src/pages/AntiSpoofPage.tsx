import React, { useRef, useState } from 'react';
import { LineChart, Line, XAxis, YAxis, ReferenceLine, Tooltip, ResponsiveContainer, CartesianGrid } from 'recharts';
import { ShieldAlert, Eye, Upload, Play } from 'lucide-react';
import { apiFetch } from '../api';
import { LiveCamera, LiveCameraHandle } from '../components/LiveCamera';
import { useToast } from '../components/ToastContext';

export const AntiSpoofPage: React.FC = () => {
  const toast = useToast();
  const camRef = useRef<LiveCameraHandle | null>(null);
  const [tab, setTab] = useState<'blink' | 'lbp' | 'compare'>('blink');

  // Blink state
  const [earThresh, setEarThresh] = useState(0.21);
  const [consec, setConsec] = useState(1);
  const [minBlinks, setMinBlinks] = useState(1);
  const [blinkRunning, setBlinkRunning] = useState(false);
  const [blinkProgress, setBlinkProgress] = useState<number | null>(null);
  const [blinkRes, setBlinkRes] = useState<any>(null);

  // LBP state
  const [lbpThresh, setLbpThresh] = useState(0.5);
  const [lbpRes, setLbpRes] = useState<any>(null);
  const [realFiles, setRealFiles] = useState<FileList | null>(null);
  const [spoofFiles, setSpoofFiles] = useState<FileList | null>(null);
  const [lbpLoading, setLbpLoading] = useState(false);

  // Compare state
  const [realVideos, setRealVideos] = useState<FileList | null>(null);
  const [spoofVideos, setSpoofVideos] = useState<FileList | null>(null);
  const [cmpRes, setCmpRes] = useState<any>(null);
  const [cmpLoading, setCmpLoading] = useState(false);

  const runLiveBlink = async () => {
    setBlinkRes(null);
    setBlinkRunning(true);
    setBlinkProgress(0);
    try {
      const frames = await camRef.current?.captureBurst(20, 85, (i, total) => setBlinkProgress(i / total));
      if (!frames || frames.length < 4) {
        toast.error('Camera Error', 'Could not capture enough frames. Click Start Camera and allow permissions.');
        return;
      }
      const res = await apiFetch('/api/antispoof/blink', {
        method: 'POST',
        body: JSON.stringify({
          frames_b64: frames,
          ear_threshold: earThresh,
          consec_frames: consec,
          min_blinks: minBlinks,
        }),
      });
      setBlinkRes(res);
      if (res.passed) toast.success('Blink Liveness Verified', res.reason);
      else toast.warning('Blink Check Failed', res.reason);
    } catch (e: any) {
      toast.error('Blink Test Error', e.message);
    } finally {
      setBlinkRunning(false);
      setBlinkProgress(null);
    }
  };

  const handleLbpTest = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setLbpLoading(true);
    try {
      const fd = new FormData();
      fd.append('file', file);
      fd.append('threshold', String(lbpThresh));
      fd.append('crop_face', 'true');
      const res = await apiFetch('/api/antispoof/lbp/test', { method: 'POST', body: fd });
      setLbpRes(res);
      if (res.passed) toast.success('Live Texture Verified', res.reason);
      else toast.error('Spoof Texture Suspected', res.reason);
    } catch (err: any) {
      toast.error('LBP Analysis Failed', err.message);
    } finally {
      setLbpLoading(false);
      e.target.value = '';
    }
  };

  const handleLbpTrain = async () => {
    if (!realFiles?.length || !spoofFiles?.length) {
      toast.warning('Missing Training Samples', 'Select both REAL and SPOOF labelled training images.');
      return;
    }
    setLbpLoading(true);
    try {
      const fd = new FormData();
      Array.from(realFiles).forEach((f) => fd.append('real_files', f));
      Array.from(spoofFiles).forEach((f) => fd.append('spoof_files', f));
      fd.append('crop_face', 'true');
      const res = await apiFetch('/api/antispoof/lbp/train', { method: 'POST', body: fd });
      toast.success(
        'LBP Classifier Retrained',
        `${res.real_samples} real & ${res.spoof_samples} spoof samples · Accuracy ${(res.train_accuracy * 100).toFixed(1)}%.`
      );
    } catch (err: any) {
      toast.error('Training Failed', err.message);
    } finally {
      setLbpLoading(false);
    }
  };

  const handleCompare = async () => {
    if (!realVideos?.length && !spoofVideos?.length) {
      toast.warning('No Videos Selected', 'Upload at least one real or spoof video clip.');
      return;
    }
    setCmpLoading(true);
    try {
      const fd = new FormData();
      if (realVideos) Array.from(realVideos).forEach((v) => fd.append('real_videos', v));
      if (spoofVideos) Array.from(spoofVideos).forEach((v) => fd.append('spoof_videos', v));
      const res = await apiFetch('/api/antispoof/compare', { method: 'POST', body: fd });
      setCmpRes(res);
      toast.success('Comparison Complete', 'Computed APCER, BPCER, ACER, and latency across all 3 strategies.');
    } catch (err: any) {
      toast.error('Comparison Failed', err.message);
    } finally {
      setCmpLoading(false);
    }
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>Anti-Spoofing & Liveness Analysis</h1>
          <p>Investigate Strategy 1 (Adaptive EAR Blink), Strategy 2 (LBP Texture), and 3-Way Fusion (APCER / BPCER).</p>
        </div>
      </div>

      <div className="alert alert-info">
        <ShieldAlert size={16} style={{ flexShrink: 0, marginTop: 2 }} />
        <div>
          <strong>Honest Security Scope:</strong> Blink detection blocks static printed photos, while LBP texture
          detects paper/screen micro-artifacts. Combining both strategies strengthens defense against presentation
          attacks compared to either method alone.
        </div>
      </div>

      <div className="card">
        <div className="tabs">
          <button className={`tab-btn ${tab === 'blink' ? 'active' : ''}`} onClick={() => setTab('blink')}>
            Strategy 1: Blink Detection (EAR)
          </button>
          <button className={`tab-btn ${tab === 'lbp' ? 'active' : ''}`} onClick={() => setTab('lbp')}>
            Strategy 2: LBP Texture Classifier
          </button>
          <button className={`tab-btn ${tab === 'compare' ? 'active' : ''}`} onClick={() => setTab('compare')}>
            3-Way Strategy Comparison (APCER / BPCER)
          </button>
        </div>

        {tab === 'blink' && (
          <div>
            <div className="grid-3" style={{ marginBottom: 14 }}>
              <div className="field">
                <label>EAR Threshold: <span className="mono">{earThresh.toFixed(2)}</span></label>
                <input type="range" min="0.14" max="0.30" step="0.01" value={earThresh} onChange={(e) => setEarThresh(Number(e.target.value))} />
              </div>
              <div className="field">
                <label>Min Closed Frames: <span className="mono">{consec}</span></label>
                <input type="range" min="1" max="4" step="1" value={consec} onChange={(e) => setConsec(Number(e.target.value))} />
              </div>
              <div className="field">
                <label>Required Blinks: <span className="mono">{minBlinks}</span></label>
                <input type="range" min="1" max="3" step="1" value={minBlinks} onChange={(e) => setMinBlinks(Number(e.target.value))} />
              </div>
            </div>

            <div className="grid-2">
              <LiveCamera
                ref={camRef}
                hudTitle={blinkRunning ? 'BLINK NATURALLY ONCE...' : 'EAR BLINK TEST'}
                progress={blinkProgress}
              />
              <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
                <button className="btn btn-primary" onClick={runLiveBlink} disabled={blinkRunning}>
                  <Eye size={16} />
                  {blinkRunning ? 'Capturing 20 Frames...' : 'Run Live Blink Challenge (1.7s)'}
                </button>

                {blinkRes && (
                  <>
                    <div className={`alert ${blinkRes.passed ? 'alert-ok' : 'alert-err'}`} style={{ marginBottom: 0 }}>
                      <strong>{blinkRes.status}:</strong> {blinkRes.reason} ({blinkRes.processing_time_ms} ms)
                    </div>
                    <div style={{ width: '100%', height: 210 }}>
                      <ResponsiveContainer>
                        <LineChart data={blinkRes.observations}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#e4e7ec" />
                          <XAxis dataKey="frame" tick={{ fontSize: 11 }} />
                          <YAxis domain={[0, 0.45]} tick={{ fontSize: 11 }} />
                          <Tooltip />
                          <ReferenceLine y={earThresh} stroke="#b42318" strokeDasharray="4 4" />
                          <Line type="monotone" dataKey="avg_ear" stroke="#166534" strokeWidth={2} dot={{ r: 3 }} />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </>
                )}
              </div>
            </div>
          </div>
        )}

        {tab === 'lbp' && (
          <div className="grid-2">
            <div>
              <h3 style={{ marginTop: 0, fontSize: 14.5 }}>Test Single Image Texture</h3>
              <div className="field">
                <label>Live Probability Threshold: <span className="mono">{lbpThresh.toFixed(2)}</span></label>
                <input type="range" min="0.15" max="0.85" step="0.05" value={lbpThresh} onChange={(e) => setLbpThresh(Number(e.target.value))} />
              </div>
              <label className="btn btn-primary" style={{ cursor: 'pointer' }}>
                <Upload size={15} />
                {lbpLoading ? 'Analyzing...' : 'Upload Image to Test Texture'}
                <input type="file" accept="image/png,image/jpeg" style={{ display: 'none' }} onChange={handleLbpTest} />
              </label>

              {lbpRes && (
                <div style={{ marginTop: 14 }}>
                  <div className={`alert ${lbpRes.passed ? 'alert-ok' : 'alert-err'}`}>
                    <strong>{lbpRes.status}:</strong> {lbpRes.reason}
                  </div>
                  <div className="grid-3">
                    <div className="kpi-card">
                      <div className="kpi-label">Live Prob</div>
                      <div className="kpi-value mono" style={{ fontSize: 18 }}>{(lbpRes.live_probability * 100).toFixed(1)}%</div>
                    </div>
                    <div className="kpi-card">
                      <div className="kpi-label">Spoof Prob</div>
                      <div className="kpi-value mono" style={{ fontSize: 18 }}>{(lbpRes.spoof_probability * 100).toFixed(1)}%</div>
                    </div>
                    <div className="kpi-card">
                      <div className="kpi-label">Latency</div>
                      <div className="kpi-value mono" style={{ fontSize: 18 }}>{lbpRes.processing_time_ms} ms</div>
                    </div>
                  </div>
                </div>
              )}
            </div>

            <div>
              <h3 style={{ marginTop: 0, fontSize: 14.5 }}>Retrain LBP on Custom Real vs. Spoof Photos</h3>
              <p style={{ fontSize: 12.5, color: '#667085' }}>
                A pretrained baseline model is already active. Upload your own classroom real & print/screen photos to
                calibrate specifically for your webcam.
              </p>
              <div className="field">
                <label>Labelled REAL (Live) Images</label>
                <input type="file" accept="image/png,image/jpeg" multiple onChange={(e) => setRealFiles(e.target.files)} />
              </div>
              <div className="field">
                <label>Labelled SPOOF (Print/Screen) Images</label>
                <input type="file" accept="image/png,image/jpeg" multiple onChange={(e) => setSpoofFiles(e.target.files)} />
              </div>
              <button className="btn btn-primary" onClick={handleLbpTrain} disabled={lbpLoading}>
                Train & Save LBP Classifier
              </button>
            </div>
          </div>
        )}

        {tab === 'compare' && (
          <div>
            <div className="grid-2" style={{ marginBottom: 14 }}>
              <div className="field">
                <label>Labelled REAL (Bona Fide) Videos (.mp4/.avi/.mov)</label>
                <input type="file" accept="video/*" multiple onChange={(e) => setRealVideos(e.target.files)} />
              </div>
              <div className="field">
                <label>Labelled SPOOF (Attack) Videos (.mp4/.avi/.mov)</label>
                <input type="file" accept="video/*" multiple onChange={(e) => setSpoofVideos(e.target.files)} />
              </div>
            </div>
            <button className="btn btn-primary" onClick={handleCompare} disabled={cmpLoading}>
              <Play size={15} /> {cmpLoading ? 'Evaluating Videos...' : 'Run 3-Strategy Comparison'}
            </button>

            {cmpRes && (
              <div className="table-wrap" style={{ marginTop: 16 }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Strategy</th>
                      <th>Samples</th>
                      <th>APCER</th>
                      <th>BPCER</th>
                      <th>ACER</th>
                      <th>Mean Latency</th>
                    </tr>
                  </thead>
                  <tbody>
                    {cmpRes.metrics.map((m: any) => (
                      <tr key={m.strategy}>
                        <td style={{ fontWeight: 600 }}>{m.strategy}</td>
                        <td className="mono">{m.total_samples}</td>
                        <td className="mono">{m.apcer !== null ? `${(m.apcer * 100).toFixed(1)}%` : 'N/A'}</td>
                        <td className="mono">{m.bpcer !== null ? `${(m.bpcer * 100).toFixed(1)}%` : 'N/A'}</td>
                        <td className="mono">{m.acer !== null ? `${(m.acer * 100).toFixed(1)}%` : 'N/A'}</td>
                        <td className="mono">{Number(m.mean_latency_ms).toFixed(1)} ms</td>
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

