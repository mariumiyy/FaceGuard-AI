import React, { useEffect, useState } from 'react';
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, CartesianGrid, Legend } from 'recharts';
import { BarChart3, Play, Cpu, ShieldCheck } from 'lucide-react';
import { apiFetch } from '../api';
import { useToast } from '../components/ToastContext';

export const EvaluationPage: React.FC = () => {
  const toast = useToast();
  const [tab, setTab] = useState<'bio' | 'robust' | 'pad' | 'sys'>('bio');
  const [opThresh, setOpThresh] = useState(0.64);
  const [maxSubj, setMaxSubj] = useState(5);
  const [imgsPer, setImgsPer] = useState(6);

  const [bio, setBio] = useState<any>(null);
  const [robust, setRobust] = useState<any[]>([]);
  const [pad, setPad] = useState<any>(null);
  const [bench, setBench] = useState<any>(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    apiFetch('/api/evaluation/pad-summary').then(setPad).catch(() => {});
  }, []);

  const runBio = async () => {
    setLoading(true);
    try {
      const res = await apiFetch('/api/evaluation/biometric', {
        method: 'POST',
        body: JSON.stringify({ operating_threshold: opThresh, max_subjects: maxSubj, imgs_per_subj: imgsPer }),
      });
      setBio(res);
      toast.success('Biometric Evaluation Complete', `ROC AUC: ${res.roc_auc.toFixed(4)} · EER: ${(res.eer * 100).toFixed(2)}%`);
    } catch (e: any) {
      toast.error('Evaluation Failed', e.message);
    } finally {
      setLoading(false);
    }
  };

  const runRobust = async () => {
    setLoading(true);
    try {
      const res = await apiFetch('/api/evaluation/robustness', { method: 'POST' });
      setRobust(res.results || []);
      toast.success('Robustness Stress-Test Complete', 'Evaluated clean, low-light, blur, and mask conditions.');
    } catch (e: any) {
      toast.error('Stress-Test Failed', e.message);
    } finally {
      setLoading(false);
    }
  };

  const runBench = async () => {
    setLoading(true);
    try {
      const res = await apiFetch('/api/evaluation/benchmark', { method: 'POST' });
      setBench(res);
      toast.success('Benchmark Complete', `End-to-end latency: ${Number(res.end_to_end_ms).toFixed(1)} ms/frame.`);
    } catch (e: any) {
      toast.error('Benchmark Failed', e.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1>Model Evaluation & System Benchmarking</h1>
          <p>Empirical FAR, FRR, EER, ROC AUC, Precision/Recall/F1, Classroom Robustness, PAD metrics, and CPU Latency.</p>
        </div>
      </div>

      <div className="card">
        <div className="tabs">
          <button className={`tab-btn ${tab === 'bio' ? 'active' : ''}`} onClick={() => setTab('bio')}>
            Biometric ROC / EER
          </button>
          <button className={`tab-btn ${tab === 'robust' ? 'active' : ''}`} onClick={() => setTab('robust')}>
            Robustness Stress-Test
          </button>
          <button className={`tab-btn ${tab === 'pad' ? 'active' : ''}`} onClick={() => setTab('pad')}>
            Anti-Spoofing PAD Summary
          </button>
          <button className={`tab-btn ${tab === 'sys' ? 'active' : ''}`} onClick={() => setTab('sys')}>
            Latency & Memory Benchmark
          </button>
        </div>

        {tab === 'bio' && (
          <div>
            <div className="grid-3" style={{ marginBottom: 14 }}>
              <div className="field">
                <label>Operating Threshold: <span className="mono">{opThresh.toFixed(2)}</span></label>
                <input type="range" min="0.30" max="0.90" step="0.01" value={opThresh} onChange={(e) => setOpThresh(Number(e.target.value))} />
              </div>
              <div className="field">
                <label>LFW Subjects: <span className="mono">{maxSubj}</span></label>
                <input type="range" min="2" max="10" step="1" value={maxSubj} onChange={(e) => setMaxSubj(Number(e.target.value))} />
              </div>
              <div className="field">
                <label>Images / Subject: <span className="mono">{imgsPer}</span></label>
                <input type="range" min="3" max="10" step="1" value={imgsPer} onChange={(e) => setImgsPer(Number(e.target.value))} />
              </div>
            </div>
            <button className="btn btn-primary" onClick={runBio} disabled={loading}>
              <Play size={15} /> {loading ? 'Running Evaluation...' : 'Run Biometric Evaluation'}
            </button>

            {bio && (
              <div style={{ marginTop: 18 }}>
                <div className="grid-4" style={{ marginBottom: 14 }}>
                  <div className="kpi-card">
                    <div className="kpi-label">FAR @ {bio.operating_threshold}</div>
                    <div className="kpi-value mono">{(bio.far * 100).toFixed(2)}%</div>
                    <div className="kpi-sub">{bio.num_impostor_pairs} impostor pairs</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">FRR @ {bio.operating_threshold}</div>
                    <div className="kpi-value mono">{(bio.frr * 100).toFixed(2)}%</div>
                    <div className="kpi-sub">{bio.num_genuine_pairs} genuine pairs</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Equal Error Rate (EER)</div>
                    <div className="kpi-value mono">{(bio.eer * 100).toFixed(2)}%</div>
                    <div className="kpi-sub">At threshold {bio.eer_threshold}</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">ROC AUC / F1</div>
                    <div className="kpi-value mono">{bio.roc_auc.toFixed(4)}</div>
                    <div className="kpi-sub">F1: {bio.f1_score.toFixed(4)} · P: {bio.precision.toFixed(3)} · R: {bio.recall.toFixed(3)}</div>
                  </div>
                </div>

                <div className="grid-2">
                  <div className="card" style={{ marginBottom: 0 }}>
                    <div style={{ fontWeight: 600, marginBottom: 8 }}>ROC Curve (AUC = {bio.roc_auc.toFixed(4)})</div>
                    <div style={{ width: '100%', height: 240 }}>
                      <ResponsiveContainer>
                        <LineChart data={bio.roc_curve}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#e4e7ec" />
                          <XAxis dataKey="fpr" type="number" domain={[0, 1]} tick={{ fontSize: 11 }} />
                          <YAxis dataKey="tpr" type="number" domain={[0, 1]} tick={{ fontSize: 11 }} />
                          <Tooltip />
                          <Line type="monotone" dataKey="tpr" name="TPR" stroke="#166534" strokeWidth={2.2} dot={false} />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                  <div className="card" style={{ marginBottom: 0 }}>
                    <div style={{ fontWeight: 600, marginBottom: 8 }}>FAR vs. FRR Across Thresholds</div>
                    <div style={{ width: '100%', height: 240 }}>
                      <ResponsiveContainer>
                        <LineChart data={bio.far_frr_curve}>
                          <CartesianGrid strokeDasharray="3 3" stroke="#e4e7ec" />
                          <XAxis dataKey="threshold" tick={{ fontSize: 11 }} />
                          <YAxis domain={[0, 1]} tick={{ fontSize: 11 }} />
                          <Tooltip />
                          <Legend />
                          <Line type="monotone" dataKey="far" name="FAR" stroke="#b42318" strokeWidth={2} dot={false} />
                          <Line type="monotone" dataKey="frr" name="FRR" stroke="#166534" strokeWidth={2} dot={false} />
                        </LineChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}

        {tab === 'robust' && (
          <div>
            <p style={{ color: '#475467', marginTop: 0 }}>
              Stress-tests MTCNN detection rate and FaceNet cosine retention under low light, motion blur, and lower-face
              mask occlusion.
            </p>
            <button className="btn btn-primary" onClick={runRobust} disabled={loading}>
              <BarChart3 size={15} /> {loading ? 'Testing Conditions...' : 'Run Classroom Robustness Stress-Test'}
            </button>
            {robust.length > 0 && (
              <div className="table-wrap" style={{ marginTop: 16 }}>
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Condition</th>
                      <th>Probes Tested</th>
                      <th>Detection Rate</th>
                      <th>Match Rate (&ge;0.64)</th>
                      <th>Mean Genuine Cosine</th>
                    </tr>
                  </thead>
                  <tbody>
                    {robust.map((r) => (
                      <tr key={r.condition}>
                        <td style={{ fontWeight: 600 }}>{r.condition}</td>
                        <td className="mono">{r.probes}</td>
                        <td className="mono">{r.detection_rate}%</td>
                        <td className="mono">{r.match_rate}%</td>
                        <td className="mono">{r.mean_cosine}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}

        {tab === 'pad' && (
          <div>
            <div className="alert alert-info">
              <ShieldCheck size={16} /> Source: <strong>{pad?.source || 'none'}</strong>{' '}
              {pad?.note ? `— ${pad.note}` : ''}
            </div>
            {pad?.rows?.length > 0 ? (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      {Object.keys(pad.rows[0]).map((k) => (
                        <th key={k}>{k}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {pad.rows.map((row: any, idx: number) => (
                      <tr key={idx}>
                        {Object.values(row).map((v: any, j) => (
                          <td key={j} className="mono">
                            {v === null || v === undefined ? 'N/A' : String(v)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <p style={{ color: '#667085' }}>No saved PAD evaluation metrics yet.</p>
            )}
          </div>
        )}

        {tab === 'sys' && (
          <div>
            <button className="btn btn-primary" onClick={runBench} disabled={loading}>
              <Cpu size={15} /> {loading ? 'Benchmarking Pipeline...' : 'Run Real CPU Latency & Memory Benchmark'}
            </button>
            {bench && (
              <div style={{ marginTop: 16 }}>
                <div className="grid-4" style={{ marginBottom: 14 }}>
                  <div className="kpi-card">
                    <div className="kpi-label">End-to-End / Frame</div>
                    <div className="kpi-value mono">{Number(bench.end_to_end_ms).toFixed(1)} ms</div>
                    <div className="kpi-sub">Target &lt; 1000–2000 ms</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">MTCNN Detection</div>
                    <div className="kpi-value mono">{Number(bench.mtcnn_detect_ms).toFixed(1)} ms</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">FaceNet Embedding</div>
                    <div className="kpi-value mono">{Number(bench.facenet_embed_ms).toFixed(1)} ms</div>
                  </div>
                  <div className="kpi-card">
                    <div className="kpi-label">Process RSS Memory</div>
                    <div className="kpi-value mono">{Number(bench.rss_memory_after_mb).toFixed(0)} MB</div>
                  </div>
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
};

