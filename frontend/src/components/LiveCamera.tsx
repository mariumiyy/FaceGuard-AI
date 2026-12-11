import React, { useEffect, useImperativeHandle, useRef, useState, forwardRef } from 'react';
import { Camera, CameraOff, RefreshCw, AlertTriangle } from 'lucide-react';

export interface LiveCameraHandle {
  captureFrame: () => string | null;
  captureBurst: (
    count: number,
    intervalMs: number,
    onTick?: (index: number, total: number) => void
  ) => Promise<string[]>;
  isActive: () => boolean;
}

interface LiveCameraProps {
  hudTitle?: string;
  hudRight?: string;
  progress?: number | null;
  autoStart?: boolean;
}

export const LiveCamera = forwardRef<LiveCameraHandle, LiveCameraProps>(
  ({ hudTitle, hudRight, progress = null, autoStart = false }, ref) => {
    const videoRef = useRef<HTMLVideoElement | null>(null);
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const streamRef = useRef<MediaStream | null>(null);

    const [active, setActive] = useState(false);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
    const [selectedDeviceId, setSelectedDeviceId] = useState<string>('');

    const stopCamera = () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
        streamRef.current = null;
      }
      if (videoRef.current) {
        videoRef.current.srcObject = null;
      }
      setActive(false);
    };

    const startCamera = async (deviceId?: string) => {
      setError(null);
      setLoading(true);
      stopCamera();

      if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
        setLoading(false);
        setError(
          'Browser camera API is unavailable. Please open this app via http://localhost:8000 (not an insecure LAN IP) and allow camera permissions.'
        );
        return;
      }

      try {
        const videoConstraint: MediaTrackConstraints = deviceId
          ? { deviceId: { exact: deviceId }, width: { ideal: 640 }, height: { ideal: 480 } }
          : { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } };

        const stream = await navigator.mediaDevices.getUserMedia({
          video: videoConstraint,
          audio: false,
        });
        streamRef.current = stream;

        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          await videoRef.current.play();
        }
        setActive(true);

        // Enumerate cameras after permission is granted so labels appear
        const allDevices = await navigator.mediaDevices.enumerateDevices();
        const videoInputs = allDevices.filter((d) => d.kind === 'videoinput');
        setDevices(videoInputs);
        if (!deviceId && videoInputs.length > 0) {
          const activeTrack = stream.getVideoTracks()[0];
          const settings = activeTrack?.getSettings();
          setSelectedDeviceId(settings?.deviceId || videoInputs[0].deviceId);
        }
      } catch (err: any) {
        const name = err?.name || '';
        if (name === 'NotAllowedError' || name === 'PermissionDeniedError') {
          setError(
            'Camera permission was denied. Click the camera/lock icon in your browser address bar, set Camera to Allow, then click Start Camera again.'
          );
        } else if (name === 'NotFoundError' || name === 'DevicesNotFoundError') {
          setError('No webcam detected on this device. Connect a webcam or use the Upload tab.');
        } else if (name === 'NotReadableError' || name === 'TrackStartError') {
          setError(
            'Webcam is currently in use by another application (Zoom, Teams, Camera app, or another browser tab). Close it and retry.'
          );
        } else {
          setError(`Unable to open webcam: ${err?.message || String(err)}`);
        }
      } finally {
        setLoading(false);
      }
    };

    useEffect(() => {
      if (autoStart) {
        startCamera();
      }
      return () => {
        stopCamera();
      };
      // eslint-disable-next-line react-hooks/exhaustive-deps
    }, []);

    const captureFrame = (): string | null => {
      const video = videoRef.current;
      const canvas = canvasRef.current;
      if (!video || !canvas || !streamRef.current || video.readyState < 2) {
        return null;
      }
      const w = video.videoWidth || 640;
      const h = video.videoHeight || 480;
      canvas.width = w;
      canvas.height = h;
      const ctx = canvas.getContext('2d');
      if (!ctx) return null;
      ctx.drawImage(video, 0, 0, w, h);
      return canvas.toDataURL('image/jpeg', 0.88);
    };

    const captureBurst = async (
      count: number,
      intervalMs: number,
      onTick?: (index: number, total: number) => void
    ): Promise<string[]> => {
      if (!streamRef.current) {
        await startCamera(selectedDeviceId || undefined);
        await new Promise((r) => setTimeout(r, 350));
      }
      const frames: string[] = [];
      for (let i = 0; i < count; i++) {
        const f = captureFrame();
        if (f) frames.push(f);
        if (onTick) onTick(i + 1, count);
        if (i < count - 1) {
          await new Promise((r) => setTimeout(r, intervalMs));
        }
      }
      return frames;
    };

    useImperativeHandle(ref, () => ({
      captureFrame,
      captureBurst,
      isActive: () => active,
    }));

    return (
      <div>
        <div style={{ display: 'flex', gap: 10, alignItems: 'center', marginBottom: 10, flexWrap: 'wrap' }}>
          {!active ? (
            <button className="btn btn-primary" onClick={() => startCamera(selectedDeviceId || undefined)} disabled={loading}>
              <Camera size={16} />
              {loading ? 'Starting Camera...' : 'Start Camera'}
            </button>
          ) : (
            <button className="btn" onClick={stopCamera}>
              <CameraOff size={16} />
              Stop Camera
            </button>
          )}

          {devices.length > 1 && (
            <select
              className="select"
              style={{ width: 'auto', minWidth: 200 }}
              value={selectedDeviceId}
              onChange={(e) => {
                setSelectedDeviceId(e.target.value);
                if (active) startCamera(e.target.value);
              }}
            >
              {devices.map((d, idx) => (
                <option key={d.deviceId} value={d.deviceId}>
                  {d.label || `Camera #${idx + 1}`}
                </option>
              ))}
            </select>
          )}

          <span className={`pill ${active ? 'pill-ok' : 'pill-neutral'}`}>
            {active && <span className="pill-dot" />}
            {active ? 'Camera Active (30 FPS)' : 'Camera Idle'}
          </span>
        </div>

        {error && (
          <div className="alert alert-err">
            <AlertTriangle size={18} style={{ flexShrink: 0, marginTop: 1 }} />
            <div style={{ flex: 1 }}>
              <div>{error}</div>
              <button
                className="btn btn-sm"
                style={{ marginTop: 8 }}
                onClick={() => startCamera(selectedDeviceId || undefined)}
              >
                <RefreshCw size={13} /> Retry Camera
              </button>
            </div>
          </div>
        )}

        <div className="camera-box">
          <video ref={videoRef} playsInline muted className="camera-video" />
          <canvas ref={canvasRef} style={{ display: 'none' }} />

          {!active && !loading && (
            <div
              style={{
                position: 'absolute',
                inset: 0,
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
                color: '#cbd5e1',
                gap: 8,
                padding: 20,
                textAlign: 'center',
              }}
            >
              <Camera size={36} strokeWidth={1.6} />
              <div style={{ fontWeight: 600, color: '#ffffff' }}>Webcam Preview Ready</div>
              <div style={{ fontSize: 12.5 }}>Click Start Camera above or launch a guided scan directly.</div>
            </div>
          )}

          {active && (hudTitle || hudRight) && (
            <div className="camera-hud">
              <span>{hudTitle || 'LIVE CAMERA'}</span>
              {hudRight && <span className="mono" style={{ fontSize: 12 }}>{hudRight}</span>}
            </div>
          )}

          {progress !== null && (
            <div className="camera-progress">
              <div className="camera-progress-fill" style={{ width: `${Math.min(100, Math.max(0, progress * 100))}%` }} />
            </div>
          )}
        </div>
      </div>
    );
  }
);

