import React, { createContext, useCallback, useContext, useState } from 'react';
import { CheckCircle2, AlertTriangle, XCircle, Info, X } from 'lucide-react';

export type ToastType = 'success' | 'error' | 'warning' | 'info';

interface ToastItem {
  id: number;
  type: ToastType;
  title: string;
  description?: string;
  duration: number;
  exiting?: boolean;
}

interface ToastContextValue {
  notify: (type: ToastType, title: string, description?: string, duration?: number) => void;
  success: (title: string, description?: string) => void;
  error: (title: string, description?: string) => void;
  warning: (title: string, description?: string) => void;
  info: (title: string, description?: string) => void;
}

const ToastContext = createContext<ToastContextValue | null>(null);

let nextId = 1;

export const ToastProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [toasts, setToasts] = useState<ToastItem[]>([]);

  const dismiss = useCallback((id: number) => {
    setToasts((prev) => prev.map((t) => (t.id === id ? { ...t, exiting: true } : t)));
    setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 220);
  }, []);

  const notify = useCallback(
    (type: ToastType, title: string, description?: string, duration = 4500) => {
      const id = nextId++;
      setToasts((prev) => [...prev.slice(-4), { id, type, title, description, duration }]);
      if (duration > 0) {
        setTimeout(() => dismiss(id), duration);
      }
    },
    [dismiss]
  );

  const value: ToastContextValue = {
    notify,
    success: useCallback((t, d) => notify('success', t, d, 4200), [notify]),
    error: useCallback((t, d) => notify('error', t, d, 6000), [notify]),
    warning: useCallback((t, d) => notify('warning', t, d, 5000), [notify]),
    info: useCallback((t, d) => notify('info', t, d, 4000), [notify]),
  };

  const renderIcon = (type: ToastType) => {
    if (type === 'success') return <CheckCircle2 size={19} />;
    if (type === 'error') return <XCircle size={19} />;
    if (type === 'warning') return <AlertTriangle size={19} />;
    return <Info size={19} />;
  };

  return (
    <ToastContext.Provider value={value}>
      {children}
      <div className="toast-viewport" aria-live="polite" aria-atomic="true">
        {toasts.map((t) => (
          <div
            key={t.id}
            className={`toast-card toast-${t.type} ${t.exiting ? 'toast-exit' : 'toast-enter'}`}
            role="status"
          >
            <div className={`toast-icon toast-icon-${t.type}`}>{renderIcon(t.type)}</div>
            <div className="toast-body">
              <div className="toast-title">{t.title}</div>
              {t.description && <div className="toast-desc">{t.description}</div>}
            </div>
            <button
              className="toast-close"
              onClick={() => dismiss(t.id)}
              aria-label="Dismiss notification"
            >
              <X size={15} />
            </button>
            <div
              className={`toast-bar toast-bar-${t.type}`}
              style={{ animationDuration: `${t.duration}ms` }}
            />
          </div>
        ))}
      </div>
    </ToastContext.Provider>
  );
};

export function useToast(): ToastContextValue {
  const ctx = useContext(ToastContext);
  if (!ctx) {
    throw new Error('useToast must be used within a ToastProvider');
  }
  return ctx;
}

