import { BarChart3, Database, FlaskConical, ShieldCheck } from 'lucide-react';
import type { ModelMetrics } from '../types/api';

export type TabId = 'classifier' | 'ngram-lab' | 'metrics' | 'dataset';

interface HeaderProps {
  activeTab: TabId;
  onSelectTab: (tab: TabId) => void;
  metrics: ModelMetrics | null;
  connected: boolean;
}

const TABS: Array<{ id: TabId; label: string; icon: typeof ShieldCheck }> = [
  { id: 'classifier', label: 'Classifier', icon: ShieldCheck },
  { id: 'ngram-lab', label: 'N-Gram Lab', icon: FlaskConical },
  { id: 'metrics', label: 'Model Metrics', icon: BarChart3 },
  { id: 'dataset', label: 'Dataset', icon: Database },
];

export function Header({ activeTab, onSelectTab, metrics, connected }: HeaderProps) {
  const ngramLabel = metrics
    ? `${metrics.config.ngramMin}–${metrics.config.ngramMax} gram`
    : 'loading';
  const accLabel = metrics ? `${(metrics.accuracy * 100).toFixed(1)}%` : '—';

  return (
    <header className="app-header">
      <div className="header-inner">
        <div className="brand">
          <div className="brand-mark">
            <ShieldCheck size={18} strokeWidth={2.2} />
          </div>
          <div className="brand-text">
            <span className="brand-title">MailBayes</span>
            <span className="brand-sub">Naive Bayes · N-Gram Detector</span>
          </div>
        </div>

        <nav className="nav-tabs" aria-label="Primary navigation">
          {TABS.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              type="button"
              className={`nav-tab ${activeTab === id ? 'active' : ''}`}
              onClick={() => onSelectTab(id)}
            >
              <Icon size={14} strokeWidth={2.2} />
              <span>{label}</span>
            </button>
          ))}
        </nav>

        <div className="status-pill" title="Active model configuration">
          <span className={`status-dot ${connected ? '' : 'error'}`} />
          <span className="mono">{ngramLabel}</span>
          <span className="muted">·</span>
          <span>
            Acc <strong className="mono">{accLabel}</strong>
          </span>
        </div>
      </div>
    </header>
  );
}
