import { useEffect, useState } from 'react';
import { api } from './lib/api';
import type {
  HistoryItem,
  ModelMetrics,
  PredictionResult,
  SampleEmail,
} from './types/api';
import { ClassifierView } from './components/ClassifierView';
import { DatasetView } from './components/DatasetView';
import { Header, type TabId } from './components/Header';
import { MetricsView } from './components/MetricsView';
import { NgramLabView } from './components/NgramLabView';

const HISTORY_KEY = 'mailbayes_history_v1';

function loadHistory(): HistoryItem[] {
  try {
    const raw = localStorage.getItem(HISTORY_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw) as HistoryItem[];
    return Array.isArray(parsed) ? parsed.slice(0, 20) : [];
  } catch {
    return [];
  }
}

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('classifier');
  const [metrics, setMetrics] = useState<ModelMetrics | null>(null);
  const [samples, setSamples] = useState<SampleEmail[]>([]);
  const [connected, setConnected] = useState(true);
  const [initError, setInitError] = useState<string | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>(() => loadHistory());

  useEffect(() => {
    let cancelled = false;
    async function bootstrap() {
      try {
        const [m, s] = await Promise.all([api.getMetrics(), api.getSamples()]);
        if (cancelled) return;
        setMetrics(m);
        setSamples(s);
        setConnected(true);
        setInitError(null);
      } catch (err) {
        if (cancelled) return;
        setConnected(false);
        setInitError(
          err instanceof Error
            ? `Cannot reach MailBayes API (/api): ${err.message}`
            : 'Cannot reach MailBayes API backend.',
        );
      }
    }
    void bootstrap();
    return () => {
      cancelled = true;
    };
  }, []);

  function handlePredicted(subject: string, result: PredictionResult) {
    const item: HistoryItem = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
      timestamp: new Date().toLocaleTimeString([], {
        hour: '2-digit',
        minute: '2-digit',
      }),
      subject,
      label: result.label,
      spamProbability: result.spamProbability,
      logOdds: result.logOdds,
      ngramRange: `${result.config.ngramMin}–${result.config.ngramMax}`,
    };
    setHistory((prev) => {
      const next = [item, ...prev].slice(0, 15);
      try {
        localStorage.setItem(HISTORY_KEY, JSON.stringify(next));
      } catch {
        // ignore storage errors
      }
      return next;
    });
  }

  function handleClearHistory() {
    setHistory([]);
    try {
      localStorage.removeItem(HISTORY_KEY);
    } catch {
      // ignore
    }
  }

  return (
    <div>
      <Header
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        metrics={metrics}
        connected={connected}
      />
      <main className="app-main">
        {initError && (
          <div className="banner-error" role="alert">
            <span>
              {initError}. Start the Python backend with{' '}
              <code>python backend/server.py</code> and refresh.
            </span>
          </div>
        )}

        {activeTab === 'classifier' && (
          <ClassifierView
            samples={samples}
            history={history}
            onPredicted={handlePredicted}
            onClearHistory={handleClearHistory}
          />
        )}
        {activeTab === 'ngram-lab' && (
          <NgramLabView metrics={metrics} onRetrained={setMetrics} />
        )}
        {activeTab === 'metrics' && <MetricsView metrics={metrics} />}
        {activeTab === 'dataset' && <DatasetView onDatasetUpdated={setMetrics} />}
      </main>
    </div>
  );
}
