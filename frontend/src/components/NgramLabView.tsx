import { useEffect, useState } from 'react';
import { Loader2, RefreshCw, Search } from 'lucide-react';
import { api } from '../lib/api';
import type {
  ModelConfig,
  ModelMetrics,
  NgramComparisonRow,
  TopNgramsResponse,
} from '../types/api';
import { NgramComparisonChart } from './Charts';

interface NgramLabViewProps {
  metrics: ModelMetrics | null;
  onRetrained: (metrics: ModelMetrics) => void;
}

const NGRAM_PRESETS: Array<{ label: string; min: number; max: number }> = [
  { label: 'Unigram (1–1)', min: 1, max: 1 },
  { label: 'Bigram (2–2)', min: 2, max: 2 },
  { label: 'Trigram (3–3)', min: 3, max: 3 },
  { label: 'Uni + Bi (1–2)', min: 1, max: 2 },
  { label: 'Uni + Bi + Tri (1–3)', min: 1, max: 3 },
];

export function NgramLabView({ metrics, onRetrained }: NgramLabViewProps) {
  const [config, setConfig] = useState<ModelConfig>(
    metrics?.config ?? {
      ngramMin: 1,
      ngramMax: 2,
      alpha: 1.0,
      removeStopwords: true,
      normalizeTokens: true,
      minDf: 1,
      testSplit: 0.25,
      seed: 42,
    },
  );
  const [training, setTraining] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [comparison, setComparison] = useState<NgramComparisonRow[]>([]);
  const [ngrams, setNgrams] = useState<TopNgramsResponse | null>(null);
  const [orderFilter, setOrderFilter] = useState<number | null>(null);
  const [searchQuery, setSearchQuery] = useState('');

  useEffect(() => {
    if (metrics?.config) {
      setConfig(metrics.config);
    }
  }, [metrics]);

  async function loadExplorer(order = orderFilter, q = searchQuery) {
    try {
      const [comp, top] = await Promise.all([
        api.compareNgrams(),
        api.getTopNgrams({ limit: 18, order, q }),
      ]);
      setComparison(comp);
      setNgrams(top);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load n-gram analytics');
    }
  }

  useEffect(() => {
    void loadExplorer();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function handleRetrain() {
    setTraining(true);
    setError(null);
    setStatusMsg(null);
    try {
      const nextMetrics = await api.train(config);
      onRetrained(nextMetrics);
      await loadExplorer(orderFilter, searchQuery);
      setStatusMsg(
        `Model retrained in ${nextMetrics.trainMs.toFixed(1)} ms · Accuracy ${(nextMetrics.accuracy * 100).toFixed(1)}% · ${nextMetrics.vocabulary.size.toLocaleString()} n-grams`,
      );
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Retraining failed');
    } finally {
      setTraining(false);
    }
  }

  async function applyFilter(nextOrder: number | null, nextQuery: string) {
    setOrderFilter(nextOrder);
    setSearchQuery(nextQuery);
    try {
      const top = await api.getTopNgrams({ limit: 18, order: nextOrder, q: nextQuery });
      setNgrams(top);
    } catch {
      // ignore transient error
    }
  }

  return (
    <div>
      <div className="page-intro">
        <div>
          <h1 className="page-title">N-Gram &amp; Smoothing Lab</h1>
          <p className="page-desc">
            Tune n-gram range, Laplace smoothing α, and text normalization — then retrain and
            benchmark live.
          </p>
        </div>
        <button
          type="button"
          className="btn btn-primary"
          disabled={training}
          onClick={() => void handleRetrain()}
        >
          {training ? <Loader2 size={14} className="spin" /> : <RefreshCw size={14} />}
          <span>{training ? 'Retraining...' : 'Retrain Model'}</span>
        </button>
      </div>

      {error && <div className="banner-error">{error}</div>}
      {statusMsg && <div className="banner-success">{statusMsg}</div>}

      {/* Hyperparameters */}
      <section className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">Hyperparameters</h2>
            <p className="card-subtitle">
              Changes take effect across the entire app when you click Retrain Model.
            </p>
          </div>
          <span className="badge badge-accent mono">
            ({config.ngramMin}, {config.ngramMax}) · α={config.alpha.toFixed(2)}
          </span>
        </div>
        <div className="card-body">
          <div className="mb-12">
            <div className="section-label">N-Gram Order Range</div>
            <div className="ngram-pills">
              {NGRAM_PRESETS.map((p) => {
                const active = config.ngramMin === p.min && config.ngramMax === p.max;
                return (
                  <button
                    key={p.label}
                    type="button"
                    className={`ngram-pill ${active ? 'active' : ''}`}
                    onClick={() =>
                      setConfig((c) => ({ ...c, ngramMin: p.min, ngramMax: p.max }))
                    }
                  >
                    {p.label}
                  </button>
                );
              })}
            </div>
          </div>

          <hr className="divider" />

          <div className="control-grid">
            <div className="range-row">
              <div className="field-label">
                <span>Laplace smoothing (α)</span>
                <span className="mono">{config.alpha.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.1}
                max={3.0}
                step={0.1}
                value={config.alpha}
                onChange={(e) => setConfig((c) => ({ ...c, alpha: Number(e.target.value) }))}
              />
              <span className="muted" style={{ fontSize: 11.5 }}>
                Higher α prevents extreme log-odds on rare n-grams.
              </span>
            </div>

            <div className="range-row">
              <div className="field-label">
                <span>Min document frequency</span>
                <span className="mono">{config.minDf}</span>
              </div>
              <input
                type="range"
                min={1}
                max={4}
                step={1}
                value={config.minDf}
                onChange={(e) => setConfig((c) => ({ ...c, minDf: Number(e.target.value) }))}
              />
              <span className="muted" style={{ fontSize: 11.5 }}>
                Prunes n-grams appearing in fewer than {config.minDf} email(s).
              </span>
            </div>

            <div className="range-row">
              <div className="field-label">
                <span>Test split ratio</span>
                <span className="mono">{Math.round(config.testSplit * 100)}%</span>
              </div>
              <input
                type="range"
                min={0.15}
                max={0.4}
                step={0.05}
                value={config.testSplit}
                onChange={(e) =>
                  setConfig((c) => ({ ...c, testSplit: Number(e.target.value) }))
                }
              />
              <span className="muted" style={{ fontSize: 11.5 }}>
                Stratified split preserves spam/ham balance.
              </span>
            </div>
          </div>

          <div className="two-col mt-20">
            <div className="toggle-row">
              <div>
                <label htmlFor="toggle-sw">Stopword removal</label>
                <span>Drop common filler words ("the", "and", "with")</span>
              </div>
              <input
                id="toggle-sw"
                type="checkbox"
                checked={config.removeStopwords}
                onChange={(e) =>
                  setConfig((c) => ({ ...c, removeStopwords: e.target.checked }))
                }
              />
            </div>

            <div className="toggle-row">
              <div>
                <label htmlFor="toggle-norm">Token normalization</label>
                <span>Map URLs, money, emails, percentages, and numbers to placeholders</span>
              </div>
              <input
                id="toggle-norm"
                type="checkbox"
                checked={config.normalizeTokens}
                onChange={(e) =>
                  setConfig((c) => ({ ...c, normalizeTokens: e.target.checked }))
                }
              />
            </div>
          </div>
        </div>
      </section>

      {/* Comparison Benchmark */}
      <section className="card mt-20">
        <div className="card-header">
          <div>
            <h2 className="card-title">N-Gram Benchmark Comparison</h2>
            <p className="card-subtitle">
              Side-by-side accuracy, precision, and F1 on the exact same stratified test split
            </p>
          </div>
        </div>
        <div className="card-body">
          {comparison.length > 0 ? (
            <>
              <NgramComparisonChart rows={comparison} />
              <div className="table-wrap mt-20">
                <table className="table">
                  <thead>
                    <tr>
                      <th>Configuration</th>
                      <th>Accuracy</th>
                      <th>Precision</th>
                      <th>Recall</th>
                      <th>F1</th>
                      <th>AUC</th>
                      <th>Vocab Size</th>
                      <th>Train Time</th>
                    </tr>
                  </thead>
                  <tbody>
                    {comparison.map((row) => (
                      <tr key={row.label}>
                        <td style={{ fontWeight: 600 }}>{row.label}</td>
                        <td className="mono">{(row.accuracy * 100).toFixed(1)}%</td>
                        <td className="mono">{(row.precision * 100).toFixed(1)}%</td>
                        <td className="mono">{(row.recall * 100).toFixed(1)}%</td>
                        <td className="mono">{(row.f1 * 100).toFixed(1)}%</td>
                        <td className="mono">{row.auc.toFixed(3)}</td>
                        <td className="mono">{row.vocabSize.toLocaleString()}</td>
                        <td className="mono muted">{row.trainMs.toFixed(1)} ms</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          ) : (
            <p className="muted">Running benchmark across n-gram configurations...</p>
          )}
        </div>
      </section>

      {/* Discriminative n-grams */}
      <section className="card mt-20">
        <div className="card-header">
          <div>
            <h2 className="card-title">Top Discriminative N-Grams</h2>
            <p className="card-subtitle">
              {ngrams ? `${ngrams.totalMatched.toLocaleString()} vocabulary terms matched` : ''}
            </p>
          </div>
          <div className="flex-row">
            <div className="segmented">
              <button
                type="button"
                className={orderFilter === null ? 'active' : ''}
                onClick={() => void applyFilter(null, searchQuery)}
              >
                All
              </button>
              <button
                type="button"
                className={orderFilter === 1 ? 'active' : ''}
                onClick={() => void applyFilter(1, searchQuery)}
              >
                1-gram
              </button>
              <button
                type="button"
                className={orderFilter === 2 ? 'active' : ''}
                onClick={() => void applyFilter(2, searchQuery)}
              >
                2-gram
              </button>
              <button
                type="button"
                className={orderFilter === 3 ? 'active' : ''}
                onClick={() => void applyFilter(3, searchQuery)}
              >
                3-gram
              </button>
            </div>
            <div style={{ position: 'relative' }}>
              <Search
                size={13}
                style={{
                  position: 'absolute',
                  left: 10,
                  top: '50%',
                  transform: 'translateY(-50%)',
                  color: 'var(--ink-muted)',
                }}
              />
              <input
                className="input"
                style={{ paddingLeft: 29, height: 32, width: 190, fontSize: 12.5 }}
                placeholder="Search n-gram..."
                value={searchQuery}
                onChange={(e) => void applyFilter(orderFilter, e.target.value)}
              />
            </div>
          </div>
        </div>
        <div className="card-body">
          <div className="two-col">
            <div>
              <div className="section-label" style={{ color: 'var(--spam)' }}>
                Strongest Spam Indicators
              </div>
              <div className="table-wrap">
                <table className="table">
                  <thead>
                    <tr>
                      <th>N-Gram</th>
                      <th>Spam</th>
                      <th>Ham</th>
                      <th>Log-Odds</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(ngrams?.spam ?? []).map((item) => (
                      <tr key={`s-${item.ngram}`}>
                        <td className="mono" style={{ fontWeight: 500 }}>
                          {item.ngram}
                        </td>
                        <td className="mono">{item.spamCount}</td>
                        <td className="mono muted">{item.hamCount}</td>
                        <td className="mono" style={{ color: 'var(--spam)', fontWeight: 600 }}>
                          +{item.logOdds.toFixed(2)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div>
              <div className="section-label" style={{ color: 'var(--ham)' }}>
                Strongest Ham Indicators
              </div>
              <div className="table-wrap">
                <table className="table">
                  <thead>
                    <tr>
                      <th>N-Gram</th>
                      <th>Ham</th>
                      <th>Spam</th>
                      <th>Log-Odds</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(ngrams?.ham ?? []).map((item) => (
                      <tr key={`h-${item.ngram}`}>
                        <td className="mono" style={{ fontWeight: 500 }}>
                          {item.ngram}
                        </td>
                        <td className="mono">{item.hamCount}</td>
                        <td className="mono muted">{item.spamCount}</td>
                        <td className="mono" style={{ color: 'var(--ham)', fontWeight: 600 }}>
                          {item.logOdds.toFixed(2)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      </section>
    </div>
  );
}
