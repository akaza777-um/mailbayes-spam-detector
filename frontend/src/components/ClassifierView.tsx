import { useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Eraser,
  Layers,
  Loader2,
  Send,
  Sparkles,
} from 'lucide-react';
import { api } from '../lib/api';
import type {
  BatchResultItem,
  HistoryItem,
  PredictionResult,
  SampleEmail,
} from '../types/api';
import { SignalDivergingBars } from './Charts';

interface ClassifierViewProps {
  samples: SampleEmail[];
  history: HistoryItem[];
  onPredicted: (subject: string, result: PredictionResult) => void;
  onClearHistory: () => void;
}

const DEFAULT_BATCH = `Subject: You won a FREE $1,000 gift card!
Click here immediately to claim your cash reward before midnight.
---
Subject: Code review on PR #412
Hey, I left two comments on the TypeScript API types. Let me know what you think.
---
Subject: URGENT: Verify your PayPal account now
Suspicious activity detected. Update your password and credit card PIN immediately.
---
Subject: Team Lunch Friday 12:30 PM
Anyone up for tacos near the park after our sprint retro?`;

export function ClassifierView({
  samples,
  history,
  onPredicted,
  onClearHistory,
}: ClassifierViewProps) {
  const [mode, setMode] = useState<'single' | 'batch'>('single');
  const [subject, setSubject] = useState(samples[0]?.subject ?? '');
  const [body, setBody] = useState(samples[0]?.body ?? '');
  const [result, setResult] = useState<PredictionResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [batchText, setBatchText] = useState(DEFAULT_BATCH);
  const [batchResults, setBatchResults] = useState<BatchResultItem[]>([]);
  const [batchLoading, setBatchLoading] = useState(false);

  async function runPredict(nextSubject = subject, nextBody = body) {
    if (!nextSubject.trim() && !nextBody.trim()) {
      setError('Please enter a subject or email body to classify.');
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const pred = await api.predict(nextSubject, nextBody);
      setResult(pred);
      onPredicted(nextSubject || '(no subject)', pred);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Prediction failed');
    } finally {
      setLoading(false);
    }
  }

  function applySample(sample: SampleEmail) {
    setMode('single');
    setSubject(sample.subject);
    setBody(sample.body);
    void runPredict(sample.subject, sample.body);
  }

  async function runBatch() {
    const blocks = batchText
      .split(/\n-{3,}\n/g)
      .map((b) => b.trim())
      .filter(Boolean);
    const parsed = blocks.map((block) => {
      const lines = block.split('\n');
      const first = lines[0] ?? '';
      if (/^subject:/i.test(first)) {
        return {
          subject: first.replace(/^subject:\s*/i, '').trim(),
          body: lines.slice(1).join(' ').trim(),
        };
      }
      return { subject: first.slice(0, 70), body: block };
    });
    if (!parsed.length) {
      setError('Add at least one email block separated by "---".');
      return;
    }
    setBatchLoading(true);
    setError(null);
    try {
      const rows = await api.predictBatch(parsed);
      setBatchResults(rows);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Batch classification failed');
    } finally {
      setBatchLoading(false);
    }
  }

  const spamPct = result ? result.spamProbability * 100 : 0;
  const hamPct = result ? result.hamProbability * 100 : 0;

  return (
    <div>
      <div className="page-intro">
        <div>
          <h1 className="page-title">Spam Email Classifier</h1>
          <p className="page-desc">
            Score any message in real time using Multinomial Naive Bayes with Laplace-smoothed
            n-gram log-likelihoods.
          </p>
        </div>
        <div className="segmented" role="tablist" aria-label="Classifier mode">
          <button
            type="button"
            className={mode === 'single' ? 'active' : ''}
            onClick={() => setMode('single')}
          >
            Single Email
          </button>
          <button
            type="button"
            className={mode === 'batch' ? 'active' : ''}
            onClick={() => setMode('batch')}
          >
            <Layers size={12} style={{ marginRight: 5, verticalAlign: -1 }} />
            Batch Mode
          </button>
        </div>
      </div>

      {error && (
        <div className="banner-error" role="alert">
          <span>{error}</span>
          <button type="button" className="btn btn-sm btn-ghost" onClick={() => setError(null)}>
            Dismiss
          </button>
        </div>
      )}

      {mode === 'single' ? (
        <>
          <div className="split-grid">
            {/* Composer */}
            <section className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Compose or Paste Email</h2>
                  <p className="card-subtitle">
                    Try a curated sample below or paste your own subject and body.
                  </p>
                </div>
                <button
                  type="button"
                  className="btn btn-sm btn-ghost"
                  onClick={() => {
                    setSubject('');
                    setBody('');
                    setResult(null);
                  }}
                >
                  <Eraser size={13} />
                  Clear
                </button>
              </div>
              <div className="card-body">
                {samples.length > 0 && (
                  <>
                    <div className="section-label">Quick Samples</div>
                    <div className="chip-group">
                      {samples.map((s) => (
                        <button
                          key={s.id}
                          type="button"
                          className="chip"
                          onClick={() => applySample(s)}
                        >
                          <span className={`chip-dot ${s.category}`} />
                          <span>{s.title}</span>
                        </button>
                      ))}
                    </div>
                  </>
                )}

                <div className="field">
                  <label className="field-label" htmlFor="email-subject">
                    <span>Subject line</span>
                    <span className="muted mono">{subject.length} chars</span>
                  </label>
                  <input
                    id="email-subject"
                    className="input"
                    value={subject}
                    onChange={(e) => setSubject(e.target.value)}
                    placeholder="e.g. URGENT: Verify your account now"
                  />
                </div>

                <div className="field">
                  <label className="field-label" htmlFor="email-body">
                    <span>Email body</span>
                    <span className="muted mono">
                      {body.trim() ? body.trim().split(/\s+/).length : 0} words
                    </span>
                  </label>
                  <textarea
                    id="email-body"
                    className="textarea"
                    value={body}
                    onChange={(e) => setBody(e.target.value)}
                    placeholder="Paste the email content here..."
                  />
                </div>

                <div className="flex-between">
                  <span className="muted" style={{ fontSize: 12 }}>
                    Tokenized with n-grams and log-odds scoring
                  </span>
                  <button
                    type="button"
                    className="btn btn-primary"
                    disabled={loading}
                    onClick={() => void runPredict()}
                  >
                    {loading ? (
                      <Loader2 size={15} className="spin" />
                    ) : (
                      <Send size={14} />
                    )}
                    <span>{loading ? 'Analyzing...' : 'Classify Email'}</span>
                  </button>
                </div>
              </div>
            </section>

            {/* Verdict */}
            <section className="card">
              <div className="card-header">
                <div>
                  <h2 className="card-title">
                    <Sparkles size={14} />
                    Classification Verdict
                  </h2>
                  <p className="card-subtitle">
                    Posterior probability, Bayes terms, and feature evidence
                  </p>
                </div>
                {result && (
                  <span className="badge badge-neutral mono">
                    {result.stats.latencyMs.toFixed(2)} ms
                  </span>
                )}
              </div>

              <div className="card-body">
                {!result ? (
                  <div className="empty-state">
                    <div className="empty-icon">
                      <Sparkles size={20} />
                    </div>
                    <p className="empty-title">Ready to inspect an email</p>
                    <p className="empty-desc">
                      Click a sample chip or press <strong>Classify Email</strong> to inspect
                      spam probability and highlighted n-gram signals.
                    </p>
                  </div>
                ) : (
                  <>
                    <div className={`verdict-hero ${result.label}`}>
                      <div>
                        <div className="verdict-label-row">
                          {result.label === 'spam' ? (
                            <AlertTriangle size={22} color="var(--spam)" />
                          ) : (
                            <CheckCircle2 size={22} color="var(--ham)" />
                          )}
                          <h3 className="verdict-title">
                            {result.label === 'spam' ? 'Spam Detected' : 'Legitimate (Ham)'}
                          </h3>
                        </div>
                        <div className="verdict-sub">
                          Log-odds score:{' '}
                          <span className="mono" style={{ fontWeight: 600 }}>
                            {result.logOdds >= 0 ? '+' : ''}
                            {result.logOdds.toFixed(3)}
                          </span>{' '}
                          · {result.stats.matchedVocabNgrams}/{result.stats.uniqueNgrams} unique
                          n-grams matched
                        </div>
                      </div>
                      <div style={{ textAlign: 'right' }}>
                        <div className="verdict-pct">
                          {(result.confidence * 100).toFixed(1)}%
                        </div>
                        <div className="verdict-sub">confidence</div>
                      </div>
                    </div>

                    <div className="prob-bar-wrap">
                      <div className="prob-bar-labels">
                        <span style={{ color: 'var(--spam)' }}>
                          Spam {spamPct.toFixed(1)}%
                        </span>
                        <span style={{ color: 'var(--ham)' }}>
                          Ham {hamPct.toFixed(1)}%
                        </span>
                      </div>
                      <div className="prob-bar">
                        <div className="prob-bar-spam" style={{ width: `${spamPct}%` }} />
                      </div>
                    </div>

                    <div className="math-grid">
                      <div className="math-box">
                        <div className="math-box-label">Log Prior (S / H)</div>
                        <div className="math-box-value">
                          {result.bayesBreakdown.logPriorSpam.toFixed(2)} /{' '}
                          {result.bayesBreakdown.logPriorHam.toFixed(2)}
                        </div>
                      </div>
                      <div className="math-box">
                        <div className="math-box-label">Spam Log-Likelihood</div>
                        <div className="math-box-value" style={{ color: 'var(--spam)' }}>
                          {result.bayesBreakdown.logLikelihoodSpam.toFixed(1)}
                        </div>
                      </div>
                      <div className="math-box">
                        <div className="math-box-label">Ham Log-Likelihood</div>
                        <div className="math-box-value" style={{ color: 'var(--ham)' }}>
                          {result.bayesBreakdown.logLikelihoodHam.toFixed(1)}
                        </div>
                      </div>
                    </div>

                    <div className="section-label">Top Contributing N-Grams</div>
                    <SignalDivergingBars items={result.contributions.slice(0, 10)} />
                  </>
                )}
              </div>
            </section>
          </div>

          {result && (
            <section className="card mt-20">
              <div className="card-header">
                <div>
                  <h2 className="card-title">Highlighted Evidence Map</h2>
                  <p className="card-subtitle">
                    Hover any highlighted token to see its combined log-odds contribution.
                  </p>
                </div>
                <div className="flex-row" style={{ fontSize: 11.5 }}>
                  <span className="badge badge-spam">Spam Driver</span>
                  <span className="badge badge-ham">Ham Driver</span>
                </div>
              </div>
              <div className="card-body">
                <div className="evidence-box">
                  {result.highlights.map((span, idx) => {
                    if (!span.token || Math.abs(span.score) < 0.08) {
                      return <span key={idx}>{span.text}</span>;
                    }
                    const intensity = Math.min(0.45, Math.abs(span.score) / 3.8);
                    const bg =
                      span.score > 0
                        ? `rgba(207, 46, 77, ${Math.max(0.11, intensity).toFixed(2)})`
                        : `rgba(12, 126, 87, ${Math.max(0.11, intensity).toFixed(2)})`;
                    const color = span.score > 0 ? '#8c172e' : '#06573b';
                    return (
                      <span
                        key={idx}
                        className="hl-token"
                        style={{ background: bg, color }}
                        title={`Token "${span.token}" · log-odds contribution: ${span.score > 0 ? '+' : ''}${span.score.toFixed(3)}`}
                      >
                        {span.text}
                      </span>
                    );
                  })}
                </div>
              </div>
            </section>
          )}

          {history.length > 0 && (
            <section className="card mt-20">
              <div className="card-header">
                <div>
                  <h2 className="card-title">
                    <Clock size={14} />
                    Recent Classifications
                  </h2>
                  <p className="card-subtitle">Stored locally in your browser session</p>
                </div>
                <button
                  type="button"
                  className="btn btn-sm btn-ghost"
                  onClick={onClearHistory}
                >
                  Clear history
                </button>
              </div>
              <div className="table-wrap">
                <table className="table">
                  <thead>
                    <tr>
                      <th>Subject</th>
                      <th>Verdict</th>
                      <th>Spam Prob</th>
                      <th>Log-Odds</th>
                      <th>N-Grams</th>
                      <th>Time</th>
                    </tr>
                  </thead>
                  <tbody>
                    {history.map((h) => (
                      <tr key={h.id}>
                        <td style={{ fontWeight: 600 }}>{h.subject}</td>
                        <td>
                          <span className={`badge badge-${h.label}`}>{h.label}</span>
                        </td>
                        <td className="mono">{(h.spamProbability * 100).toFixed(1)}%</td>
                        <td className="mono">
                          {h.logOdds >= 0 ? '+' : ''}
                          {h.logOdds.toFixed(2)}
                        </td>
                        <td className="mono muted">{h.ngramRange}</td>
                        <td className="muted" style={{ fontSize: 12 }}>
                          {h.timestamp}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </>
      ) : (
        <section className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Batch Email Classification</h2>
              <p className="card-subtitle">
                Separate multiple emails using a line containing <code>---</code>
              </p>
            </div>
            <button
              type="button"
              className="btn btn-primary"
              disabled={batchLoading}
              onClick={() => void runBatch()}
            >
              {batchLoading ? <Loader2 size={14} className="spin" /> : <Send size={14} />}
              <span>Score Batch</span>
            </button>
          </div>
          <div className="card-body">
            <textarea
              className="textarea mono"
              style={{ minHeight: 190, fontSize: 12.5 }}
              value={batchText}
              onChange={(e) => setBatchText(e.target.value)}
            />

            {batchResults.length > 0 && (
              <div className="table-wrap mt-20">
                <table className="table">
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>Subject</th>
                      <th>Verdict</th>
                      <th>Spam Prob</th>
                      <th>Log-Odds</th>
                      <th>Strongest Signal</th>
                    </tr>
                  </thead>
                  <tbody>
                    {batchResults.map((r) => (
                      <tr key={r.index}>
                        <td className="mono muted">{r.index}</td>
                        <td style={{ fontWeight: 600 }}>{r.subject}</td>
                        <td>
                          <span className={`badge badge-${r.label}`}>{r.label}</span>
                        </td>
                        <td className="mono">{(r.spamProbability * 100).toFixed(1)}%</td>
                        <td className="mono">
                          {r.logOdds >= 0 ? '+' : ''}
                          {r.logOdds.toFixed(2)}
                        </td>
                        <td className="mono">{r.topSignal}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        </section>
      )}
    </div>
  );
}
