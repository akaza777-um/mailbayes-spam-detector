import { useEffect, useState } from 'react';
import { Loader2, Plus, Search } from 'lucide-react';
import { api } from '../lib/api';
import type { DatasetResponse, Label, ModelMetrics } from '../types/api';

interface DatasetViewProps {
  onDatasetUpdated: (metrics: ModelMetrics) => void;
}

export function DatasetView({ onDatasetUpdated }: DatasetViewProps) {
  const [data, setData] = useState<DatasetResponse | null>(null);
  const [labelFilter, setLabelFilter] = useState<'all' | Label>('all');
  const [search, setSearch] = useState('');
  const [error, setError] = useState<string | null>(null);

  const [newLabel, setNewLabel] = useState<Label>('spam');
  const [newSubject, setNewSubject] = useState('');
  const [newBody, setNewBody] = useState('');
  const [saving, setSaving] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);

  async function load(filter = labelFilter, q = search) {
    try {
      const res = await api.getDataset({
        label: filter === 'all' ? '' : filter,
        q,
      });
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load dataset');
    }
  }

  useEffect(() => {
    void load();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  async function handleAdd(e: React.FormEvent) {
    e.preventDefault();
    if (!newSubject.trim() && !newBody.trim()) {
      setError('Enter a subject or body before adding an example.');
      return;
    }
    setSaving(true);
    setError(null);
    setNotice(null);
    try {
      const res = await api.addTrainingEmail({
        label: newLabel,
        subject: newSubject.trim(),
        body: newBody.trim(),
      });
      onDatasetUpdated(res.metrics);
      setNewSubject('');
      setNewBody('');
      setNotice(
        `Added labeled ${newLabel} email & retrained model (Accuracy: ${(res.metrics.accuracy * 100).toFixed(1)}%).`,
      );
      await load(labelFilter, search);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not add training email');
    } finally {
      setSaving(false);
    }
  }

  return (
    <div>
      <div className="page-intro">
        <div>
          <h1 className="page-title">Training Dataset</h1>
          <p className="page-desc">
            Explore the labeled email corpus or teach MailBayes new spam and ham examples on the
            fly.
          </p>
        </div>
        {data && (
          <div className="flex-row">
            <span className="badge badge-neutral mono">{data.summary.total} emails</span>
            <span className="badge badge-spam mono">{data.summary.spamCount} spam</span>
            <span className="badge badge-ham mono">{data.summary.hamCount} ham</span>
          </div>
        )}
      </div>

      {error && <div className="banner-error">{error}</div>}
      {notice && <div className="banner-success">{notice}</div>}

      <section className="card">
        <div className="card-header">
          <div>
            <h2 className="card-title">
              <Plus size={14} />
              Add Labeled Email &amp; Retrain
            </h2>
            <p className="card-subtitle">
              Appends directly to <code>backend/data/emails.csv</code> and retrains live
            </p>
          </div>
        </div>
        <div className="card-body">
          <form onSubmit={(e) => void handleAdd(e)}>
            <div className="two-col">
              <div className="field">
                <label className="field-label" htmlFor="add-subject">
                  Subject
                </label>
                <input
                  id="add-subject"
                  className="input"
                  value={newSubject}
                  onChange={(e) => setNewSubject(e.target.value)}
                  placeholder="Subject line..."
                />
              </div>
              <div className="field">
                <span className="field-label">Label</span>
                <div className="segmented" style={{ width: 'fit-content', marginTop: 2 }}>
                  <button
                    type="button"
                    className={newLabel === 'spam' ? 'active' : ''}
                    onClick={() => setNewLabel('spam')}
                  >
                    Spam
                  </button>
                  <button
                    type="button"
                    className={newLabel === 'ham' ? 'active' : ''}
                    onClick={() => setNewLabel('ham')}
                  >
                    Ham (Legitimate)
                  </button>
                </div>
              </div>
            </div>

            <div className="field">
              <label className="field-label" htmlFor="add-body">
                Body
              </label>
              <textarea
                id="add-body"
                className="textarea"
                style={{ minHeight: 82 }}
                value={newBody}
                onChange={(e) => setNewBody(e.target.value)}
                placeholder="Email body content..."
              />
            </div>

            <button type="submit" className="btn btn-dark" disabled={saving}>
              {saving ? <Loader2 size={14} className="spin" /> : <Plus size={14} />}
              <span>{saving ? 'Saving & retraining...' : 'Add Example & Retrain'}</span>
            </button>
          </form>
        </div>
      </section>

      <section className="card mt-20">
        <div className="card-header">
          <div>
            <h2 className="card-title">Browse Corpus</h2>
            <p className="card-subtitle">
              {data ? `Showing ${data.rows.length} rows · Avg ${data.summary.avgWords} words/email` : ''}
            </p>
          </div>
          <div className="flex-row">
            <div className="segmented">
              {(['all', 'spam', 'ham'] as const).map((f) => (
                <button
                  key={f}
                  type="button"
                  className={labelFilter === f ? 'active' : ''}
                  onClick={() => {
                    setLabelFilter(f);
                    void load(f, search);
                  }}
                >
                  {f.toUpperCase()}
                </button>
              ))}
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
                style={{ paddingLeft: 29, height: 32, width: 200, fontSize: 12.5 }}
                placeholder="Filter emails..."
                value={search}
                onChange={(e) => {
                  setSearch(e.target.value);
                  void load(labelFilter, e.target.value);
                }}
              />
            </div>
          </div>
        </div>
        <div className="table-wrap" style={{ maxHeight: 480, overflowY: 'auto' }}>
          <table className="table">
            <thead>
              <tr>
                <th>ID</th>
                <th>Label</th>
                <th>Split</th>
                <th>Subject &amp; Snippet</th>
                <th>Words</th>
              </tr>
            </thead>
            <tbody>
              {(data?.rows ?? []).map((row) => (
                <tr key={row.id}>
                  <td className="mono muted">#{row.id}</td>
                  <td>
                    <span className={`badge badge-${row.label}`}>{row.label}</span>
                  </td>
                  <td>
                    <span className="badge badge-neutral">{row.split}</span>
                  </td>
                  <td style={{ maxWidth: 560 }}>
                    <div style={{ fontWeight: 600 }}>{row.subject}</div>
                    <div
                      className="muted"
                      style={{
                        fontSize: 12,
                        whiteSpace: 'nowrap',
                        overflow: 'hidden',
                        textOverflow: 'ellipsis',
                      }}
                    >
                      {row.body}
                    </div>
                  </td>
                  <td className="mono muted">{row.wordCount}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
}
