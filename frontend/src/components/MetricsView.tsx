import type { ModelMetrics } from '../types/api';
import { ConfusionMatrixGrid, RocCurveChart } from './Charts';

interface MetricsViewProps {
  metrics: ModelMetrics | null;
}

export function MetricsView({ metrics }: MetricsViewProps) {
  if (!metrics) {
    return (
      <div className="card">
        <div className="card-body">Loading evaluation metrics...</div>
      </div>
    );
  }

  const kpis = [
    {
      label: 'Accuracy',
      value: `${(metrics.accuracy * 100).toFixed(1)}%`,
      foot: `${metrics.confusionMatrix.tp + metrics.confusionMatrix.tn}/${metrics.confusionMatrix.total} test emails`,
    },
    {
      label: 'Precision',
      value: `${(metrics.precision * 100).toFixed(1)}%`,
      foot: 'Flagged spam truly spam',
    },
    {
      label: 'Recall',
      value: `${(metrics.recall * 100).toFixed(1)}%`,
      foot: 'Actual spam caught',
    },
    {
      label: 'F1 Score',
      value: `${(metrics.f1 * 100).toFixed(1)}%`,
      foot: 'Harmonic mean of P & R',
    },
    {
      label: 'ROC AUC',
      value: metrics.auc.toFixed(3),
      foot: 'Ranking separability',
    },
    {
      label: 'Vocabulary',
      value: metrics.vocabulary.size.toLocaleString(),
      foot: `${metrics.trainMs.toFixed(1)} ms train time`,
    },
  ];

  return (
    <div>
      <div className="page-intro">
        <div>
          <h1 className="page-title">Model Evaluation &amp; Math</h1>
          <p className="page-desc">
            Held-out stratified test split ({metrics.datasetSplit.testTotal} emails) evaluated
            with {metrics.config.ngramMin}–{metrics.config.ngramMax} gram Multinomial Naive
            Bayes.
          </p>
        </div>
        <span className="badge badge-neutral mono">
          Train: {metrics.datasetSplit.trainTotal} · Test: {metrics.datasetSplit.testTotal}
        </span>
      </div>

      <div className="kpi-grid">
        {kpis.map((k) => (
          <div className="kpi-card" key={k.label}>
            <div className="kpi-label">{k.label}</div>
            <div className="kpi-value">{k.value}</div>
            <div className="kpi-foot">{k.foot}</div>
          </div>
        ))}
      </div>

      <div className="two-col">
        <section className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">Confusion Matrix</h2>
              <p className="card-subtitle">
                Breakdown of predicted vs actual labels on the test split
              </p>
            </div>
          </div>
          <div className="card-body">
            <ConfusionMatrixGrid matrix={metrics.confusionMatrix} />
          </div>
        </section>

        <section className="card">
          <div className="card-header">
            <div>
              <h2 className="card-title">ROC Curve</h2>
              <p className="card-subtitle">
                True Positive Rate vs False Positive Rate across thresholds
              </p>
            </div>
          </div>
          <div className="card-body">
            <RocCurveChart points={metrics.rocCurve} auc={metrics.auc} />
          </div>
        </section>
      </div>

      {/* How the math works */}
      <section className="card mt-20">
        <div className="card-header">
          <div>
            <h2 className="card-title">Under the Hood: Multinomial Naive Bayes + N-Grams</h2>
            <p className="card-subtitle">
              Exact equations computed by the Python backend for the active model
            </p>
          </div>
        </div>
        <div className="card-body">
          <div className="two-col">
            <div className="formula-card">
              <div className="formula-dim"># 1. Bayes Decision Rule (in log space)</div>
              <div>
                <span className="formula-accent">score(c | d)</span> = log P(c) + Σ count(g, d) ·
                log P(g | c)
              </div>
              <br />
              <div className="formula-dim"># 2. Laplace-Smoothed N-Gram Likelihood</div>
              <div>
                <span className="formula-accent">P(g | c)</span> = (count(g, c) + α) / (Σ count(g′,
                c) + α · |V|)
              </div>
              <br />
              <div className="formula-dim"># 3. Active Log-Odds → Spam Probability</div>
              <div>
                <span className="formula-spam">P(spam | d)</span> = σ(score(spam | d) −{' '}
                <span className="formula-ham">score(ham | d)</span>)
              </div>
            </div>

            <div>
              <div className="section-label">Active Model Parameters</div>
              <div className="table-wrap">
                <table className="table">
                  <tbody>
                    <tr>
                      <td className="muted">N-Gram Range</td>
                      <td className="mono" style={{ fontWeight: 600 }}>
                        ({metrics.config.ngramMin}, {metrics.config.ngramMax})
                      </td>
                    </tr>
                    <tr>
                      <td className="muted">Smoothing α</td>
                      <td className="mono" style={{ fontWeight: 600 }}>
                        {metrics.config.alpha.toFixed(2)}
                      </td>
                    </tr>
                    <tr>
                      <td className="muted">Vocabulary by Order</td>
                      <td className="mono">
                        {Object.entries(metrics.vocabulary.byOrder)
                          .map(([ord, cnt]) => `${ord}-gram: ${cnt}`)
                          .join(' · ')}
                      </td>
                    </tr>
                    <tr>
                      <td className="muted">Token Totals (Spam / Ham)</td>
                      <td className="mono">
                        {metrics.vocabulary.spamTokens.toLocaleString()} /{' '}
                        {metrics.vocabulary.hamTokens.toLocaleString()}
                      </td>
                    </tr>
                    <tr>
                      <td className="muted">Stopwords / Normalization</td>
                      <td className="mono">
                        {metrics.config.removeStopwords ? 'Removed' : 'Kept'} ·{' '}
                        {metrics.config.normalizeTokens ? 'Normalized' : 'Raw'}
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      </section>

      {metrics.misclassified.length > 0 && (
        <section className="card mt-20">
          <div className="card-header">
            <div>
              <h2 className="card-title">Misclassified Test Emails</h2>
              <p className="card-subtitle">
                Errors made on the held-out evaluation split — useful for tuning α or n-grams
              </p>
            </div>
          </div>
          <div className="table-wrap">
            <table className="table">
              <thead>
                <tr>
                  <th>Subject</th>
                  <th>Actual</th>
                  <th>Predicted</th>
                  <th>Spam Prob</th>
                </tr>
              </thead>
              <tbody>
                {metrics.misclassified.map((m) => (
                  <tr key={m.id}>
                    <td style={{ fontWeight: 600 }}>{m.subject}</td>
                    <td>
                      <span className={`badge badge-${m.actual}`}>{m.actual}</span>
                    </td>
                    <td>
                      <span className={`badge badge-${m.predicted}`}>{m.predicted}</span>
                    </td>
                    <td className="mono">{(m.spamProbability * 100).toFixed(1)}%</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
}
