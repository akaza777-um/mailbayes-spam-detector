import type {
  ConfusionMatrix,
  NgramComparisonRow,
  NgramContribution,
  RocPoint,
} from '../types/api';

export function SignalDivergingBars({ items }: { items: NgramContribution[] }) {
  if (!items.length) {
    return (
      <p className="muted" style={{ fontSize: 12.5, margin: 0 }}>
        No matching vocabulary n-grams found in this message.
      </p>
    );
  }

  const maxAbs = Math.max(...items.map((i) => Math.abs(i.impact)), 0.5);

  return (
    <div className="signal-list">
      {items.map((item) => {
        const pct = Math.min(48, (Math.abs(item.impact) / maxAbs) * 48);
        const isSpam = item.impact >= 0;
        return (
          <div className="signal-row" key={`${item.ngram}-${item.order}`}>
            <div
              className="signal-name"
              title={`"${item.ngram}" (${item.order}-gram) · spam: ${item.spamCount}, ham: ${item.hamCount}, count: ${item.count}`}
            >
              {item.ngram}
            </div>
            <div className="signal-track">
              <div className="signal-center" />
              <div
                className={`signal-fill ${isSpam ? 'spam' : 'ham'}`}
                style={{ width: `${pct}%` }}
              />
            </div>
            <div className={`signal-val ${isSpam ? 'spam' : 'ham'}`}>
              {isSpam ? '+' : ''}
              {item.impact.toFixed(2)}
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function RocCurveChart({ points, auc }: { points: RocPoint[]; auc: number }) {
  const width = 420;
  const height = 270;
  const pad = { top: 18, right: 20, bottom: 40, left: 46 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;

  const x = (v: number) => pad.left + v * innerW;
  const y = (v: number) => pad.top + (1 - v) * innerH;

  const linePath = points
    .map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${x(p.fpr).toFixed(1)} ${y(p.tpr).toFixed(1)}`)
    .join(' ');

  const areaPath = `${linePath} L ${x(1).toFixed(1)} ${y(0).toFixed(1)} L ${x(0).toFixed(1)} ${y(0).toFixed(1)} Z`;

  const ticks = [0, 0.25, 0.5, 0.75, 1];

  return (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      style={{ width: '100%', height: 'auto', display: 'block' }}
      role="img"
      aria-label={`ROC curve with AUC ${auc.toFixed(3)}`}
    >
      {ticks.map((t) => (
        <g key={t}>
          <line
            x1={x(0)}
            y1={y(t)}
            x2={x(1)}
            y2={y(t)}
            stroke="#e8e8e2"
            strokeWidth="1"
          />
          <line
            x1={x(t)}
            y1={y(0)}
            x2={x(t)}
            y2={y(1)}
            stroke="#e8e8e2"
            strokeWidth="1"
          />
          <text
            x={pad.left - 8}
            y={y(t) + 4}
            textAnchor="end"
            fontSize="10.5"
            fill="#82827a"
            fontFamily="JetBrains Mono, monospace"
          >
            {t.toFixed(2)}
          </text>
          <text
            x={x(t)}
            y={height - 18}
            textAnchor="middle"
            fontSize="10.5"
            fill="#82827a"
            fontFamily="JetBrains Mono, monospace"
          >
            {t.toFixed(2)}
          </text>
        </g>
      ))}

      <line
        x1={x(0)}
        y1={y(0)}
        x2={x(1)}
        y2={y(1)}
        stroke="#b8b8ae"
        strokeWidth="1.2"
        strokeDasharray="4 4"
      />

      <path d={areaPath} fill="rgba(54, 71, 217, 0.12)" />
      <path d={linePath} fill="none" stroke="#3647d9" strokeWidth="2.4" strokeLinejoin="round" />

      {points.map((pt, i) => (
        <circle key={i} cx={x(pt.fpr)} cy={y(pt.tpr)} r="2.8" fill="#3647d9">
          <title>
            Threshold {pt.threshold.toFixed(2)} · FPR {(pt.fpr * 100).toFixed(1)}% · TPR{' '}
            {(pt.tpr * 100).toFixed(1)}%
          </title>
        </circle>
      ))}

      <text
        x={pad.left + innerW / 2}
        y={height - 2}
        textAnchor="middle"
        fontSize="11"
        fontWeight="600"
        fill="#52524c"
      >
        False Positive Rate (1 − Specificity)
      </text>
      <text
        transform={`translate(12, ${pad.top + innerH / 2}) rotate(-90)`}
        textAnchor="middle"
        fontSize="11"
        fontWeight="600"
        fill="#52524c"
      >
        True Positive Rate (Recall)
      </text>
      <rect
        x={x(0.56)}
        y={y(0.24)}
        width="148"
        height="32"
        rx="7"
        fill="#ffffff"
        stroke="#e3e3dc"
      />
      <text
        x={x(0.56) + 12}
        y={y(0.24) + 20}
        fontSize="11.5"
        fontWeight="700"
        fill="#151513"
        fontFamily="JetBrains Mono, monospace"
      >
        AUC = {auc.toFixed(4)}
      </text>
    </svg>
  );
}

export function NgramComparisonChart({ rows }: { rows: NgramComparisonRow[] }) {
  const width = 620;
  const height = 250;
  const pad = { top: 22, right: 16, bottom: 48, left: 42 };
  const innerW = width - pad.left - pad.right;
  const innerH = height - pad.top - pad.bottom;

  const series = [
    { key: 'accuracy' as const, label: 'Accuracy', color: '#3647d9' },
    { key: 'precision' as const, label: 'Precision', color: '#0c7e57' },
    { key: 'f1' as const, label: 'F1 Score', color: '#cf2e4d' },
  ];

  const yMin = 0.5;
  const y = (v: number) => {
    const clamped = Math.max(yMin, Math.min(1, v));
    return pad.top + ((1 - clamped) / (1 - yMin)) * innerH;
  };

  const groupW = innerW / Math.max(1, rows.length);
  const barW = Math.min(20, (groupW - 22) / series.length);

  return (
    <div>
      <div className="flex-row mb-12" style={{ gap: 16, fontSize: 12 }}>
        {series.map((s) => (
          <span key={s.key} style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <span
              style={{
                width: 10,
                height: 10,
                borderRadius: 3,
                background: s.color,
                display: 'inline-block',
              }}
            />
            <span style={{ color: 'var(--ink-secondary)', fontWeight: 600 }}>{s.label}</span>
          </span>
        ))}
      </div>
      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: '100%', height: 'auto', display: 'block' }}
        role="img"
        aria-label="N-gram model comparison bar chart"
      >
        {[0.5, 0.625, 0.75, 0.875, 1].map((t) => (
          <g key={t}>
            <line
              x1={pad.left}
              y1={y(t)}
              x2={width - pad.right}
              y2={y(t)}
              stroke="#e8e8e2"
              strokeWidth="1"
            />
            <text
              x={pad.left - 7}
              y={y(t) + 3.5}
              textAnchor="end"
              fontSize="10"
              fill="#82827a"
              fontFamily="JetBrains Mono, monospace"
            >
              {Math.round(t * 100)}%
            </text>
          </g>
        ))}

        {rows.map((row, idx) => {
          const groupStart = pad.left + idx * groupW;
          const totalBarsW = series.length * barW + (series.length - 1) * 4;
          const offsetX = groupStart + (groupW - totalBarsW) / 2;
          return (
            <g key={row.label}>
              {series.map((s, sIdx) => {
                const val = row[s.key];
                const barTop = y(val);
                const barH = Math.max(2, y(yMin) - barTop);
                const bx = offsetX + sIdx * (barW + 4);
                return (
                  <rect
                    key={s.key}
                    x={bx}
                    y={barTop}
                    width={barW}
                    height={barH}
                    rx="4"
                    fill={s.color}
                    opacity={0.92}
                  >
                    <title>
                      {row.label} · {s.label}: {(val * 100).toFixed(1)}%
                    </title>
                  </rect>
                );
              })}
              <text
                x={groupStart + groupW / 2}
                y={height - 26}
                textAnchor="middle"
                fontSize="10.5"
                fontWeight="600"
                fill="#151513"
              >
                {row.label.replace(' (', '\n').split('\n')[0]}
              </text>
              <text
                x={groupStart + groupW / 2}
                y={height - 12}
                textAnchor="middle"
                fontSize="10"
                fill="#82827a"
                fontFamily="JetBrains Mono, monospace"
              >
                ({row.ngramMin}–{row.ngramMax}) · {row.vocabSize} terms
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function ConfusionMatrixGrid({ matrix }: { matrix: ConfusionMatrix }) {
  const total = Math.max(1, matrix.total);
  const pct = (n: number) => `${((n / total) * 100).toFixed(1)}%`;

  return (
    <div className="cm-grid">
      <div />
      <div className="cm-axis">Pred: Ham</div>
      <div className="cm-axis">Pred: Spam</div>

      <div className="cm-axis">Actual: Ham</div>
      <div className="cm-cell good">
        <div className="cm-cell-count">{matrix.tn}</div>
        <div className="cm-cell-name">True Negative</div>
        <div className="cm-cell-pct">{pct(matrix.tn)} of test set</div>
      </div>
      <div className="cm-cell bad">
        <div className="cm-cell-count">{matrix.fp}</div>
        <div className="cm-cell-name">False Positive</div>
        <div className="cm-cell-pct">{pct(matrix.fp)} ham flagged</div>
      </div>

      <div className="cm-axis">Actual: Spam</div>
      <div className="cm-cell bad">
        <div className="cm-cell-count">{matrix.fn}</div>
        <div className="cm-cell-name">False Negative</div>
        <div className="cm-cell-pct">{pct(matrix.fn)} spam missed</div>
      </div>
      <div className="cm-cell good">
        <div className="cm-cell-count">{matrix.tp}</div>
        <div className="cm-cell-name">True Positive</div>
        <div className="cm-cell-pct">{pct(matrix.tp)} caught</div>
      </div>
    </div>
  );
}
