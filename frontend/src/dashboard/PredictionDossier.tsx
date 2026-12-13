import { estimateText } from './predictionMetrics'

import { useData } from './client'
import { State } from './shared'
import { pct, valid } from './format'
import { beta, estimatorLabels, type Estimator, type Estimate, type Prediction } from './predictionTypes'
import { Link } from './ui'
const baselineName: Record<string, string> = {
  vol60: 'Recent 60-session movement',
  har_normal: 'HAR normal',
  vol60_normal: '60-session normal',
  persistence: 'Persistence rule',
  calibrated_persistence: 'Calibrated persistence',
  logistic: 'Logistic comparator',
  original: 'Original model',
  range_log_mse: 'Range model',
  yang_zhang_persistence: 'Trailing Yang–Zhang',
  control: 'Control model',
}
export function ComparisonValue({
  id,
  entry,
  showBaselines = true,
}: {
  id: Estimator
  entry: Estimate
  showBaselines?: boolean
}) {
  return (
    <>
      <strong>{estimateText(id, entry.prediction)}</strong>
      {entry.status !== 'available' && (
        <small
          className={entry.status === 'under_review' ? 'amber' : ''}
          title={entry.status === 'under_review' ? undefined : (entry.reason ?? undefined)}
        >
          {entry.status === 'under_review' ? 'Under review' : 'Unavailable'}
          {entry.status !== 'under_review' && entry.reason ? ' · ' + entry.reason : ''}
        </small>
      )}
      {showBaselines &&
        Object.entries(entry.baselines).map(([k, n]) => (
          <small key={k}>
            {baselineName[k] ?? k} · {estimateText(id, n)}
          </small>
        ))}
    </>
  )
}
export function PositionSizer({
  kind,
  input,
  setKind,
  setInput,
}: {
  kind: string
  input: string
  setKind: (v: string) => void
  setInput: (v: string) => void
}) {
  return (
    <div className="position-sizer line">
      <b>Position risk sizer</b>
      <div className="switch">
        {['Amount', 'Shares'].map((v) => (
          <button
            key={v}
            aria-pressed={kind === v}
            onClick={() => {
              setKind(v)
              setInput(v === 'Amount' ? '50000' : '')
            }}
          >
            {v}
          </button>
        ))}
      </div>
      <input
        aria-label={kind === 'Amount' ? 'Position amount (₹)' : 'Share count'}
        type="number"
        min="0"
        placeholder={kind}
        value={input}
        onChange={(e) => setInput(e.target.value)}
      />
      <div className="chips">
        {[25000, 50000, 100000, 500000].map((v, i) => (
          <button
            key={v}
            aria-pressed={kind === 'Amount' && Number(input) === v}
            onClick={() => {
              setKind('Amount')
              setInput(String(v))
            }}
          >
            ₹{['25k', '50k', '1L', '5L'][i]}
          </button>
        ))}
      </div>
    </div>
  )
}
function ModelBars({ rows, prob = false }: { rows: [string, number | null, number?][]; prob?: boolean }) {
  const ceilPct = prob ? 100 : Math.max(1, Math.ceil(Math.max(0.001, ...rows.map((r) => r[1] ?? 0)) * 100))
  const max = prob ? 1 : ceilPct / 100
  const ticks = prob
    ? ['0%', '25%', '50%', '75%', '100%']
    : ceilPct <= 4
      ? Array.from({ length: ceilPct + 1 }, (_, i) => `${i}%`)
      : ['0%', `${Math.round(ceilPct / 2)}%`, `${ceilPct}%`]
  return (
    <>
      {rows.map(([k, v, base]) => (
        <div className="modelBar" key={k}>
          {k}
          <span>
            {valid(v) && <i style={{ width: (v / max) * 100 + '%' }} />}
            {valid(base) && <em style={{ left: base * 100 + '%' }} />}
          </span>
          <b>{pct(v)}</b>
        </div>
      ))}
      <div className="modelBar" aria-hidden="true" style={{ marginTop: 2, fontSize: 11, color: 'var(--text-2)' }}>
        <span style={{ background: 'none', height: 'auto' }} />
        <div style={{ display: 'flex', justifyContent: 'space-between' }}>
          {ticks.map((t) => (
            <small key={t}>{t}</small>
          ))}
        </div>
        <span style={{ background: 'none', height: 'auto' }} />
      </div>
    </>
  )
}
export function PredictionDossier({ symbol }: { symbol: string }) {
  const resource = useData<Prediction>('/stocks/' + encodeURIComponent(symbol) + '/predictions')
  const d = resource.value?.data
  if (!d) return <State request={resource} />
  const m = d.modules
  return (
    <>
      <section className="prediction-tier">
        <div className="line">
          <h2>Challenger and experimental estimates</h2>
          <b className="shadow-tag">Shadow · Research</b>
        </div>
        <div className="quant-grid">
          <div>
            {d.anomaly_date ? (
              <p className="notice amber">Model consensus withheld at split boundary</p>
            ) : (
              <>
                <h3>Model consensus · daily move</h3>
                <ModelBars
                  rows={[
                    ['Primary', m.pairwise_risk_ranking.prediction],
                    ['Huber + range', m.volatility_huber_range.prediction],
                    ['Yang–Zhang', m.volatility_yz.prediction],
                    ['Vol60', m.pairwise_risk_ranking.baselines.vol60],
                  ]}
                />
                <h3>Trading cost probability</h3>
                <ModelBars
                  prob
                  rows={[
                    ['Primary', m.liquidity_regime.prediction],
                    ['Challenger', m.liquidity_challenger.prediction],
                  ]}
                />
                {Object.entries(d.agreement).map(
                  ([k, a]) =>
                    a && (
                      <small key={k}>
                        {k === 'volatility' ? 'Volatility' : k === 'liquidity' ? 'Liquidity' : k} spread ·{' '}
                        {(100 * a.spread).toFixed(2)} pp ({a.level}){' '}
                      </small>
                    ),
                )}
              </>
            )}
          </div>
          <div>
            <h3>Overnight gap risk</h3>
            {d.anomaly_date ? (
              <p className="notice amber">Overnight gap estimates withheld at split boundary</p>
            ) : (
              (['gap_1d', 'gap_21d'] as const).map((k, i) => {
                const a = m[k],
                  base = a.baselines.calibrated_persistence
                return (
                  <div key={k}>
                    <ModelBars
                      prob
                      rows={[[i ? '21D regime' : '1D gap ≥2% down', a.prediction, base ?? undefined]]}
                    />
                    <small>
                      {i ? 'Elevated gap regime' : 'Opening at least 2% below reference close'} · Baseline tick{' '}
                      {pct(base)}
                    </small>
                  </div>
                )
              })
            )}
            <div style={{ marginTop: 16, paddingTop: 12, borderTop: '1px solid var(--border)' }}>
              <h3>Observed beta · 60 sessions</h3>
              <p className="line">
                <span>
                  <b>{valid(d.beta_60) ? d.beta_60.toFixed(2) + '×' : '—'}</b> vs NIFTY 50
                </span>
                {valid(d.beta_60) && (
                  <span className={'tag ' + (d.beta_60 < 0.8 ? 'b0' : d.beta_60 > 1.2 ? 'b2' : 'b1')}>
                    {d.beta_60 < 0.8 ? 'Defensive' : d.beta_60 > 1.2 ? 'Aggressive' : 'Market-like'}
                  </span>
                )}
              </p>
            </div>
          </div>
        </div>
      </section>
      <details className="prediction-tier">
        <summary>Withheld, rejected and archived models</summary>
        {beta.map((id) => (
          <p key={id}>
            {estimatorLabels[id]} · <ComparisonValue id={id} entry={m[id]} />
          </p>
        ))}
        <dl>
          {Object.entries(d.research_status).map(([key, status]) => (
            <div key={key}>
              <dt>
                {{
                  market_r2: 'Market-driven R²',
                  filing_activity: 'Filing activity',
                  legacy: 'Legacy price and excess-return studies',
                  beta: 'Forward beta',
                }[key] ?? key}
              </dt>
              <dd>{status}</dd>
            </div>
          ))}
        </dl>
        <p>
          The archived pilot covered 16 listings and ended in September 2026. Sentiment was outside model
          inputs. Eligible pilot observations appear in the stock’s archived disclosure.
        </p>
        <Link href="/track-record">Review historical evidence →</Link>
      </details>
    </>
  )
}
