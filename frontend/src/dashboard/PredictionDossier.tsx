import { estimateText } from './predictionMetrics'

import { useData } from './client'
import { State } from './shared'
import { pct, valid } from './format'
import { type Estimator, type Estimate, type Prediction } from './predictionTypes'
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
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      <div className="bento-seg-pill" style={{ width: '100%' }}>
        {['Amount', 'Shares'].map((v) => (
          <button
            key={v}
            type="button"
            style={{ flex: 1 }}
            aria-pressed={kind === v}
            onClick={() => {
              setKind(v)
              setInput(v === 'Amount' ? '50000' : '')
            }}
          >
            {v === 'Amount' ? 'Amount (₹)' : 'Shares'}
          </button>
        ))}
      </div>
      <div
        style={{
          display: 'flex',
          alignItems: 'baseline',
          justifyContent: 'space-between',
          gap: 8,
          padding: '4px 2px',
          borderBottom: '1px solid var(--border-subtle)',
        }}
      >
        <input
          aria-label={kind === 'Amount' ? 'Position amount (₹)' : 'Share count'}
          type="number"
          min="0"
          placeholder={kind === 'Amount' ? '50000' : 'Shares'}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          style={{
            border: 'none',
            background: 'transparent',
            fontSize: 28,
            fontWeight: 700,
            letterSpacing: '-0.03em',
            width: '100%',
            minHeight: 38,
            padding: 0,
            outline: 'none',
          }}
        />
        <span style={{ fontSize: 13, fontWeight: 600, color: 'var(--text-muted)', flexShrink: 0 }}>
          {kind === 'Amount' ? '₹ INR' : 'QTY'}
        </span>
      </div>
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
        {[10000, 25000, 50000, 100000, 500000].map((v, i) => {
          const active = kind === 'Amount' && Number(input) === v
          return (
            <button
              key={v}
              type="button"
              aria-pressed={active}
              onClick={() => {
                setKind('Amount')
                setInput(String(v))
              }}
              style={{
                minHeight: 28,
                padding: '0 10px',
                borderRadius: 9999,
                fontSize: 11.5,
                fontWeight: 600,
                border: active ? 'none' : '1px solid var(--border-control)',
                background: active ? 'var(--bg-obsidian)' : 'var(--bg-surface-subtle)',
                color: active ? '#ffffff' : 'var(--text-secondary)',
                cursor: 'pointer',
              }}
            >
              ₹{['10k', '25k', '50k', '1L', '5L'][i]}
            </button>
          )
        })}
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
      <div
        className="modelBar"
        aria-hidden="true"
        style={{ marginTop: 4, fontSize: 11, color: 'var(--text-muted)' }}
      >
        <span style={{ background: 'none', height: 'auto' }} />
        <div
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            gap: 8,
            whiteSpace: 'nowrap',
            width: '100%',
            paddingRight: 10,
            overflow: 'visible',
          }}
        >
          {ticks.map((t) => (
            <small key={t} style={{ whiteSpace: 'nowrap', display: 'inline-block' }}>
              {t}
            </small>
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
          <h2>Analytical engines · Volatility &amp; Liquidity</h2>
          <b className="shadow-tag">21-session horizon</b>
        </div>
        <div className="quant-grid" style={{ gap: 32 }}>
          <div style={{ minWidth: 0, overflow: 'hidden' }}>
            {d.anomaly_date ? (
              <p className="notice amber">Volatility and liquidity estimates withheld at split boundary</p>
            ) : (
              <>
                <h3>Volatility · daily move</h3>
                <ModelBars
                  rows={[
                    ['Overall Volatility (Yang–Zhang)', m.pairwise_risk_ranking.prediction],
                    ['Overnight Swing Volatility', m.volatility_yz.prediction],
                    ['Vol60 baseline', m.pairwise_risk_ranking.baselines.vol60],
                  ]}
                />
                <h3>Liquidity risk probability</h3>
                <ModelBars
                  prob
                  rows={[
                    ['Liquidity Risk', m.liquidity_regime.prediction],
                  ]}
                />
              </>
            )}
          </div>
        </div>
      </section>
      <details className="prediction-tier">
        <summary>Methodology &amp; historical evidence</summary>
        <p>
          Six approved prediction engines across five domains: Overall Volatility (Yang–Zhang), Overnight Swing Volatility,
          Liquidity Risk, Settlement Delivery, Downside Floor (10th percentile), and Broad Return Ranking.
        </p>
        <Link href="/track-record">Review historical evidence →</Link>
      </details>
    </>
  )
}
