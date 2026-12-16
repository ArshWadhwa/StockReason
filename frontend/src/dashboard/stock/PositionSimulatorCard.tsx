import { count, priceInr, valid, wholeInr } from '../format'
import type { Row } from '../selectors'
import { StockHeading } from './StockHeading'
import { computePositionSimulation } from './stockMetrics'

const PRESETS = [
  { value: 10000, label: '₹10k' },
  { value: 25000, label: '₹25k' },
  { value: 50000, label: '₹50k' },
  { value: 100000, label: '₹1L' },
  { value: 500000, label: '₹5L' },
]

export function PositionSimulatorCard({
  row,
  mode,
  setMode,
  rawInput,
  setRawInput,
}: {
  row: Pick<Row, 'close' | 'volatility_warning' | 'daily_rms_return' | 'raw_return_floor'>
  mode: 'Amount' | 'Shares'
  setMode: (m: 'Amount' | 'Shares') => void
  rawInput: string
  setRawInput: (v: string) => void
}) {
  const quarantined = Boolean(row.volatility_warning)
  const sim = computePositionSimulation({
    mode,
    rawInput,
    close: row.close,
    dailyRms: row.daily_rms_return,
    rawFloor: row.raw_return_floor,
    quarantined,
  })

  return (
    <article className="st-card st-surf-cream st-span-6" aria-label="Position Simulator">
      <StockHeading
        line1="POSITION"
        line2="SIMULATOR"
        right={
          <div className="st-seg-bar" role="group" aria-label="Position input mode">
            {(['Amount', 'Shares'] as const).map((m) => (
              <button
                key={m}
                type="button"
                aria-pressed={mode === m}
                onClick={() => {
                  setMode(m)
                  setRawInput(m === 'Amount' ? '50000' : sim.wholeShares > 0 ? String(sim.wholeShares) : '100')
                }}
              >
                {m === 'Amount' ? '₹ INR' : 'Shares'}
              </button>
            ))}
          </div>
        }
      />

      <div className="st-sim-input-row">
        <input
          className="st-sim-input"
          type="number"
          min="0"
          step={mode === 'Shares' ? '1' : '100'}
          aria-label={mode === 'Amount' ? 'Requested capital in INR' : 'Number of whole shares'}
          value={rawInput}
          onChange={(e) => setRawInput(e.target.value)}
        />
        <span style={{ fontSize: 13, fontWeight: 700, color: 'var(--card-muted)', flexShrink: 0 }}>
          {mode === 'Amount' ? 'INR' : 'SHARES'}
        </span>
      </div>

      <div className="st-preset-row">
        {PRESETS.map((p) => {
          const active = mode === 'Amount' && Number(rawInput) === p.value
          return (
            <button
              key={p.value}
              type="button"
              className={`st-preset-btn${active ? ' active' : ''}`}
              aria-pressed={active}
              onClick={() => {
                setMode('Amount')
                setRawInput(String(p.value))
              }}
            >
              {p.label}
            </button>
          )
        })}
      </div>

      <hr className="st-divider" />

      <div className="st-kv-grid">
        <div className="st-kv">
          <span className="st-kv-label">Whole shares</span>
          <span className="st-kv-val">{sim.wholeShares > 0 ? count(sim.wholeShares) : '—'}</span>
        </div>
        <div className="st-kv">
          <span className="st-kv-label">Effective value</span>
          <span className="st-kv-val">{valid(sim.effectiveValue) ? priceInr(sim.effectiveValue) : '—'}</span>
        </div>
        {mode === 'Amount' && (
          <div className="st-kv">
            <span className="st-kv-label">Requested capital</span>
            <span className="st-kv-val">{valid(sim.requestedAmount) ? wholeInr(sim.requestedAmount) : '—'}</span>
          </div>
        )}
        {mode === 'Amount' && (
          <div className="st-kv">
            <span className="st-kv-label">Unallocated cash</span>
            <span className="st-kv-val">{valid(sim.unallocatedCash) ? priceInr(sim.unallocatedCash) : '—'}</span>
          </div>
        )}
      </div>

      <hr className="st-divider" />

      {quarantined ? (
        <p className="st-subline">
          Risk calculations paused while split boundary is under review.
        </p>
      ) : (
        <div className="st-kv-grid">
          <div className="st-kv">
            <span className="st-kv-label">Daily RMS exposure</span>
            <span className="st-kv-val">
              {valid(sim.dailyRmsInr) ? `±${wholeInr(sim.dailyRmsInr)}` : 'Unavailable'}
            </span>
          </div>
          <div className="st-kv">
            <span className="st-kv-label">21d 10th-pct scenario</span>
            <span className="st-kv-val">
              {valid(sim.downsideInr) ? `−${wholeInr(Math.abs(sim.downsideInr))}` : 'Unavailable'}
            </span>
          </div>
          <div className="st-kv" style={{ gridColumn: 'span 2' }}>
            <span className="st-kv-label">Implied value at 21d 10th-pct quantile</span>
            <span className="st-kv-val">
              {valid(sim.impliedValueInr) ? priceInr(sim.impliedValueInr) : 'Unavailable'}
            </span>
          </div>
        </div>
      )}

      <p className="st-subline">
        Calculated on effective whole-share value. Daily RMS is not a guaranteed daily move.
      </p>
    </article>
  )
}
