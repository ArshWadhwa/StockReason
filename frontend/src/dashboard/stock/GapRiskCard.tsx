import { fixed, probability, signed, valid } from '../format'
import type { Prediction } from '../predictionTypes'
import { StockHeading } from './StockHeading'

export function GapRiskCard({
  predictions,
  quarantined,
}: {
  predictions: Prediction | undefined
  quarantined: boolean
}) {
  const g1 = predictions?.modules.gap_1d
  const g21 = predictions?.modules.gap_21d

  const renderGapBlock = (
    title: string,
    horizon: string,
    entry: typeof g1,
    threshLabel: string,
  ) => {
    const pred = entry?.status === 'available' && valid(entry.prediction) ? entry.prediction : null
    const base = valid(entry?.baselines.calibrated_persistence) ? entry!.baselines.calibrated_persistence : null
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline' }}>
          <strong style={{ fontSize: 12.5, color: 'var(--card-ink)' }}>{title}</strong>
          <span style={{ fontSize: 11, color: 'var(--card-muted)' }}>{horizon}</span>
        </div>
        <div className="st-hero-num" style={{ fontSize: 32 }}>
          {pred !== null ? (pred * 100).toFixed(2) : '—'}
          <span className="st-unit">%</span>
        </div>
        <div className="st-bar-track" style={{ height: 8 }}>
          {pred !== null && (
            <div className="st-bar-fill" style={{ width: `${Math.min(100, pred * 100)}%` }} />
          )}
        </div>
        <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: 'var(--card-muted)' }}>
          <span>{threshLabel}</span>
          <span>Base {probability(base) ?? '—'}</span>
        </div>
      </div>
    )
  }

  return (
    <article className="st-card st-surf-lavender st-span-3" aria-label="Overnight Gap Risk">
      <StockHeading
        line1="OVERNIGHT"
        line2="GAP RISK"
        right={
          <span style={{ fontSize: 11, fontWeight: 700, color: 'var(--card-muted)' }}>
            Experimental
          </span>
        }
      />

      {quarantined ? (
        <div>
          <div className="st-sec-num">Withheld</div>
          <p className="st-subline" style={{ marginTop: 6 }}>
            Experimental gap-risk estimates are withheld at the split boundary.
          </p>
        </div>
      ) : (
        <>
          {renderGapBlock(
            'Next-session gap',
            '1-day horizon',
            g1,
            `Thresh ${valid(g1?.threshold) ? signed(g1!.threshold) : '−2.0%'}`,
          )}
          <hr className="st-divider" />
          {renderGapBlock(
            '21-session gap regime',
            '21-day horizon',
            g21,
            `Thresh ${valid(g21?.threshold) ? `${fixed(g21!.threshold * 100, 1)}%` : '—'}`,
          )}
          <p className="st-subline">
            Two separate experimental research outputs; not combined or production-calibrated.
          </p>
        </>
      )}
    </article>
  )
}
