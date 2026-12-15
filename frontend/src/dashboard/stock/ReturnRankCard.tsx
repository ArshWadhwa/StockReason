import { groups, universe } from '../copy'
import { count, dateText, ordinal, valid } from '../format'
import type { Row } from '../selectors'
import type { Cohort } from '../types'
import { StockHeading } from './StockHeading'

export function ReturnRankCard({
  row,
  cohort,
  outside,
  priorDate,
}: {
  row: Row
  cohort: Cohort
  outside: boolean
  priorDate: string
}) {
  const quarantined = Boolean(row.volatility_warning)
  const pctVal = !quarantined && valid(row.percentile) ? Math.max(0, Math.min(100, row.percentile)) : null
  const delta = !quarantined && valid(row.rank_change) ? row.rank_change : null

  return (
    <article className="st-card st-surf-blue st-span-4" aria-label="Return Rank">
      <StockHeading
        line1="RETURN"
        line2="RANK"
        right={
          <span style={{ fontSize: 11.5, fontWeight: 700, color: 'var(--card-muted)' }}>
            {outside || cohort === 'full' ? universe.full : universe.liquid}
          </span>
        }
      />

      {quarantined ? (
        <div>
          <div className="st-sec-num">Under review</div>
          <p className="st-subline" style={{ marginTop: 6 }}>
            Model rank is withheld while the split boundary around {dateText(row.volatility_warning?.action_date)} is reconciled.
          </p>
        </div>
      ) : (
        <>
          <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', gap: 12 }}>
            <div className="st-hero-num">
              <span className="st-sign">#</span>
              {count(row.rank)}
              <span className="st-unit"> / {count(row.size)}</span>
            </div>
            {pctVal !== null && (
              <div style={{ textAlign: 'right' }}>
                <div style={{ fontSize: 16, fontWeight: 800, color: 'var(--card-ink)' }}>
                  {ordinal(pctVal)} pct
                </div>
                <div style={{ fontSize: 11.5, color: 'var(--card-muted)' }}>
                  {groups[row.quintile - 1] ?? ''}
                </div>
              </div>
            )}
          </div>

          <div style={{ fontSize: 12.5, fontWeight: 600, color: 'var(--card-ink)' }}>
            {delta === null
              ? 'No prior rank comparison'
              : delta > 0
                ? `↑ Moved up ${count(delta)} places since ${dateText(priorDate, true)}`
                : delta < 0
                  ? `↓ Moved down ${count(Math.abs(delta))} places since ${dateText(priorDate, true)}`
                  : `Unchanged since ${dateText(priorDate, true)}`}
          </div>

          {/* Gradient Rank Position Scale */}
          {pctVal !== null && (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
              <div
                style={{
                  height: 10,
                  borderRadius: 9999,
                  position: 'relative',
                  background: 'linear-gradient(90deg, rgba(148, 163, 184, 0.38), rgba(59, 130, 246, 0.5), rgba(16, 185, 129, 0.72))',
                }}
              >
                <span
                  style={{
                    position: 'absolute',
                    left: `${pctVal}%`,
                    top: '50%',
                    width: 14,
                    height: 14,
                    borderRadius: 9999,
                    background: 'var(--card-ink)',
                    border: '2.5px solid var(--st-surf-blue)',
                    transform: 'translate(-50%, -50%)',
                  }}
                />
              </div>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: 'var(--card-muted)' }}>
                <span>0th (Bottom)</span>
                <span>50th</span>
                <span>100th (Top)</span>
              </div>
            </div>
          )}

          <p className="st-subline">
            58-input relative return rank; reflects cross-sectional placement, not expected return %.
          </p>
        </>
      )}
    </article>
  )
}
