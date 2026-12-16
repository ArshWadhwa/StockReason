import { dateText, fixed, share, valid } from '../format'
import type { Prediction } from '../predictionTypes'
import type { Row } from '../selectors'
import { StockHeading } from './StockHeading'

const COLORS = ['#4f46e5', '#0f9f74', '#d97706', '#94a3b8']

export function OwnershipCard({
  row,
  ownership,
  institutionalPct,
  asOf,
}: {
  row?: Pick<Row, 'promoter_pct' | 'fii_pct' | 'promoter_change_qoq' | 'fii_change_qoq' | 'dii_change_qoq'>
  ownership: Prediction['ownership'] | undefined
  institutionalPct: number | null | undefined
  asOf: string
}) {
  const promoter = ownership?.promoter_pct ?? row?.promoter_pct
  const fii = ownership?.fii_pct ?? row?.fii_pct
  const dii = ownership?.dii_pct ?? null
  const rawOther = ownership?.other_pct ?? null

  const knownSum = [promoter, fii, dii].reduce<number>(
    (sum, v) => sum + (valid(v) ? Number(v.toFixed(1)) : 0),
    0,
  )
  const other =
    valid(rawOther) && Math.abs(knownSum + rawOther - 100) < 0.5
      ? Math.max(0, Number((100 - knownSum).toFixed(1)))
      : rawOther

  const categories = [
    { label: 'Promoters', value: promoter, qoq: ownership?.promoter_change_qoq ?? row?.promoter_change_qoq, color: COLORS[0] },
    { label: 'Foreign inst. (FII)', value: fii, qoq: ownership?.fii_change_qoq ?? row?.fii_change_qoq, color: COLORS[1] },
    { label: 'Domestic inst. (DII)', value: dii, qoq: ownership?.dii_change_qoq ?? row?.dii_change_qoq, color: COLORS[2] },
    { label: 'Public & other', value: other, qoq: null, color: COLORS[3] },
  ]

  const hasAny = categories.some((c) => valid(c.value))
  const instTotal = valid(institutionalPct)
    ? institutionalPct
    : valid(fii) && valid(dii)
      ? fii + dii
      : null

  return (
    <article className="st-card st-surf-white st-span-6" aria-label="Ownership Structure">
      <StockHeading
        line1="OWNERSHIP"
        line2="STRUCTURE"
        right={
          <span style={{ fontSize: 11, fontWeight: 600, color: 'var(--card-muted)' }}>
            Snapshot {dateText(asOf, true)}
          </span>
        }
      />

      {!hasAny ? (
        <div>
          <div className="st-sec-num">Unavailable</div>
          <p className="st-subline" style={{ marginTop: 6 }}>
            Verified quarterly shareholding filing data is not available for this listing.
          </p>
        </div>
      ) : (
        <>
          <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', gap: 16 }}>
            <div>
              <div className="st-hero-num" style={{ fontSize: 40 }}>
                {valid(promoter) ? promoter.toFixed(1) : '—'}
                <span className="st-unit">%</span>
              </div>
              <div className="st-subline">Promoter holding</div>
            </div>
            <div style={{ textAlign: 'right' }}>
              <div className="st-sec-num">
                {valid(instTotal) ? `${instTotal.toFixed(1)}%` : '—'}
              </div>
              <div className="st-subline">Total institutional (FII + DII)</div>
            </div>
          </div>

          {/* Proportional Stacked Bar (Never normalizes incomplete totals to 100%) */}
          <div
            style={{
              height: 16,
              borderRadius: 6,
              overflow: 'hidden',
              display: 'flex',
              background: 'rgba(148, 163, 184, 0.16)',
            }}
            aria-label="Proportional ownership breakdown"
          >
            {categories.map((c) =>
              valid(c.value) && c.value > 0 ? (
                <span
                  key={c.label}
                  title={`${c.label}: ${share(c.value)}`}
                  style={{
                    width: `${Math.max(0, Math.min(100, c.value))}%`,
                    background: c.color,
                    height: '100%',
                  }}
                />
              ) : null,
            )}
          </div>

          <div className="st-kv-grid">
            {categories.map((c) => (
              <div className="st-kv" key={c.label}>
                <span className="st-kv-label" style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                  <i style={{ width: 8, height: 8, borderRadius: 2, background: c.color, display: 'inline-block' }} />
                  {c.label}
                </span>
                <span className="st-kv-val">
                  {valid(c.value) ? share(c.value) : 'Unavailable'}
                  {valid(c.qoq) && (
                    <span style={{ fontSize: 11.5, fontWeight: 600, color: 'var(--card-muted)', marginLeft: 6 }}>
                      {Math.abs(c.qoq) < 0.05
                        ? '0.0 pp'
                        : `${c.qoq > 0 ? '+' : '−'}${fixed(Math.abs(c.qoq), 1)} pp QoQ`}
                    </span>
                  )}
                </span>
              </div>
            ))}
          </div>

          <p className="st-subline">
            Eligible quarterly filing; percentage shifts do not directly indicate net buying or selling.
          </p>
        </>
      )}
    </article>
  )
}
