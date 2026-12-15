import { useMemo } from 'react'
import { useData } from '../client'
import { change, valid } from '../format'
import type { NiftySeries, Stock } from '../types'
import { StockHeading } from './StockHeading'
import { computeBetaScale } from './stockMetrics'

export function MarketSensitivityCard({
  data,
  beta60,
  betaReason,
  quarantined,
}: {
  data: Stock
  beta60: number | null | undefined
  betaReason: string | null | undefined
  quarantined: boolean
}) {
  const nifty = useData<NiftySeries>('/benchmark/nifty50')
  const validBeta = !quarantined && valid(beta60) ? beta60 : null
  const scale = computeBetaScale(validBeta)

  // Compact 60-session cumulative return comparison (Stock vs NIFTY 50)
  const relSeries = useMemo(() => {
    const stockSlice = data.prices.slice(-60).filter((p) => valid(p.close) && p.close > 0)
    if (stockSlice.length < 2) return null
    const start = stockSlice[0].date
    const end = stockSlice[stockSlice.length - 1].date
    const niftyMap = new Map(
      (nifty.value?.data.series ?? [])
        .filter((p) => p.date >= start && p.date <= end && valid(p.close) && p.close > 0)
        .map((p) => [p.date, p.close]),
    )
    const sBase = stockSlice[0].close
    const nFirstDate = stockSlice.find((p) => niftyMap.has(p.date))?.date
    const nBase = nFirstDate ? niftyMap.get(nFirstDate) : undefined
    if (!valid(nBase) || nBase <= 0) return null

    const pts = stockSlice.map((p) => ({
      date: p.date,
      stockRet: p.close / sBase - 1,
      niftyRet: niftyMap.has(p.date) ? niftyMap.get(p.date)! / nBase - 1 : null,
    }))
    return pts
  }, [data.prices, nifty.value])

  const W = 320
  const H = 76
  const allVals = relSeries
    ? relSeries.flatMap((p) => [p.stockRet, ...(valid(p.niftyRet) ? [p.niftyRet] : [])])
    : [0]
  const minR = Math.min(0, ...allVals)
  const maxR = Math.max(0.01, ...allVals)
  const span = Math.max(0.02, maxR - minR)
  const yOf = (v: number) => 8 + ((maxR - v) / span) * (H - 16)
  const xOf = (i: number, len: number) => (len <= 1 ? 0 : (i / (len - 1)) * W)

  return (
    <article className="st-card st-surf-white st-span-4" aria-label="Market Sensitivity">
      <StockHeading
        line1="MARKET"
        line2="SENSITIVITY"
        right={
          scale.regime && (
            <span style={{ fontSize: 11, fontWeight: 700, color: 'var(--card-muted)' }}>
              {scale.regime}
            </span>
          )
        }
      />

      {quarantined || validBeta === null ? (
        <div>
          <div className="st-sec-num">{quarantined ? 'Under review' : 'Unavailable'}</div>
          <p className="st-subline" style={{ marginTop: 6 }}>
            {betaReason ?? '60-session market beta is unavailable for this listing.'}
          </p>
        </div>
      ) : (
        <>
          <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', gap: 12 }}>
            <div className="st-hero-num">
              {validBeta.toFixed(2)}
              <span className="st-unit">×</span>
            </div>
            <span style={{ fontSize: 12, color: 'var(--card-muted)', fontWeight: 600 }}>
              60-session beta vs NIFTY 50
            </span>
          </div>

          {/* Dynamic Unclamped Beta Scale */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
            <div
              style={{
                height: 10,
                borderRadius: 9999,
                position: 'relative',
                background: 'linear-gradient(90deg, rgba(15, 159, 116, 0.3), rgba(59, 130, 246, 0.35), rgba(217, 92, 78, 0.38))',
              }}
            >
              {/* Market reference 1.00x */}
              <span
                title="Market reference 1.00×"
                style={{
                  position: 'absolute',
                  left: `${scale.refPct}%`,
                  top: -3,
                  bottom: -3,
                  width: 2,
                  background: 'var(--card-muted)',
                }}
              />
              {scale.markerPct !== null && (
                <span
                  style={{
                    position: 'absolute',
                    left: `${scale.markerPct}%`,
                    top: '50%',
                    width: 14,
                    height: 14,
                    borderRadius: 9999,
                    background: 'var(--card-ink)',
                    border: '2.5px solid var(--st-surf-white)',
                    transform: 'translate(-50%, -50%)',
                  }}
                />
              )}
            </div>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: 'var(--card-muted)' }}>
              <span>{scale.min.toFixed(1)}×</span>
              <span>Market 1.0×</span>
              <span>{scale.max.toFixed(1)}×</span>
            </div>
          </div>

          {/* Compact 60-Session Benchmark Relationship Sparkline */}
          {relSeries && (
            <div style={{ borderTop: '1px solid var(--card-line)', paddingTop: 10 }}>
              <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11, color: 'var(--card-muted)', marginBottom: 4 }}>
                <span>60-session cumulative: Stock {change(relSeries.at(-1)?.stockRet)}</span>
                <span>NIFTY {change(relSeries.at(-1)?.niftyRet)}</span>
              </div>
              <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }} aria-label="60-session stock vs NIFTY 50 return">
                <line x1={0} x2={W} y1={yOf(0)} y2={yOf(0)} stroke="var(--card-line)" strokeDasharray="2 3" />
                <polyline
                  fill="none"
                  stroke="var(--card-muted)"
                  strokeWidth="1.4"
                  strokeDasharray="3 3"
                  points={relSeries
                    .map((p, i) =>
                      valid(p.niftyRet) ? `${xOf(i, relSeries.length).toFixed(1)},${yOf(p.niftyRet).toFixed(1)}` : null,
                    )
                    .filter(Boolean)
                    .join(' ')}
                />
                <polyline
                  fill="none"
                  stroke="var(--card-ink)"
                  strokeWidth="2"
                  points={relSeries
                    .map((p, i) => `${xOf(i, relSeries.length).toFixed(1)},${yOf(p.stockRet).toFixed(1)}`)
                    .join(' ')}
                />
              </svg>
            </div>
          )}

          <p className="st-subline">
            Historical co-movement sensitivity vs NIFTY 50; does not guarantee lower losses.
          </p>
        </>
      )}
    </article>
  )
}
