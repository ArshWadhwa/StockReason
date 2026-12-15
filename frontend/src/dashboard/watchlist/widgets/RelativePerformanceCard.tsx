import { useMemo, useState } from 'react'
import { WatchlistHeading } from '../WatchlistHeading'
import type { WatchlistEntry } from '../useWatchlistData'
import { buildRelativePerformanceSeries, type PricePoint } from '../watchlistMetrics'
import type { PortfolioExposure } from '../../portfolioExposure'

type Props = {
  entries: WatchlistEntry[]
  niftySeries: PricePoint[]
  exposure: PortfolioExposure
  selectedSymbol: string | null
}

export function RelativePerformanceCard({ entries, niftySeries, exposure, selectedSymbol }: Props) {
  const [relMode, setRelMode] = useState<'watchlist' | 'stock' | 'drawdown'>('watchlist')
  const [relWeightMode, setRelWeightMode] = useState<'equal' | 'position'>('equal')
  const [relLookback, setRelLookback] = useState<21 | 63 | 126 | 252>(63)

  const relPerf = useMemo(() => {
    const items = entries.map((e) => e.analytics).filter((a): a is NonNullable<typeof a> => Boolean(a))
    if (relMode === 'stock' && selectedSymbol) {
      const one = items.filter((i) => i.symbol === selectedSymbol)
      return buildRelativePerformanceSeries(one, niftySeries, relLookback)
    }
    const weights =
      relWeightMode === 'position' && exposure.sizedCount > 0
        ? Object.fromEntries(exposure.positions.map((p) => [p.symbol, p.value]))
        : undefined
    return buildRelativePerformanceSeries(items, niftySeries, relLookback, weights)
  }, [entries, niftySeries, relMode, selectedSymbol, relWeightMode, exposure, relLookback])

  return (
    <article className="wl-card wl-card--blue wl-col-6" aria-label="Relative Historical Performance">
      <WatchlistHeading
        line1="RELATIVE"
        line2="PERFORMANCE"
        right={
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
            <div className="wl-seg" role="tablist" aria-label="Chart mode">
              <button type="button" role="tab" aria-selected={relMode === 'watchlist'} onClick={() => setRelMode('watchlist')}>
                vs NIFTY
              </button>
              <button type="button" role="tab" aria-selected={relMode === 'stock'} onClick={() => setRelMode('stock')}>
                {selectedSymbol ?? 'Stock'}
              </button>
              <button type="button" role="tab" aria-selected={relMode === 'drawdown'} onClick={() => setRelMode('drawdown')}>
                Drawdown
              </button>
            </div>
            {exposure.sizedCount > 0 && relMode !== 'stock' && (
              <div className="wl-seg" role="tablist" aria-label="Weighting mode">
                <button type="button" role="tab" aria-selected={relWeightMode === 'equal'} onClick={() => setRelWeightMode('equal')}>
                  Equal
                </button>
                <button type="button" role="tab" aria-selected={relWeightMode === 'position'} onClick={() => setRelWeightMode('position')}>
                  Sized
                </button>
              </div>
            )}
            <div className="wl-seg" role="tablist" aria-label="Lookback sessions">
              {([21, 63, 126, 252] as const).map((lb) => (
                <button key={lb} type="button" role="tab" aria-selected={relLookback === lb} onClick={() => setRelLookback(lb)}>
                  {lb}D
                </button>
              ))}
            </div>
          </div>
        }
      />
      {relPerf.points.length < 2 ? (
        <div className="wl-meta-note">Insufficient aligned trading history across watched stocks and NIFTY 50.</div>
      ) : (
        <>
          {(() => {
            const last = relPerf.points[relPerf.points.length - 1]
            const vals =
              relMode === 'drawdown'
                ? relPerf.points.flatMap((p) => [p.drawdownPct, p.niftyDrawdownPct])
                : relPerf.points.flatMap((p) => [p.watchlistIndex, p.niftyIndex])
            const min = Math.min(...vals)
            const max = Math.max(...vals)
            const span = max - min || 1
            const w = 620
            const h = 190
            const pad = 14
            const pathFor = (fn: (p: (typeof relPerf.points)[0]) => number) =>
              relPerf.points
                .map((p, i) => {
                  const x = pad + (i / (relPerf.points.length - 1)) * (w - pad * 2)
                  const y = h - pad - ((fn(p) - min) / span) * (h - pad * 2)
                  return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`
                })
                .join(' ')
            const dWatch = pathFor((p) => (relMode === 'drawdown' ? p.drawdownPct : p.watchlistIndex))
            const dNifty = pathFor((p) => (relMode === 'drawdown' ? p.niftyDrawdownPct : p.niftyIndex))
            return (
              <>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 18, alignItems: 'baseline' }}>
                  <div>
                    <span className="wl-meta-note">{relMode === 'stock' ? selectedSymbol : 'Basket'}</span>
                    <div className="wl-sub-num wl-num">
                      {relMode === 'drawdown'
                        ? `${last.drawdownPct.toFixed(2)}%`
                        : `${last.watchlistIndex >= 100 ? '+' : ''}${(last.watchlistIndex - 100).toFixed(2)}%`}
                    </div>
                  </div>
                  <div>
                    <span className="wl-meta-note">NIFTY 50</span>
                    <div className="wl-sub-num wl-num" style={{ color: 'var(--wl-ink-muted)' }}>
                      {relMode === 'drawdown'
                        ? `${last.niftyDrawdownPct.toFixed(2)}%`
                        : `${last.niftyIndex >= 100 ? '+' : ''}${(last.niftyIndex - 100).toFixed(2)}%`}
                    </div>
                  </div>
                  {relMode !== 'drawdown' && (
                    <div>
                      <span className="wl-meta-note">Spread vs NIFTY</span>
                      <div
                        className="wl-sub-num wl-num"
                        style={{ color: last.spreadPct >= 0 ? 'var(--wl-pos)' : 'var(--wl-neg)' }}
                      >
                        {last.spreadPct >= 0 ? '+' : ''}
                        {last.spreadPct.toFixed(2)} pp
                      </div>
                    </div>
                  )}
                </div>
                <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 190, display: 'block' }} role="img" aria-label="Relative performance chart">
                  <path d={dNifty} fill="none" stroke="var(--wl-ink-muted)" strokeWidth={1.75} strokeDasharray="4 4" />
                  <path d={dWatch} fill="none" stroke="var(--wl-ink)" strokeWidth={2.5} strokeLinecap="round" />
                </svg>
              </>
            )
          })()}
          <div className="wl-meta-note">
            {relPerf.weightingLabel} rebased to 100 on {relPerf.startDate} → {relPerf.endDate} · {relPerf.includedSymbols.length} included
            {relPerf.excludedSymbols.length > 0 ? ` (${relPerf.excludedSymbols.length} excluded due to missing/quarantined history)` : ''}. Hypothetical retrospective simulation, not realised profit.
          </div>
        </>
      )}
    </article>
  )
}
