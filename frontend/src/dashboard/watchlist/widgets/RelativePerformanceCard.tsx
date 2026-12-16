import { useMemo, useState } from 'react'
import { WatchlistHeading } from '../WatchlistHeading'
import type { WatchlistEntry } from '../useWatchlistData'
import { buildRelativePerformanceSeries, type PricePoint } from '../watchlistMetrics'
import type { RiskFilter } from '../OverviewWorkspace'
import type { PortfolioExposure } from '../../portfolioExposure'

type Props = {
  entries: WatchlistEntry[]
  niftySeries: PricePoint[]
  exposure: PortfolioExposure
  selectedSymbol: string | null
  riskFilter?: RiskFilter
}

export function RelativePerformanceCard({ entries, niftySeries, exposure, selectedSymbol, riskFilter = 'all' }: Props) {
  const [mode, setRelMode] = useState<'watchlist' | 'stock' | 'drawdown'>('watchlist')
  const relMode = mode === 'stock' && !selectedSymbol ? 'watchlist' : mode
  const [weightMode, setRelWeightMode] = useState<'equal' | 'position'>('equal')
  const hasSized = exposure.positions.some((p) => entries.some((e) =>
    e.holding.symbol === p.symbol && (e.analytics?.prices.length ?? 0) >= 2 && !e.analytics?.volatility_warning,
  ))
  const relWeightMode = hasSized ? weightMode : 'equal'
  const [relLookback, setRelLookback] = useState<21 | 63 | 126 | 252>(63)
  const [hoverIdx, setHoverIdx] = useState<number | null>(null)

  const relPerf = useMemo(() => {
    const items = entries.map((e) => e.analytics).filter((a): a is NonNullable<typeof a> => Boolean(a))
    if (relMode === 'stock' && selectedSymbol) {
      const one = items.filter((i) => i.symbol === selectedSymbol)
      return buildRelativePerformanceSeries(one, niftySeries, relLookback)
    }
    const weights =
      relWeightMode === 'position'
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
              <button type="button" role="tab" aria-selected={relMode === 'stock'} disabled={!selectedSymbol} onClick={() => setRelMode('stock')}>
                {selectedSymbol ?? 'Stock'}
              </button>
              <button type="button" role="tab" aria-selected={relMode === 'drawdown'} onClick={() => setRelMode('drawdown')}>
                Drawdown
              </button>
            </div>
            {hasSized && relMode !== 'stock' && (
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
        <div className="wl-meta-note">
          {entries.length ? 'Insufficient aligned trading history for this selection and NIFTY 50.' : 'No stocks match the selected volatility regime.'}
        </div>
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
            const h = 210
            const padL = 44
            const padR = 14
            const padT = 14
            const padB = 26
            const plotW = w - padL - padR
            const plotH = h - padT - padB
            const xAt = (idx: number) => padL + (idx / Math.max(1, relPerf.points.length - 1)) * plotW
            const yAt = (val: number) => padT + plotH - ((val - min) / span) * plotH
            const pathFor = (fn: (p: (typeof relPerf.points)[0]) => number) =>
              relPerf.points
                .map((p, i) => `${i === 0 ? 'M' : 'L'}${xAt(i).toFixed(1)},${yAt(fn(p)).toFixed(1)}`)
                .join(' ')
            const dWatch = pathFor((p) => (relMode === 'drawdown' ? p.drawdownPct : p.watchlistIndex))
            const dNifty = pathFor((p) => (relMode === 'drawdown' ? p.niftyDrawdownPct : p.niftyIndex))
            const baselineVal = relMode === 'drawdown' ? 0 : 100
            const yTicks = Array.from(new Set([min, baselineVal >= min && baselineVal <= max ? baselineVal : (min + max) / 2, max]))
            const midIdx = Math.floor((relPerf.points.length - 1) / 2)
            const xTickIndices = [0, midIdx, relPerf.points.length - 1]
            const activePt = hoverIdx !== null && relPerf.points[hoverIdx] ? relPerf.points[hoverIdx] : null
            const fmtY = (v: number) => (relMode === 'drawdown' ? `${v.toFixed(1)}%` : v.toFixed(0))
            const fmtDateShort = (d: string) => {
              const dt = new Date(d + 'T00:00:00Z')
              return dt.toLocaleDateString('en-IN', { month: 'short', day: 'numeric', timeZone: 'UTC' })
            }
            const seriesLabel = relMode === 'stock' ? selectedSymbol ?? 'Stock' : 'Basket'
            return (
              <>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 18, alignItems: 'baseline', justifyContent: 'space-between' }}>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 18, alignItems: 'baseline' }}>
                    <div>
                      <span className="wl-meta-note">{seriesLabel}</span>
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
                  <div className="wl-meta-note" style={{ display: 'flex', alignItems: 'center', gap: 14, fontSize: 12 }}>
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                      <span style={{ display: 'inline-block', width: 16, height: 2.5, background: 'var(--wl-ink)', borderRadius: 2 }} />
                      {seriesLabel}
                    </span>
                    <span style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                      <span style={{ display: 'inline-block', width: 16, borderTop: '2px dashed var(--wl-ink-muted)' }} />
                      NIFTY 50
                    </span>
                  </div>
                </div>
                <div style={{ position: 'relative' }}>
                  <svg
                    viewBox={`0 0 ${w} ${h}`}
                    style={{ width: '100%', height: 210, display: 'block', touchAction: 'none' }}
                    role="img"
                    aria-label="Relative performance chart"
                    onMouseLeave={() => setHoverIdx(null)}
                    onMouseMove={(ev) => {
                      const rect = ev.currentTarget.getBoundingClientRect()
                      const relX = ((ev.clientX - rect.left) / rect.width) * w
                      const frac = Math.max(0, Math.min(1, (relX - padL) / plotW))
                      setHoverIdx(Math.round(frac * (relPerf.points.length - 1)))
                    }}
                  >
                    {yTicks.map((t, i) => {
                      const y = yAt(t)
                      const isBase = Math.abs(t - baselineVal) < 0.001
                      return (
                        <g key={i}>
                          <line
                            x1={padL}
                            x2={w - padR}
                            y1={y}
                            y2={y}
                            stroke="var(--wl-border)"
                            strokeDasharray={isBase ? '3 3' : undefined}
                            strokeWidth={1}
                          />
                          <text
                            x={padL - 6}
                            y={y + 3.5}
                            textAnchor="end"
                            fontSize={10.5}
                            fill="var(--wl-ink-muted)"
                            style={{ fontVariantNumeric: 'tabular-nums' }}
                          >
                            {fmtY(t)}
                          </text>
                        </g>
                      )
                    })}
                    {xTickIndices.map((idx, i) => {
                      const pt = relPerf.points[idx]
                      if (!pt) return null
                      const anchor = i === 0 ? 'start' : i === xTickIndices.length - 1 ? 'end' : 'middle'
                      return (
                        <text
                          key={idx}
                          x={xAt(idx)}
                          y={h - 6}
                          textAnchor={anchor}
                          fontSize={10.5}
                          fill="var(--wl-ink-muted)"
                        >
                          {fmtDateShort(pt.date)}
                        </text>
                      )
                    })}
                    <path d={dNifty} fill="none" stroke="var(--wl-ink-muted)" strokeWidth={1.75} strokeDasharray="4 4" />
                    <path d={dWatch} fill="none" stroke="var(--wl-ink)" strokeWidth={2.5} strokeLinecap="round" />
                    {activePt && hoverIdx !== null && (
                      <g>
                        <line x1={xAt(hoverIdx)} x2={xAt(hoverIdx)} y1={padT} y2={h - padB} stroke="var(--wl-border-strong)" strokeWidth={1} />
                        <circle
                          cx={xAt(hoverIdx)}
                          cy={yAt(relMode === 'drawdown' ? activePt.niftyDrawdownPct : activePt.niftyIndex)}
                          r={3.5}
                          fill="var(--wl-ink-muted)"
                        />
                        <circle
                          cx={xAt(hoverIdx)}
                          cy={yAt(relMode === 'drawdown' ? activePt.drawdownPct : activePt.watchlistIndex)}
                          r={4}
                          fill="var(--wl-ink)"
                        />
                      </g>
                    )}
                  </svg>
                  {activePt && (
                    <div
                      className="wl-num"
                      style={{
                        position: 'absolute',
                        top: 6,
                        right: 10,
                        padding: '5px 9px',
                        borderRadius: 8,
                        background: 'var(--wl-surface)',
                        border: '1px solid var(--wl-border-strong)',
                        fontSize: 11.5,
                        pointerEvents: 'none',
                        boxShadow: '0 4px 12px rgba(0,0,0,0.08)',
                      }}
                    >
                      <strong>{activePt.date}</strong> · {seriesLabel}:{' '}
                      <strong>
                        {relMode === 'drawdown' ? `${activePt.drawdownPct.toFixed(2)}%` : activePt.watchlistIndex.toFixed(2)}
                      </strong>{' '}
                      · NIFTY:{' '}
                      <strong>
                        {relMode === 'drawdown' ? `${activePt.niftyDrawdownPct.toFixed(2)}%` : activePt.niftyIndex.toFixed(2)}
                      </strong>
                    </div>
                  )}
                </div>
              </>
            )
          })()}
          <div className="wl-meta-note">
            {riskFilter !== 'all' && (
              <span className="wl-pill" style={{ marginRight: 8 }}>
                Filtered: {riskFilter} ({entries.length})
              </span>
            )}
            {relPerf.weightingLabel} rebased to 100 on {relPerf.startDate} → {relPerf.endDate} · {relPerf.includedSymbols.length} included
            {relPerf.excludedSymbols.length > 0 ? ` (${relPerf.excludedSymbols.length} excluded due to missing/quarantined history)` : ''}. Hypothetical retrospective simulation, not realised profit.
          </div>
        </>
      )}
    </article>
  )
}
