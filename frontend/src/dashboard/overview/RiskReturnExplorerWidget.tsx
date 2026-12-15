import { useMemo, useState } from 'react'
import { ArrowUpRight, RotateCcw, Search, SlidersHorizontal } from 'lucide-react'
import { Link } from '../ui'
import { useDashboard } from '../context'
import { usePersonal } from '../personalStore'
import { change, count, fixed, priceInr, rank, valid } from '../format'
import { href } from '../paths'
import { cost, type Row } from '../selectors'
import { WidgetHeading } from './WidgetHeading'

type Point = {
  x: number
  y: number
  symbol: string
  row: Row
  watched: boolean
  selected: boolean
  hovered: boolean
}

const quintileColors = ['#dc2626', '#d97706', '#64748b', '#3b66f5', '#0e9f6e']
const liquidityColors = ['#0e9f6e', '#d97706', '#dc2626']

export function RiskReturnExplorerWidget({
  rows,
  selectedSymbol,
  hoveredSymbol,
  onSelectStock,
}: {
  rows: Row[]
  selectedSymbol: string | null
  hoveredSymbol: string | null
  onSelectStock: (symbol: string) => void
}) {
  const { cohort } = useDashboard()
  const { watch } = usePersonal()
  const [xAxis, setXAxis] = useState<'vol_pct' | 'rms'>('vol_pct')
  const [colorBy, setColorBy] = useState<'liquidity' | 'quintile'>('liquidity')
  const [quintileFilter, setQuintileFilter] = useState<string>('all')
  const [watchMode, setWatchMode] = useState<'highlight' | 'only' | 'all'>('highlight')
  const [zoomCalmTop, setZoomCalmTop] = useState<boolean>(false)
  const [findText, setFindText] = useState<string>('')
  const [filterOpen, setFilterOpen] = useState<boolean>(false)
  const [hoverPt, setHoverPt] = useState<Point | null>(null)

  const watchSet = useMemo(() => new Set(watch.map((h) => h.symbol)), [watch])

  const { points, excludedCount } = useMemo(() => {
    const pts: Point[] = []
    let excluded = 0
    for (const r of rows) {
      if (r.volatility_warning) {
        excluded += 1
        continue
      }
      if (quintileFilter !== 'all' && String(r.quintile) !== quintileFilter) continue
      if (watchMode === 'only' && !watchSet.has(r.symbol)) continue
      const xVal =
        xAxis === 'vol_pct'
          ? valid(r.volatility_percentile)
            ? r.volatility_percentile
            : null
          : valid(r.daily_rms_return)
            ? Number((r.daily_rms_return * 100).toFixed(2))
            : null
      const yVal = valid(r.percentile) ? r.percentile : null
      if (xVal === null || yVal === null) {
        excluded += 1
        continue
      }
      if (zoomCalmTop && (yVal < 50 || (xAxis === 'vol_pct' && xVal > 50))) continue
      pts.push({
        x: xVal,
        y: yVal,
        symbol: r.symbol,
        row: r,
        watched: watchSet.has(r.symbol),
        selected: r.symbol === selectedSymbol,
        hovered: r.symbol === hoveredSymbol,
      })
    }
    return { points: pts, excludedCount: excluded }
  }, [rows, xAxis, quintileFilter, watchMode, watchSet, selectedSymbol, hoveredSymbol, zoomCalmTop])

  const query = findText.trim().toUpperCase()
  const matchedHit = query
    ? points.find((p) => p.symbol === query) ?? points.find((p) => p.symbol.includes(query))
    : undefined

  const dotColor = (p: Point) => {
    if (colorBy === 'liquidity') {
      const c = cost(p.row)
      return c !== null ? liquidityColors[c] : '#94a3b8'
    }
    const qIdx = Math.max(0, Math.min(4, (p.row.quintile ?? 3) - 1))
    return quintileColors[qIdx]
  }

  const resetAll = () => {
    setQuintileFilter('all')
    setWatchMode('highlight')
    setZoomCalmTop(false)
    setFindText('')
    setXAxis('vol_pct')
    setColorBy('liquidity')
  }

  const isFiltered =
    quintileFilter !== 'all' ||
    watchMode === 'only' ||
    zoomCalmTop ||
    findText !== '' ||
    xAxis !== 'vol_pct' ||
    colorBy !== 'liquidity'

  // SVG plot geometry
  const W = 620
  const H = 292
  const pad = { top: 14, right: 16, bottom: 34, left: 42 }
  const plotW = W - pad.left - pad.right
  const plotH = H - pad.top - pad.bottom

  const xMin = xAxis === 'vol_pct' ? 0 : Math.min(0, ...points.map((p) => p.x))
  const xMax =
    xAxis === 'vol_pct'
      ? zoomCalmTop
        ? 50
        : 100
      : Math.max(4, ...points.map((p) => p.x))
  const yMin = zoomCalmTop ? 50 : 0
  const yMax = 100

  const toX = (val: number) => pad.left + ((val - xMin) / Math.max(0.001, xMax - xMin)) * plotW
  const toY = (val: number) => pad.top + plotH - ((val - yMin) / Math.max(0.001, yMax - yMin)) * plotH

  const xTicks = xAxis === 'vol_pct' ? (zoomCalmTop ? [0, 25, 50] : [0, 25, 50, 75, 100]) : [0, 1, 2, 3, 4, 5].filter((t) => t <= Math.ceil(xMax))
  const yTicks = zoomCalmTop ? [50, 75, 100] : [0, 25, 50, 75, 100]

  const basePts = points.filter((p) => !p.watched && !p.selected && !p.hovered && p.symbol !== matchedHit?.symbol)
  const watchPts = watchMode !== 'all' ? points.filter((p) => p.watched && !p.selected && !p.hovered) : []
  const focusPts = points.filter((p) => p.selected || p.hovered || p.symbol === matchedHit?.symbol)

  const baseR = points.length > 600 ? 2.5 : 3.4
  const baseOp = points.length > 600 ? 0.42 : 0.62

  return (
    <article className="sr-card sr-explorer-card" aria-label="Risk-Return Explorer">
      <WidgetHeading
        line1="RISK–RETURN"
        line2="EXPLORER"
        right={
          <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <div className="sr-chart-find" style={{ background: 'rgba(255,255,255,0.55)', borderColor: 'var(--sr-line-explorer)' }}>
              <Search size={12} />
              <input
                type="text"
                value={findText}
                placeholder="Ticker…"
                aria-label="Find ticker in Risk-Return Explorer"
                onChange={(e) => setFindText(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' && matchedHit) onSelectStock(matchedHit.symbol)
                }}
              />
            </div>

            <div className="sr-popover-wrap">
              <button
                type="button"
                className="sr-icon-btn"
                onClick={() => setFilterOpen((v) => !v)}
                aria-expanded={filterOpen}
                aria-label="Explorer filters"
                title="Explorer filters"
              >
                <SlidersHorizontal size={14} />
              </button>
              {filterOpen && (
                <div className="sr-popover-panel" role="dialog" aria-label="Explorer settings">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                    <strong>Plot controls</strong>
                    {isFiltered && (
                      <button type="button" className="sr-foot-link" onClick={resetAll}>
                        <RotateCcw size={11} /> Reset
                      </button>
                    )}
                  </div>
                  <div>
                    <small style={{ color: 'var(--text-muted)', display: 'block', marginBottom: 4 }}>Risk axis</small>
                    <div className="sr-seg-bar" style={{ width: '100%' }}>
                      <button type="button" className={xAxis === 'vol_pct' ? 'active' : ''} onClick={() => setXAxis('vol_pct')}>
                        Vol pct
                      </button>
                      <button type="button" className={xAxis === 'rms' ? 'active' : ''} onClick={() => setXAxis('rms')}>
                        Daily RMS %
                      </button>
                    </div>
                  </div>
                  <div>
                    <small style={{ color: 'var(--text-muted)', display: 'block', marginBottom: 4 }}>Color by</small>
                    <div className="sr-seg-bar" style={{ width: '100%' }}>
                      <button type="button" className={colorBy === 'liquidity' ? 'active' : ''} onClick={() => setColorBy('liquidity')}>
                        Liquidity
                      </button>
                      <button type="button" className={colorBy === 'quintile' ? 'active' : ''} onClick={() => setColorBy('quintile')}>
                        Quintile
                      </button>
                    </div>
                  </div>
                  <div>
                    <small style={{ color: 'var(--text-muted)', display: 'block', marginBottom: 4 }}>Rank quintile</small>
                    <div className="sr-seg-bar" style={{ flexWrap: 'wrap' }}>
                      {['all', '5', '4', '3', '2', '1'].map((q) => (
                        <button
                          key={q}
                          type="button"
                          className={quintileFilter === q ? 'active' : ''}
                          onClick={() => setQuintileFilter(q)}
                        >
                          {q === 'all' ? 'All' : `Q${q}`}
                        </button>
                      ))}
                    </div>
                  </div>
                  <div style={{ display: 'flex', gap: 6 }}>
                    <button
                      type="button"
                      className={`sr-compact-btn${zoomCalmTop ? ' active' : ''}`}
                      onClick={() => setZoomCalmTop((v) => !v)}
                    >
                      {zoomCalmTop ? 'Full chart' : 'Zoom Q5/Calm'}
                    </button>
                    <button
                      type="button"
                      className={`sr-compact-btn${watchMode === 'only' ? ' active' : ''}`}
                      onClick={() => setWatchMode((m) => (m === 'only' ? 'highlight' : 'only'))}
                    >
                      {watchMode === 'only' ? 'My Stocks only' : 'My Stocks'}
                    </button>
                  </div>
                </div>
              )}
            </div>

            <Link
              href={href('/stocks', { universe: cohort, view: 'Map' })}
              className="sr-icon-btn"
              aria-label="Open full Risk-Return Map"
              title="Open full Risk–Return Map"
            >
              <ArrowUpRight size={15} />
            </Link>
          </div>
        }
      />

      <div className="sr-explorer-top">
        <div style={{ display: 'flex', alignItems: 'baseline', gap: 10 }}>
          <span className="sr-hero-num">{count(points.length)}</span>
          <span className="sr-ed-subline">
            plotted · {count(excludedCount)} excluded
          </span>
        </div>
        {isFiltered && (
          <button type="button" className="sr-foot-link" onClick={resetAll}>
            <RotateCcw size={11} /> Clear filters
          </button>
        )}
      </div>

      <div className="sr-explorer-plot-wrap">
        {points.length > 0 ? (
          <svg viewBox={`0 0 ${W} ${H}`} className="sr-explorer-svg" role="img" aria-label="Risk-return scatter plot">
            {yTicks.map((yt) => {
              const py = toY(yt)
              return (
                <g key={`y-${yt}`}>
                  <line
                    x1={pad.left}
                    y1={py}
                    x2={W - pad.right}
                    y2={py}
                    stroke="currentColor"
                    strokeOpacity={yt === 50 && !zoomCalmTop ? 0.24 : 0.1}
                    strokeDasharray={yt === 50 ? '4 4' : '2 4'}
                  />
                  <text x={pad.left - 8} y={py + 3.5} textAnchor="end" fontSize="10" fill="currentColor" opacity="0.65">
                    {yt}
                  </text>
                </g>
              )
            })}
            {xTicks.map((xt) => {
              const px = toX(xt)
              return (
                <g key={`x-${xt}`}>
                  <line
                    x1={px}
                    y1={pad.top}
                    x2={px}
                    y2={H - pad.bottom}
                    stroke="currentColor"
                    strokeOpacity={xt === 50 && xAxis === 'vol_pct' && !zoomCalmTop ? 0.24 : 0.1}
                    strokeDasharray={xt === 50 ? '4 4' : '2 4'}
                  />
                  <text x={px} y={H - pad.bottom + 14} textAnchor="middle" fontSize="10" fill="currentColor" opacity="0.65">
                    {xAxis === 'vol_pct' ? xt : `${xt}%`}
                  </text>
                </g>
              )
            })}
            <text x={pad.left + plotW / 2} y={H - 4} textAnchor="middle" fontSize="10.5" fontWeight="600" fill="currentColor" opacity="0.72">
              {xAxis === 'vol_pct' ? 'Expected volatility percentile (lower = calmer)' : 'Expected daily RMS (%/day, lower = calmer)'}
            </text>
            <text
              x={13}
              y={pad.top + plotH / 2}
              textAnchor="middle"
              fontSize="10.5"
              fontWeight="600"
              fill="currentColor"
              opacity="0.72"
              transform={`rotate(-90 13 ${pad.top + plotH / 2})`}
            >
              Return rank percentile (higher = higher ranked)
            </text>

            {xAxis === 'vol_pct' && !zoomCalmTop && (
              <g fontSize="9.5" fontWeight="600" fill="currentColor" opacity="0.38" pointerEvents="none">
                <text x={pad.left + 8} y={pad.top + 14} textAnchor="start">
                  High rank · Calmer
                </text>
                <text x={W - pad.right - 8} y={pad.top + 14} textAnchor="end">
                  High rank · Volatile
                </text>
                <text x={pad.left + 8} y={H - pad.bottom - 8} textAnchor="start">
                  Lower rank · Calmer
                </text>
                <text x={W - pad.right - 8} y={H - pad.bottom - 8} textAnchor="end">
                  Lower rank · Volatile
                </text>
              </g>
            )}

            {basePts.map((p) => (
              <circle
                key={p.symbol}
                cx={toX(p.x)}
                cy={toY(p.y)}
                r={baseR}
                fill={dotColor(p)}
                fillOpacity={baseOp}
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => setHoverPt(p)}
                onMouseLeave={() => setHoverPt(null)}
                onClick={() => onSelectStock(p.symbol)}
              />
            ))}
            {watchPts.map((p) => (
              <circle
                key={p.symbol}
                cx={toX(p.x)}
                cy={toY(p.y)}
                r={5.2}
                fill={dotColor(p)}
                stroke="#141618"
                strokeWidth={1.6}
                tabIndex={0}
                role="button"
                aria-label={`${p.symbol}, ${rank(p.row.rank)}, ${fixed(p.row.percentile, 1)} percentile`}
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => setHoverPt(p)}
                onMouseLeave={() => setHoverPt(null)}
                onFocus={() => setHoverPt(p)}
                onBlur={() => setHoverPt(null)}
                onClick={() => onSelectStock(p.symbol)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault()
                    onSelectStock(p.symbol)
                  }
                }}
              />
            ))}
            {focusPts.map((p) => (
              <g
                key={p.symbol}
                tabIndex={0}
                role="button"
                aria-label={`Selected ${p.symbol}, ${rank(p.row.rank)}, ${fixed(p.row.percentile, 1)} percentile`}
                style={{ cursor: 'pointer' }}
                onMouseEnter={() => setHoverPt(p)}
                onMouseLeave={() => setHoverPt(null)}
                onFocus={() => setHoverPt(p)}
                onBlur={() => setHoverPt(null)}
                onClick={() => onSelectStock(p.symbol)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault()
                    onSelectStock(p.symbol)
                  }
                }}
              >
                <circle cx={toX(p.x)} cy={toY(p.y)} r={11} fill="#d9f93d" fillOpacity={0.35} />
                <circle cx={toX(p.x)} cy={toY(p.y)} r={6.5} fill="#d9f93d" stroke="#141618" strokeWidth={2} />
              </g>
            ))}
          </svg>
        ) : (
          <div className="sr-empty-chart">No eligible risk–return points match the current filter.</div>
        )}

        {hoverPt && (
          <div className="sr-chart-tooltip compact" style={{ position: 'absolute', top: 10, right: 12 }}>
            <strong>{hoverPt.row.symbol}</strong> · {rank(hoverPt.row.rank)} ({fixed(hoverPt.row.percentile, 1)} pct) ·{' '}
            {valid(hoverPt.row.daily_rms_return) ? `±${(hoverPt.row.daily_rms_return * 100).toFixed(2)}%/day` : '—'} ·{' '}
            <span style={{ color: 'var(--danger)' }}>{change(hoverPt.row.raw_return_floor) ?? '—'}</span>
          </div>
        )}
      </div>

      <div className="sr-explorer-legend">
        <div className="sr-legend-items">
          {colorBy === 'liquidity' ? (
            <>
              <span><i className="sr-dot" style={{ background: '#0e9f6e' }} /> Low impact risk</span>
              <span><i className="sr-dot" style={{ background: '#d97706' }} /> Watch risk</span>
              <span><i className="sr-dot" style={{ background: '#dc2626' }} /> High risk</span>
            </>
          ) : (
            <>
              <span><i className="sr-dot" style={{ background: '#0e9f6e' }} /> Q5</span>
              <span><i className="sr-dot" style={{ background: '#3b66f5' }} /> Q4</span>
              <span><i className="sr-dot" style={{ background: '#64748b' }} /> Q3</span>
              <span><i className="sr-dot" style={{ background: '#d97706' }} /> Q2</span>
              <span><i className="sr-dot" style={{ background: '#dc2626' }} /> Q1</span>
            </>
          )}
          <span><i className="sr-dot" style={{ border: '1.5px solid currentColor' }} /> Watched (watchlist)</span>
          <span><i className="sr-dot" style={{ background: '#d9f93d', border: '1.5px solid #141618', boxShadow: '0 0 0 2px rgba(217, 249, 61, 0.45)' }} /> Selected</span>
        </div>
        {selectedSymbol && (
          <span>
            Selected: <strong>{selectedSymbol}</strong> ({priceInr(rows.find((r) => r.symbol === selectedSymbol)?.close)})
          </span>
        )}
      </div>
    </article>
  )
}
