import { RotateCcw, ZoomIn, ZoomOut } from 'lucide-react'
import { useMemo, useRef, useState } from 'react'
import { count, valid } from '../format'
import { usePersonal } from '../personalStore'
import { cost, swing, type Row } from '../selectors'
import type { ScreenerFilterState } from './screenerFilters'

export type ExplorerAxis =
  | 'volatility_percentile'
  | 'percentile'
  | 'raw_return_floor'
  | 'liquidity_probability'
  | 'ret_21d'
  | 'settlement_delivery_probability'

export type ExplorerColorBy = 'quintile' | 'cost' | 'swing'

const AXIS_META: Record<
  ExplorerAxis,
  { label: string; get: (r: Row) => number | null; fmt: (v: number) => string; domain: [number, number] }
> = {
  volatility_percentile: {
    label: 'Expected Volatility Percentile (0 = calmest)',
    get: (r) => (r.volatility_warning || !valid(r.volatility_percentile) ? null : r.volatility_percentile),
    fmt: (v) => `${v.toFixed(0)}/100`,
    domain: [0, 100],
  },
  percentile: {
    label: 'Relative-Return Rank Percentile (100 = highest)',
    get: (r) => (r.volatility_warning || !valid(r.percentile) ? null : r.percentile),
    fmt: (v) => `${v.toFixed(0)}%`,
    domain: [0, 100],
  },
  raw_return_floor: {
    label: '21d Downside Estimate (%)',
    get: (r) => (r.volatility_warning || !valid(r.raw_return_floor) ? null : r.raw_return_floor * 100),
    fmt: (v) => `${v.toFixed(1)}%`,
    domain: [-35, 5],
  },
  liquidity_probability: {
    label: 'Trading-Impact Probability (%)',
    get: (r) => (r.volatility_warning || !valid(r.liquidity_probability) ? null : r.liquidity_probability * 100),
    fmt: (v) => `${v.toFixed(1)}%`,
    domain: [0, 100],
  },
  ret_21d: {
    label: '1-Month Return (%)',
    get: (r) => (r.volatility_warning || !valid(r.ret_21d) ? null : r.ret_21d * 100),
    fmt: (v) => `${v >= 0 ? '+' : ''}${v.toFixed(1)}%`,
    domain: [-30, 40],
  },
  settlement_delivery_probability: {
    label: 'Predicted High-Delivery Prob (%)',
    get: (r) => (!valid(r.settlement_delivery_probability) ? null : r.settlement_delivery_probability * 100),
    fmt: (v) => `${v.toFixed(1)}%`,
    domain: [0, 100],
  },
}

interface RiskReturnExplorerProps {
  matchingRows: Row[]
  poolRows: Row[]
  selectedSymbol: string | null
  onSelectStock: (symbol: string) => void
  onApplyRegionFilter: (updater: (prev: ScreenerFilterState) => ScreenerFilterState) => void
}

const W = 760
const H = 380
const PAD = { top: 20, right: 24, bottom: 42, left: 52 }
const PW = W - PAD.left - PAD.right
const PH = H - PAD.top - PAD.bottom

export function RiskReturnExplorer({
  matchingRows,
  poolRows,
  selectedSymbol,
  onSelectStock,
  onApplyRegionFilter,
}: RiskReturnExplorerProps) {
  const { watch } = usePersonal()
  const [xAxis, setXAxis] = useState<ExplorerAxis>('volatility_percentile')
  const [yAxis, setYAxis] = useState<ExplorerAxis>('percentile')
  const [colorBy, setColorBy] = useState<ExplorerColorBy>('quintile')
  const [highlightWatch, setHighlightWatch] = useState(true)
  const [showContext, setShowContext] = useState(true)
  const [zoom, setZoom] = useState<{ x0: number; x1: number; y0: number; y1: number } | null>(null)
  const [brushMode, setBrushMode] = useState(false)
  const [dragStart, setDragStart] = useState<{ x: number; y: number } | null>(null)
  const [dragCur, setDragCur] = useState<{ x: number; y: number } | null>(null)
  const [hovered, setHovered] = useState<{ row: Row; cx: number; cy: number } | null>(null)
  const svgRef = useRef<SVGSVGElement>(null)

  const xMeta = AXIS_META[xAxis]
  const yMeta = AXIS_META[yAxis]

  const xDom = zoom ? [zoom.x0, zoom.x1] : xMeta.domain
  const yDom = zoom ? [zoom.y0, zoom.y1] : yMeta.domain

  const matchSet = useMemo(() => new Set(matchingRows.map((r) => r.symbol)), [matchingRows])

  const points = useMemo(() => {
    const source = showContext ? poolRows : matchingRows
    return source
      .map((r) => {
        const xv = xMeta.get(r)
        const yv = yMeta.get(r)
        if (xv == null || yv == null) return null
        return {
          row: r,
          xv,
          yv,
          matched: matchSet.has(r.symbol),
          watched: watch.some((h) => h.symbol === r.symbol),
        }
      })
      .filter((p): p is NonNullable<typeof p> => p !== null)
  }, [poolRows, matchingRows, showContext, xMeta, yMeta, matchSet, watch])

  const toPxX = (v: number) => PAD.left + ((v - xDom[0]) / (xDom[1] - xDom[0] || 1)) * PW
  const toPxY = (v: number) => PAD.top + PH - ((v - yDom[0]) / (yDom[1] - yDom[0] || 1)) * PH
  const fromPxX = (px: number) => xDom[0] + ((px - PAD.left) / PW) * (xDom[1] - xDom[0])
  const fromPxY = (py: number) => yDom[0] + ((PAD.top + PH - py) / PH) * (yDom[1] - yDom[0])

  function pointColor(r: Row): string {
    if (colorBy === 'quintile') {
      const palette = ['#ef4444', '#f97316', '#eab308', '#3b82f6', '#10b981']
      return palette[(r.quintile || 3) - 1] || '#94a3b8'
    }
    if (colorBy === 'cost') {
      const c = cost(r)
      return c === 0 ? '#10b981' : c === 1 ? '#f59e0b' : c === 2 ? '#ef4444' : '#94a3b8'
    }
    const s = swing(r)
    return s === 0 ? '#10b981' : s === 1 ? '#3b82f6' : s === 2 ? '#ef4444' : '#94a3b8'
  }

  function clientToSvg(e: React.MouseEvent<SVGSVGElement>) {
    const rect = svgRef.current?.getBoundingClientRect()
    if (!rect) return null
    const x = ((e.clientX - rect.left) / rect.width) * W
    const y = ((e.clientY - rect.top) / rect.height) * H
    return {
      x: Math.max(PAD.left, Math.min(PAD.left + PW, x)),
      y: Math.max(PAD.top, Math.min(PAD.top + PH, y)),
    }
  }

  const handleZoomIn = () => {
    const cx = (xDom[0] + xDom[1]) / 2
    const cy = (yDom[0] + yDom[1]) / 2
    const rx = (xDom[1] - xDom[0]) * 0.35
    const ry = (yDom[1] - yDom[0]) * 0.35
    setZoom({ x0: cx - rx, x1: cx + rx, y0: cy - ry, y1: cy + ry })
  }

  const handleZoomOut = () => {
    if (!zoom) return
    const cx = (xDom[0] + xDom[1]) / 2
    const cy = (yDom[0] + yDom[1]) / 2
    const rx = Math.min((xMeta.domain[1] - xMeta.domain[0]) / 2, (xDom[1] - xDom[0]) * 0.75)
    const ry = Math.min((yMeta.domain[1] - yMeta.domain[0]) / 2, (yDom[1] - yDom[0]) * 0.75)
    setZoom({
      x0: Math.max(xMeta.domain[0], cx - rx),
      x1: Math.min(xMeta.domain[1], cx + rx),
      y0: Math.max(yMeta.domain[0], cy - ry),
      y1: Math.min(yMeta.domain[1], cy + ry),
    })
  }

  const canApplyBrush =
    (xAxis === 'volatility_percentile' || xAxis === 'percentile') &&
    (yAxis === 'volatility_percentile' || yAxis === 'percentile')

  const commitBrush = (a: { x: number; y: number }, b: { x: number; y: number }) => {
    if (Math.abs(a.x - b.x) < 12 || Math.abs(a.y - b.y) < 12) return
    const xv0 = fromPxX(Math.min(a.x, b.x))
    const xv1 = fromPxX(Math.max(a.x, b.x))
    const yv0 = fromPxY(Math.max(a.y, b.y))
    const yv1 = fromPxY(Math.min(a.y, b.y))

    if (brushMode && canApplyBrush) {
      onApplyRegionFilter((prev) => {
        const next = { ...prev, preset: 'all' as const }
        if (xAxis === 'volatility_percentile') {
          next.minVolPct = Math.max(0, Math.round(xv0))
          next.maxVolPct = Math.min(100, Math.round(xv1))
        }
        if (yAxis === 'percentile') {
          next.minRankPct = Math.max(0, Math.round(yv0))
          next.maxRankPct = Math.min(100, Math.round(yv1))
        }
        return next
      })
      setBrushMode(false)
    } else {
      setZoom({ x0: xv0, x1: xv1, y0: yv0, y1: yv1 })
    }
  }

  const xTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => xDom[0] + t * (xDom[1] - xDom[0]))
  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => yDom[0] + t * (yDom[1] - yDom[0]))

  return (
    <div style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 12 }}>
      <div style={{ display: 'flex', alignItems: 'flex-start', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap' }}>
        <div>
          <h3 className="sc-whead-title" style={{ flexDirection: 'row', gap: 6, fontSize: 14 }}>
            <span className="sc-whead-l1">RISK–RETURN</span>
            <span className="sc-whead-l2">EXPLORER</span>
          </h3>
          <p style={{ margin: '4px 0 0', fontSize: 12.5, color: 'var(--sc-muted-white)' }}>
            {count(points.filter((p) => p.matched).length)} matching stocks plotted
            {showContext ? ` against ${count(points.length)} eligible listings` : ''}. Click any point to inspect.
          </p>
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <label className="sc-input-label" style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>
            <span>X:</span>
            <select value={xAxis} onChange={(e) => { setXAxis(e.target.value as ExplorerAxis); setZoom(null) }}>
              <option value="volatility_percentile">Volatility Pct</option>
              <option value="raw_return_floor">21d Downside %</option>
              <option value="liquidity_probability">Trading Impact %</option>
              <option value="settlement_delivery_probability">Delivery Prob %</option>
            </select>
          </label>

          <label className="sc-input-label" style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>
            <span>Y:</span>
            <select value={yAxis} onChange={(e) => { setYAxis(e.target.value as ExplorerAxis); setZoom(null) }}>
              <option value="percentile">Rank Percentile</option>
              <option value="raw_return_floor">21d Downside %</option>
              <option value="ret_21d">1M Return %</option>
              <option value="liquidity_probability">Trading Impact %</option>
            </select>
          </label>

          <label className="sc-input-label" style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>
            <span>Color:</span>
            <select value={colorBy} onChange={(e) => setColorBy(e.target.value as ExplorerColorBy)}>
              <option value="quintile">Rank Group</option>
              <option value="cost">Trading Impact</option>
              <option value="swing">Volatility Regime</option>
            </select>
          </label>

          <button
            type="button"
            className={`sc-btn sc-btn-sm${highlightWatch ? ' sc-btn-primary' : ''}`}
            onClick={() => setHighlightWatch((v) => !v)}
          >
            My Stocks
          </button>

          <button
            type="button"
            className={`sc-btn sc-btn-sm${showContext ? ' sc-btn-primary' : ''}`}
            onClick={() => setShowContext((v) => !v)}
          >
            Background pool
          </button>

          {canApplyBrush && (
            <button
              type="button"
              className={`sc-btn sc-btn-sm${brushMode ? ' sc-btn-primary' : ''}`}
              onClick={() => setBrushMode((v) => !v)}
              title="Drag a rectangle on the chart to apply as a screener filter"
            >
              {brushMode ? 'Drag region to filter...' : 'Brush to Filter'}
            </button>
          )}

          <div style={{ display: 'inline-flex', gap: 4 }}>
            <button type="button" className="sc-icon-btn" aria-label="Zoom in" onClick={handleZoomIn}>
              <ZoomIn size={14} />
            </button>
            <button type="button" className="sc-icon-btn" aria-label="Zoom out" onClick={handleZoomOut}>
              <ZoomOut size={14} />
            </button>
            <button
              type="button"
              className="sc-icon-btn"
              aria-label="Reset view"
              onClick={() => {
                setZoom(null)
                setBrushMode(false)
              }}
            >
              <RotateCcw size={14} />
            </button>
          </div>
        </div>
      </div>

      <div style={{ position: 'relative', width: '100%' }}>
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          style={{
            width: '100%',
            height: 'auto',
            maxHeight: 420,
            borderRadius: 14,
            background: 'rgba(128,128,128,0.03)',
            cursor: brushMode ? 'crosshair' : 'default',
            userSelect: 'none',
          }}
          onMouseDown={(e) => {
            const pt = clientToSvg(e)
            if (pt) {
              setDragStart(pt)
              setDragCur(pt)
            }
          }}
          onMouseMove={(e) => {
            if (dragStart) {
              const pt = clientToSvg(e)
              if (pt) setDragCur(pt)
            }
          }}
          onMouseUp={() => {
            if (dragStart && dragCur) {
              commitBrush(dragStart, dragCur)
            }
            setDragStart(null)
            setDragCur(null)
          }}
        >
          {/* Grid lines */}
          {xTicks.map((t, i) => {
            const x = toPxX(t)
            return (
              <g key={`x-${i}`}>
                <line x1={x} y1={PAD.top} x2={x} y2={PAD.top + PH} stroke="currentColor" strokeOpacity={0.08} />
                <text x={x} y={H - 18} textAnchor="middle" fontSize="10.5" fill="var(--sc-muted-white)">
                  {t.toFixed(0)}
                </text>
              </g>
            )
          })}
          {yTicks.map((t, i) => {
            const y = toPxY(t)
            return (
              <g key={`y-${i}`}>
                <line x1={PAD.left} y1={y} x2={PAD.left + PW} y2={y} stroke="currentColor" strokeOpacity={0.08} />
                <text x={PAD.left - 8} y={y + 3} textAnchor="end" fontSize="10.5" fill="var(--sc-muted-white)">
                  {t.toFixed(0)}
                </text>
              </g>
            )
          })}

          {/* Axis Labels */}
          <text x={PAD.left + PW / 2} y={H - 4} textAnchor="middle" fontSize="11" fontWeight="600" fill="var(--sc-muted-white)">
            {xMeta.label}
          </text>
          <text
            x={14}
            y={PAD.top + PH / 2}
            textAnchor="middle"
            fontSize="11"
            fontWeight="600"
            fill="var(--sc-muted-white)"
            transform={`rotate(-90 14 ${PAD.top + PH / 2})`}
          >
            {yMeta.label}
          </text>

          {/* Points */}
          {points.map((p) => {
            const cx = toPxX(p.xv)
            const cy = toPxY(p.yv)
            if (cx < PAD.left || cx > PAD.left + PW || cy < PAD.top || cy > PAD.top + PH) return null
            const isSel = selectedSymbol === p.row.symbol
            const isWatched = highlightWatch && p.watched
            const r = isSel ? 6.5 : isWatched ? 5.2 : p.matched ? 4 : 2.6
            return (
              <g key={p.row.symbol}>
                <circle
                  cx={cx}
                  cy={cy}
                  r={r}
                  fill={pointColor(p.row)}
                  fillOpacity={p.matched ? 0.85 : 0.16}
                  stroke={isSel ? 'var(--sc-ink-white)' : isWatched ? '#f59e0b' : 'none'}
                  strokeWidth={isSel ? 2 : isWatched ? 1.8 : 0}
                  style={{ cursor: 'pointer' }}
                  onMouseEnter={() => setHovered({ row: p.row, cx, cy })}
                  onMouseLeave={() => setHovered((h) => (h?.row.symbol === p.row.symbol ? null : h))}
                  onClick={(e) => {
                    e.stopPropagation()
                    onSelectStock(p.row.symbol)
                  }}
                />
                {isWatched && p.matched && (
                  <text
                    x={cx}
                    y={cy - 8}
                    textAnchor="middle"
                    fontSize="9.5"
                    fontWeight="700"
                    fill="var(--sc-ink-white)"
                    pointerEvents="none"
                  >
                    {p.row.symbol}
                  </text>
                )}
              </g>
            )
          })}

          {/* Drag Brush Rect */}
          {dragStart && dragCur && (
            <rect
              x={Math.min(dragStart.x, dragCur.x)}
              y={Math.min(dragStart.y, dragCur.y)}
              width={Math.abs(dragCur.x - dragStart.x)}
              height={Math.abs(dragCur.y - dragStart.y)}
              fill={brushMode ? 'rgba(16, 185, 129, 0.18)' : 'rgba(59, 130, 246, 0.15)'}
              stroke={brushMode ? '#10b981' : '#3b82f6'}
              strokeWidth="1.5"
              strokeDasharray="4 3"
            />
          )}
        </svg>

        {hovered && (
          <div
            style={{
              position: 'absolute',
              left: hovered.cx > W * 0.65 ? 'auto' : Math.min(82, (hovered.cx / W) * 100) + '%',
              right: hovered.cx > W * 0.65 ? '16px' : 'auto',
              top: Math.max(8, Math.min(72, (hovered.cy / H) * 100 - 10)) + '%',
              padding: '8px 10px',
              borderRadius: 10,
              background: 'var(--sc-surf-white)',
              border: '1px solid var(--sc-line-white)',
              boxShadow: '0 8px 24px rgba(0,0,0,0.14)',
              pointerEvents: 'none',
              fontSize: 12,
              zIndex: 10,
              minWidth: 165,
            }}
          >
            <div style={{ fontWeight: 700 }}>{hovered.row.symbol} · #{hovered.row.rank}</div>
            <div style={{ fontSize: 11, color: 'var(--sc-muted-white)', marginBottom: 4 }}>
              {hovered.row.name}
            </div>
            <div>X: {xMeta.fmt(xMeta.get(hovered.row) ?? 0)}</div>
            <div>Y: {yMeta.fmt(yMeta.get(hovered.row) ?? 0)}</div>
          </div>
        )}
      </div>
    </div>
  )
}
