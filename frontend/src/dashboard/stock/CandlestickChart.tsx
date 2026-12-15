import { useId, useMemo, useRef, useState } from 'react'
import { Maximize2, Minimize2, RotateCcw, SlidersHorizontal, ZoomIn, ZoomOut } from 'lucide-react'
import { useData } from '../client'
import { change, count, dateText, money, valid } from '../format'
import type { NiftySeries, Stock } from '../types'
import { StockHeading } from './StockHeading'
import { buildOhlcBars, computeDownsideHorizon, computePeriodStats, type OhlcBar } from './stockMetrics'

type RangeKey = '3M' | '6M' | '1Y' | '3Y' | 'ALL'
const RANGE_MONTHS: Record<RangeKey, number | null> = {
  '3M': 3,
  '6M': 6,
  '1Y': 12,
  '3Y': 36,
  ALL: null,
}

type ChartMode = 'candle' | 'line' | 'area'

function formatAxisDate(iso: string) {
  const t = Date.parse(iso)
  if (!Number.isFinite(t)) return iso
  return new Date(t).toLocaleDateString('en-GB', {
    timeZone: 'UTC',
    month: 'short',
    year: '2-digit',
  })
}

export function CandlestickChart({
  data,
  rawFloor,
  quarantined,
}: {
  data: Stock
  rawFloor: number | null | undefined
  quarantined: boolean
}) {
  const gradId = useId()
  const [range, setRange] = useState<RangeKey>('1Y')
  const [mode, setMode] = useState<ChartMode>('candle')
  const [showNifty, setShowNifty] = useState(false)
  const [showVolume, setShowVolume] = useState(true)
  const [showDownside, setShowDownside] = useState(true)
  const [settingsOpen, setSettingsOpen] = useState(false)
  const [expanded, setExpanded] = useState(false)
  const [hoverIdx, setHoverIdx] = useState<number | null>(null)
  const [zoomCount, setZoomCount] = useState<number | null>(null)
  const [panOffset, setPanOffset] = useState(0)
  const [selectedAction, setSelectedAction] = useState<{ date: string; type: string } | null>(null)
  const dragRef = useRef<{ startX: number; startOffset: number } | null>(null)
  const svgRef = useRef<SVGSVGElement | null>(null)
  const chartWrapRef = useRef<HTMLDivElement | null>(null)
  const sliderTrackRef = useRef<HTMLDivElement | null>(null)

  const nifty = useData<NiftySeries>(showNifty ? '/benchmark/nifty50' : '')

  const end = data.prices.at(-1)?.date
  const slicedPrices = useMemo(() => {
    if (!end) return []
    const months = RANGE_MONTHS[range]
    if (months === null) return data.prices.filter((p) => valid(p.close) && p.close > 0)
    const from = new Date(end)
    from.setUTCMonth(from.getUTCMonth() - months)
    const start = from.toISOString().slice(0, 10)
    return data.prices.filter((p) => p.date >= start && valid(p.close) && p.close > 0)
  }, [data.prices, end, range])

  const rankByDate = useMemo(() => {
    const map = new Map<string, Stock['history'][number]>()
    for (const r of data.history) {
      if (!data.rank_history_warning_from || r.date < data.rank_history_warning_from) {
        map.set(r.date, r)
      }
    }
    return map
  }, [data.history, data.rank_history_warning_from])

  const niftyByDate = useMemo(() => {
    if (!showNifty || !slicedPrices.length) return new Map<string, number>()
    const start = slicedPrices[0].date
    const firstClose = slicedPrices[0].close
    const series = (nifty.value?.data.series ?? []).filter(
      (p) => p.date >= start && p.date <= (end ?? '') && valid(p.close) && p.close > 0,
    )
    const base = series[0]?.close
    if (!valid(base) || base <= 0 || !valid(firstClose)) return new Map<string, number>()
    return new Map(series.map((p) => [p.date, (p.close / base) * firstClose]))
  }, [showNifty, nifty.value, slicedPrices, end])

  const { bars: allBars, hasCoherentOhlc } = useMemo(
    () => buildOhlcBars(slicedPrices, data.price_activity, rankByDate, niftyByDate),
    [slicedPrices, data.price_activity, rankByDate, niftyByDate],
  )

  const activeMode: ChartMode = mode === 'candle' && !hasCoherentOhlc ? 'line' : mode

  // Apply zoom & pan window cleanly
  const totalBars = allBars.length
  const minWindow = Math.min(15, totalBars)
  const countShown = zoomCount ? Math.max(minWindow, Math.min(totalBars, zoomCount)) : totalBars
  const maxPanOffset = Math.max(0, totalBars - countShown)
  const clampedPanOffset = Math.max(0, Math.min(maxPanOffset, panOffset))
  const windowEnd = totalBars - clampedPanOffset
  const windowStart = Math.max(0, windowEnd - countShown)

  const visibleBars = useMemo(
    () => (totalBars ? allBars.slice(windowStart, windowEnd) : []),
    [allBars, totalBars, windowStart, windowEnd],
  )

  const applyWindow = (nextStart: number, nextEnd: number) => {
    if (totalBars <= minWindow) return
    let s = Math.max(0, Math.min(totalBars - minWindow, Math.round(nextStart)))
    const e = Math.max(s + minWindow, Math.min(totalBars, Math.round(nextEnd)))
    if (e - s < minWindow) {
      s = Math.max(0, e - minWindow)
    }
    const nextCount = e - s
    setZoomCount(nextCount >= totalBars ? null : nextCount)
    setPanOffset(totalBars - e)
    setHoverIdx(null)
  }

  const startSliderDrag = (mode: 'left' | 'right' | 'window', clientX: number) => {
    const rect = sliderTrackRef.current?.getBoundingClientRect()
    if (!rect || rect.width <= 0) return
    const width = rect.width
    const initStart = windowStart
    const initEnd = windowEnd

    const onMove = (ev: PointerEvent) => {
      const deltaBars = Math.round(((ev.clientX - clientX) / width) * totalBars)
      if (mode === 'left') {
        const nextStart = Math.max(0, Math.min(initEnd - minWindow, initStart + deltaBars))
        applyWindow(nextStart, initEnd)
      } else if (mode === 'right') {
        const nextEnd = Math.max(initStart + minWindow, Math.min(totalBars, initEnd + deltaBars))
        applyWindow(initStart, nextEnd)
      } else {
        const span = initEnd - initStart
        const nextStart = Math.max(0, Math.min(totalBars - span, initStart + deltaBars))
        applyWindow(nextStart, nextStart + span)
      }
    }

    const onUp = () => {
      window.removeEventListener('pointermove', onMove)
      window.removeEventListener('pointerup', onUp)
      window.removeEventListener('pointercancel', onUp)
    }

    window.addEventListener('pointermove', onMove)
    window.addEventListener('pointerup', onUp)
    window.addEventListener('pointercancel', onUp)
  }

  const handleRangeChange = (next: RangeKey) => {
    setRange(next)
    setHoverIdx(null)
    setZoomCount(null)
    setPanOffset(0)
  }

  const stats = useMemo(() => computePeriodStats(visibleBars), [visibleBars])
  const lastBar = visibleBars.at(-1)
  const downsideHorizon = useMemo(
    () => computeDownsideHorizon(lastBar?.close, rawFloor, quarantined),
    [lastBar?.close, rawFloor, quarantined],
  )

  const visibleActions = useMemo(() => {
    if (!visibleBars.length) return []
    const s = visibleBars[0].date
    const e = visibleBars[visibleBars.length - 1].date
    return (data.corporate_actions ?? []).filter((a) => a.date >= s && a.date <= e)
  }, [data.corporate_actions, visibleBars])

  const isZoomed = zoomCount !== null && zoomCount < allBars.length
  const activeIdx =
    hoverIdx !== null && hoverIdx >= 0 && hoverIdx < visibleBars.length
      ? hoverIdx
      : Math.max(0, visibleBars.length - 1)
  const inspected: OhlcBar | undefined = visibleBars[activeIdx]

  const navSparkPath = useMemo(() => {
    if (allBars.length < 2) return ''
    let lo = Infinity
    let hi = -Infinity
    for (const b of allBars) {
      if (b.close < lo) lo = b.close
      if (b.close > hi) hi = b.close
    }
    const span = Math.max(0.01, hi - lo)
    return allBars
      .map((b, i) => {
        const x = (i / (allBars.length - 1)) * 1000
        const y = 26 - ((b.close - lo) / span) * 22
        return `${i === 0 ? 'M' : 'L'} ${x.toFixed(1)} ${y.toFixed(1)}`
      })
      .join(' ')
  }, [allBars])

  if (!allBars.length) {
    return (
      <article className="st-card st-surf-white st-span-12" aria-label="Price Performance">
        <StockHeading line1="PRICE" line2="PERFORMANCE" />
        <p className="st-subline">No verified historical price observations available for this listing.</p>
      </article>
    )
  }

  // SVG Layout Geometry
  const W = 1120
  const H = expanded ? 460 : 330
  const padL = 14
  const padR = 72
  const padT = 18
  const volH = showVolume ? 54 : 0
  const volGap = showVolume ? 14 : 0
  const padB = 28
  const plotH = H - padT - padB - volH - volGap
  const forwardW = showDownside && downsideHorizon ? 94 : 10
  const plotW = W - padL - padR - forwardW

  let minP = Math.min(...visibleBars.map((b) => b.low))
  let maxP = Math.max(...visibleBars.map((b) => b.high))
  if (showNifty) {
    for (const b of visibleBars) {
      if (valid(b.nifty)) {
        minP = Math.min(minP, b.nifty)
        maxP = Math.max(maxP, b.nifty)
      }
    }
  }
  if (showDownside && downsideHorizon) {
    minP = Math.min(minP, downsideHorizon.impliedPrice)
  }
  const pSpan = Math.max(0.01, maxP - minP)
  const yMin = minP - pSpan * 0.06
  const yMax = maxP + pSpan * 0.06
  const yOf = (val: number) => padT + ((yMax - val) / (yMax - yMin)) * plotH

  const n = visibleBars.length
  const stepX = n > 1 ? plotW / n : plotW
  const xOf = (i: number) => padL + (i + 0.5) * stepX
  const candleW = Math.max(2, Math.min(10, stepX * 0.64))

  const maxVol = Math.max(1, ...visibleBars.map((b) => b.volume ?? 0))
  const volTop = padT + plotH + volGap

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => yMin + t * (yMax - yMin))
  const xTickIndices =
    n <= 5
      ? visibleBars.map((_, i) => i)
      : [0, Math.floor((n - 1) * 0.25), Math.floor((n - 1) * 0.5), Math.floor((n - 1) * 0.75), n - 1]

  const linePath = visibleBars.map((b, i) => `${i === 0 ? 'M' : 'L'} ${xOf(i).toFixed(1)} ${yOf(b.close).toFixed(1)}`).join(' ')
  const areaPath = `${linePath} L ${xOf(n - 1).toFixed(1)} ${(padT + plotH).toFixed(1)} L ${xOf(0).toFixed(1)} ${(padT + plotH).toFixed(1)} Z`

  const niftyPts = visibleBars
    .map((b, i) => (valid(b.nifty) ? `${xOf(i).toFixed(1)},${yOf(b.nifty).toFixed(1)}` : null))
    .filter(Boolean)
    .join(' ')

  const handlePointerMove = (clientX: number) => {
    const svg = svgRef.current
    if (!svg) return
    const rect = svg.getBoundingClientRect()
    const relX = ((clientX - rect.left) / rect.width) * W
    if (dragRef.current) {
      const dx = relX - dragRef.current.startX
      const barsMoved = Math.round(dx / Math.max(2, stepX))
      const countShown = zoomCount ?? allBars.length
      const maxOffset = Math.max(0, allBars.length - countShown)
      setPanOffset(Math.max(0, Math.min(maxOffset, dragRef.current.startOffset + barsMoved)))
      return
    }
    const idx = Math.round((relX - padL) / stepX - 0.5)
    if (idx >= 0 && idx < n) setHoverIdx(idx)
  }

  const handleZoom = (factor: number) => {
    setZoomCount((prev) => {
      const cur = prev ?? allBars.length
      const next = Math.max(15, Math.min(allBars.length, Math.round(cur * factor)))
      return next >= allBars.length ? null : next
    })
  }

  const chartBody = (
    <article
      className={`st-card st-surf-white ${expanded ? 'st-modal-card' : 'st-span-12'}`}
      aria-label="Price Performance"
    >
      <StockHeading
        line1="PRICE"
        line2="PERFORMANCE"
        right={
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap', justifyContent: 'flex-end' }}>
            <div className="st-seg-bar" role="group" aria-label="Chart period">
              {(Object.keys(RANGE_MONTHS) as RangeKey[]).map((key) => (
                <button
                  key={key}
                  type="button"
                  aria-pressed={range === key}
                  onClick={() => handleRangeChange(key)}
                >
                  {key}
                </button>
              ))}
            </div>
            <button
              type="button"
              className="st-icon-btn"
              title="Zoom in"
              aria-label="Zoom in"
              onClick={() => handleZoom(0.65)}
            >
              <ZoomIn size={15} />
            </button>
            <button
              type="button"
              className="st-icon-btn"
              title="Zoom out"
              aria-label="Zoom out"
              onClick={() => handleZoom(1.45)}
            >
              <ZoomOut size={15} />
            </button>
            {isZoomed && (
              <button
                type="button"
                className="st-icon-btn"
                title="Reset zoom"
                aria-label="Reset zoom"
                onClick={() => {
                  setZoomCount(null)
                  setPanOffset(0)
                }}
              >
                <RotateCcw size={14} />
              </button>
            )}
            <button
              type="button"
              className="st-icon-btn"
              title="Chart settings"
              aria-label="Chart settings"
              aria-expanded={settingsOpen}
              onClick={() => setSettingsOpen((v) => !v)}
            >
              <SlidersHorizontal size={15} />
            </button>
            <button
              type="button"
              className="st-icon-btn"
              title={expanded ? 'Close expanded chart' : 'Expand chart'}
              aria-label={expanded ? 'Close expanded chart' : 'Expand chart'}
              onClick={() => setExpanded((v) => !v)}
            >
              {expanded ? <Minimize2 size={15} /> : <Maximize2 size={15} />}
            </button>
          </div>
        }
      />

      {settingsOpen && (
        <div className="st-popover" role="dialog" aria-label="Chart display settings">
          <div style={{ fontWeight: 700, fontSize: 12, textTransform: 'uppercase', letterSpacing: '0.04em', color: 'var(--text-muted)' }}>
            Chart Mode
          </div>
          <div className="st-seg-bar" style={{ width: '100%' }}>
            {(
              [
                ['candle', 'Candles'],
                ['line', 'Line'],
                ['area', 'Area'],
              ] as [ChartMode, string][]
            ).map(([m, label]) => (
              <button
                key={m}
                type="button"
                style={{ flex: 1 }}
                disabled={m === 'candle' && !hasCoherentOhlc}
                aria-pressed={activeMode === m}
                onClick={() => setMode(m)}
              >
                {label}
              </button>
            ))}
          </div>
          <label>
            <span>NIFTY 50 rebased</span>
            <input type="checkbox" checked={showNifty} onChange={(e) => setShowNifty(e.target.checked)} />
          </label>
          <label>
            <span>Trading volume</span>
            <input type="checkbox" checked={showVolume} onChange={(e) => setShowVolume(e.target.checked)} />
          </label>
          {downsideHorizon && (
            <label>
              <span>21d 10th-pct horizon</span>
              <input type="checkbox" checked={showDownside} onChange={(e) => setShowDownside(e.target.checked)} />
            </label>
          )}
          <div style={{ fontSize: 11, color: 'var(--text-muted)', borderTop: '1px solid var(--border-subtle)', paddingTop: 6 }}>
            {hasCoherentOhlc
              ? 'Basis: Adjusted OHLC & end-of-day volume.'
              : 'Basis: Adjusted end-of-day close.'}
          </div>
        </div>
      )}

      {/* Clean Aligned Chart Info Strip (Updates on hover without layout shift) */}
      <div className="st-chart-strip" aria-live="polite">
        <div className="st-chart-ohlc">
          <strong>{inspected ? dateText(inspected.date) : '—'}</strong>
          {hasCoherentOhlc ? (
            <>
              <span>
                O <strong>{money(inspected?.open) ?? '—'}</strong>
              </span>
              <span>
                H <strong>{money(inspected?.high) ?? '—'}</strong>
              </span>
              <span>
                L <strong>{money(inspected?.low) ?? '—'}</strong>
              </span>
              <span>
                C <strong>{money(inspected?.close) ?? '—'}</strong>
              </span>
            </>
          ) : (
            <span>
              Close <strong>{money(inspected?.close) ?? '—'}</strong>
            </span>
          )}
          <span>
            Vol <strong>{valid(inspected?.volume) ? count(inspected?.volume) : '—'}</strong>
          </span>
          {valid(inspected?.retPrev) && (
            <span
              style={{
                color: inspected!.retPrev! >= 0 ? 'var(--st-candle-up)' : 'var(--st-candle-down)',
                fontWeight: 700,
              }}
            >
              {change(inspected!.retPrev)}
            </span>
          )}
        </div>
        <div style={{ color: 'var(--card-muted)', fontWeight: 600 }}>
          {inspected?.rank
            ? `Saved rank #${count(inspected.rank.rank)} / ${count(inspected.rank.size)}`
            : 'No saved rank on date'}
        </div>
      </div>

      {/* Interactive SVG Financial Chart */}
      <div
        ref={chartWrapRef}
        style={{ width: '100%', overflow: 'hidden', touchAction: 'pan-y' }}
        tabIndex={0}
        aria-label="Interactive price chart. Use Left and Right arrow keys to inspect sessions."
        onKeyDown={(e) => {
          if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return
          e.preventDefault()
          setHoverIdx(
            e.key === 'Home'
              ? 0
              : e.key === 'End'
                ? n - 1
                : Math.max(0, Math.min(n - 1, activeIdx + (e.key === 'ArrowLeft' ? -1 : 1))),
          )
        }}
      >
        <svg
          ref={svgRef}
          viewBox={`0 0 ${W} ${H}`}
          style={{ width: '100%', height: 'auto', display: 'block', userSelect: 'none', cursor: isZoomed ? 'grab' : 'crosshair' }}
          onMouseMove={(e) => handlePointerMove(e.clientX)}
          onMouseDown={(e) => {
            const rect = e.currentTarget.getBoundingClientRect()
            dragRef.current = { startX: ((e.clientX - rect.left) / rect.width) * W, startOffset: panOffset }
          }}
          onMouseUp={() => {
            dragRef.current = null
          }}
          onMouseLeave={() => {
            dragRef.current = null
            setHoverIdx(null)
          }}
        >
          <defs>
            <linearGradient id={gradId} x1="0" x2="0" y1="0" y2="1">
              <stop offset="0%" stopColor="var(--brand-indigo, #4f46e5)" stopOpacity={0.28} />
              <stop offset="100%" stopColor="var(--brand-indigo, #4f46e5)" stopOpacity={0.02} />
            </linearGradient>
            <pattern id={`${gradId}-stripe`} width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
              <line x1="0" y1="0" x2="0" y2="6" stroke="#8b5cf6" strokeWidth="1.5" strokeOpacity="0.22" />
            </pattern>
          </defs>

          {/* Horizontal Price Grid */}
          {yTicks.map((v, i) => {
            const y = yOf(v)
            return (
              <g key={i}>
                <line x1={padL} x2={padL + plotW} y1={y} y2={y} stroke="var(--card-line)" strokeDasharray="2 4" />
                <text x={W - 6} y={y + 3.5} textAnchor="end" fontSize="11" fill="var(--card-muted)">
                  ₹{count(Math.round(v))}
                </text>
              </g>
            )
          })}

          {/* Forward 21-Session Downside Horizon Region (Anchored strictly to forecast origin) */}
          {showDownside && downsideHorizon && lastBar && (
            <g>
              <rect
                x={padL + plotW}
                y={padT}
                width={forwardW}
                height={plotH}
                fill={`url(#${gradId}-stripe)`}
                rx={4}
              />
              <line
                x1={xOf(n - 1)}
                y1={yOf(lastBar.close)}
                x2={padL + plotW + forwardW - 6}
                y2={yOf(downsideHorizon.impliedPrice)}
                stroke="#7c3aed"
                strokeWidth="1.75"
                strokeDasharray="4 3"
              />
              <circle cx={xOf(n - 1)} cy={yOf(lastBar.close)} r="3.5" fill="#7c3aed" />
              <circle cx={padL + plotW + forwardW - 6} cy={yOf(downsideHorizon.impliedPrice)} r="4" fill="#7c3aed" />
              <text
                x={padL + plotW + forwardW / 2}
                y={padT + 14}
                textAnchor="middle"
                fontSize="10"
                fontWeight="700"
                fill="#6d28d9"
              >
                21D HORIZON
              </text>
              <text
                x={padL + plotW + forwardW / 2}
                y={Math.min(padT + plotH - 8, yOf(downsideHorizon.impliedPrice) + 14)}
                textAnchor="middle"
                fontSize="10.5"
                fontWeight="700"
                fill="#6d28d9"
              >
                ≈₹{count(Math.round(downsideHorizon.impliedPrice))}
              </text>
            </g>
          )}

          {/* NIFTY 50 Rebased Comparison */}
          {showNifty && niftyPts && (
            <polyline
              fill="none"
              stroke="var(--card-muted)"
              strokeWidth="1.5"
              strokeDasharray="4 3"
              points={niftyPts}
            />
          )}

          {/* Price Series: Candlesticks / Line / Area */}
          {activeMode === 'area' && <path d={areaPath} fill={`url(#${gradId})`} />}
          {(activeMode === 'line' || activeMode === 'area') && (
            <path d={linePath} fill="none" stroke="var(--brand-indigo, #4f46e5)" strokeWidth="2" />
          )}
          {activeMode === 'candle' &&
            visibleBars.map((b, i) => {
              const cx = xOf(i)
              const up = b.close >= b.open
              const color = up ? 'var(--st-candle-up)' : 'var(--st-candle-down)'
              const topBody = yOf(Math.max(b.open, b.close))
              const botBody = yOf(Math.min(b.open, b.close))
              const bodyH = Math.max(1.5, botBody - topBody)
              return (
                <g key={b.date}>
                  <line x1={cx} x2={cx} y1={yOf(b.high)} y2={yOf(b.low)} stroke={color} strokeWidth="1.2" />
                  <rect
                    x={cx - candleW / 2}
                    y={topBody}
                    width={candleW}
                    height={bodyH}
                    rx={1}
                    fill={color}
                  />
                </g>
              )
            })}

          {/* Volume Histogram */}
          {showVolume &&
            visibleBars.map((b, i) => {
              if (!valid(b.volume)) return null
              const up = b.close >= b.open
              const vh = (b.volume / maxVol) * volH
              return (
                <rect
                  key={`v-${b.date}`}
                  x={xOf(i) - candleW / 2}
                  y={volTop + volH - vh}
                  width={candleW}
                  height={Math.max(1, vh)}
                  rx={1}
                  fill={up ? 'var(--st-candle-up)' : 'var(--st-candle-down)'}
                  opacity={hoverIdx === i ? 0.85 : 0.38}
                />
              )
            })}

          {/* Corporate Action Markers */}
          {visibleActions.map((a) => {
            const idx = visibleBars.findIndex((b) => b.date >= a.date)
            if (idx < 0) return null
            const cx = xOf(idx)
            const cy = padT + plotH - 6
            return (
              <g
                key={`${a.date}-${a.type}`}
                style={{ cursor: 'pointer' }}
                onClick={() => setSelectedAction(a)}
              >
                <line x1={cx} x2={cx} y1={padT} y2={padT + plotH} stroke="#d97706" strokeDasharray="2 3" strokeOpacity={0.55} />
                <circle cx={cx} cy={cy} r="7" fill="#fef3c7" stroke="#d97706" strokeWidth="1.4" />
                <text x={cx} y={cy + 3.5} textAnchor="middle" fontSize="9" fontWeight="800" fill="#92400e">
                  {a.type.slice(0, 1).toUpperCase()}
                </text>
              </g>
            )
          })}

          {/* Crosshair */}
          {inspected && (
            <g pointerEvents="none">
              <line
                x1={xOf(activeIdx)}
                x2={xOf(activeIdx)}
                y1={padT}
                y2={padT + plotH + (showVolume ? volGap + volH : 0)}
                stroke="var(--card-ink)"
                strokeOpacity={0.35}
                strokeDasharray="3 3"
              />
              <circle
                cx={xOf(activeIdx)}
                cy={yOf(inspected.close)}
                r="4"
                fill="var(--card-ink)"
                stroke="var(--st-surf-white)"
                strokeWidth="1.5"
              />
            </g>
          )}

          {/* X-Axis Dates */}
          {xTickIndices.map((idx) => (
            <text
              key={idx}
              x={xOf(idx)}
              y={H - 6}
              textAnchor={idx === 0 ? 'start' : idx === n - 1 ? 'end' : 'middle'}
              fontSize="11"
              fill="var(--card-muted)"
            >
              {formatAxisDate(visibleBars[idx].date)}
            </text>
          ))}
        </svg>
      </div>

      {/* Interactive Timeline & Zoom Slider (dragging only, replaces scroll-wheel zoom) */}
      {totalBars > minWindow && (
        <div className="st-chart-nav" aria-label="Chart timeline zoom and pan slider">
          <div ref={sliderTrackRef} className="st-chart-nav-track">
            {navSparkPath && (
              <svg className="st-chart-nav-bg" viewBox="0 0 1000 30" preserveAspectRatio="none" aria-hidden="true">
                <path d={navSparkPath} fill="none" stroke="var(--card-muted)" strokeWidth="1.5" strokeOpacity="0.45" />
              </svg>
            )}
            <div
              className="st-chart-nav-window"
              style={{
                left: `${(windowStart / totalBars) * 100}%`,
                width: `${((windowEnd - windowStart) / totalBars) * 100}%`,
                cursor: isZoomed ? 'grab' : 'default',
              }}
              title={isZoomed ? 'Drag to pan chart window' : 'Drag side handles to zoom'}
              onPointerDown={(e) => {
                if (!isZoomed) return
                e.preventDefault()
                e.stopPropagation()
                startSliderDrag('window', e.clientX)
              }}
            />
            <button
              type="button"
              className="st-chart-nav-handle"
              style={{ left: `${(windowStart / totalBars) * 100}%` }}
              role="slider"
              aria-label="Chart start date"
              aria-valuemin={0}
              aria-valuemax={windowEnd - minWindow}
              aria-valuenow={windowStart}
              aria-valuetext={visibleBars[0] ? (dateText(visibleBars[0].date) ?? undefined) : undefined}
              onPointerDown={(e) => {
                e.preventDefault()
                e.stopPropagation()
                startSliderDrag('left', e.clientX)
              }}
              onKeyDown={(e) => {
                const step = e.shiftKey ? 10 : 1
                if (e.key === 'ArrowLeft') {
                  e.preventDefault()
                  applyWindow(windowStart - step, windowEnd)
                } else if (e.key === 'ArrowRight') {
                  e.preventDefault()
                  applyWindow(windowStart + step, windowEnd)
                } else if (e.key === 'Home') {
                  e.preventDefault()
                  applyWindow(0, windowEnd)
                }
              }}
            />
            <button
              type="button"
              className="st-chart-nav-handle"
              style={{ left: `${(windowEnd / totalBars) * 100}%` }}
              role="slider"
              aria-label="Chart end date"
              aria-valuemin={windowStart + minWindow}
              aria-valuemax={totalBars}
              aria-valuenow={windowEnd}
              aria-valuetext={visibleBars[n - 1] ? (dateText(visibleBars[n - 1].date) ?? undefined) : undefined}
              onPointerDown={(e) => {
                e.preventDefault()
                e.stopPropagation()
                startSliderDrag('right', e.clientX)
              }}
              onKeyDown={(e) => {
                const step = e.shiftKey ? 10 : 1
                if (e.key === 'ArrowLeft') {
                  e.preventDefault()
                  applyWindow(windowStart, windowEnd - step)
                } else if (e.key === 'ArrowRight') {
                  e.preventDefault()
                  applyWindow(windowStart, windowEnd + step)
                } else if (e.key === 'End') {
                  e.preventDefault()
                  applyWindow(windowStart, totalBars)
                }
              }}
            />
          </div>
          <div className="st-chart-nav-meta">
            <span>
              {visibleBars[0] ? dateText(visibleBars[0].date) : '—'} –{' '}
              {visibleBars[n - 1] ? dateText(visibleBars[n - 1].date) : '—'}
            </span>
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
              <span>
                {count(n)} / {count(totalBars)} sessions
              </span>
              {isZoomed && (
                <button
                  type="button"
                  className="st-chart-nav-reset"
                  onClick={() => {
                    setZoomCount(null)
                    setPanOffset(0)
                  }}
                >
                  Reset
                </button>
              )}
            </span>
          </div>
        </div>
      )}

      {/* Corporate Action Selected Pill */}
      {(selectedAction || visibleActions.length > 0) && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center', fontSize: 12 }}>
          <span style={{ color: 'var(--card-muted)', fontWeight: 600 }}>Corporate actions:</span>
          {visibleActions.map((a) => (
            <button
              key={`${a.date}-${a.type}`}
              type="button"
              onClick={() => setSelectedAction(a)}
              className="st-preset-btn"
              style={{ minHeight: 24, fontSize: 11.5 }}
            >
              {dateText(a.date)} · {a.type}
            </button>
          ))}
        </div>
      )}

      {/* Integrated Period Range Position Strip (Replaces 5 nested boxes) */}
      <div className="st-range-metrics">
        <span>
          <span style={{ color: 'var(--card-muted)' }}>Period return </span>
          <strong style={{ color: (stats.periodReturn ?? 0) >= 0 ? 'var(--st-candle-up)' : 'var(--st-candle-down)' }}>
            {change(stats.periodReturn) ?? '—'}
          </strong>
        </span>
        <span>
          <span style={{ color: 'var(--card-muted)' }}>From high </span>
          <strong>{change(stats.fromHigh) ?? '—'}</strong>
        </span>
        <span>
          <span style={{ color: 'var(--card-muted)' }}>Sessions </span>
          <strong>{count(stats.sessions)}</strong>
        </span>
        {downsideHorizon && showDownside && (
          <span style={{ color: 'var(--card-muted)', fontSize: 11.5 }}>
            21d 10th-pct quantile ≈ {money(downsideHorizon.impliedPrice)} (not guaranteed support)
          </span>
        )}
      </div>

      {valid(stats.low) && valid(stats.high) && valid(stats.rangePositionPct) && (
        <div className="st-range-strip" aria-label="Selected period high-low range">
          <div>
            <div style={{ fontSize: 10.5, color: 'var(--card-muted)', textTransform: 'uppercase' }}>Period Low</div>
            <strong style={{ fontSize: 13.5 }}>{money(stats.low)}</strong>
          </div>
          <div className="st-range-track">
            <span className="st-range-marker" style={{ left: `${stats.rangePositionPct}%` }} />
          </div>
          <div style={{ textAlign: 'right' }}>
            <div style={{ fontSize: 10.5, color: 'var(--card-muted)', textTransform: 'uppercase' }}>Period High</div>
            <strong style={{ fontSize: 13.5 }}>{money(stats.high)}</strong>
          </div>
        </div>
      )}
    </article>
  )

  if (expanded) {
    return (
      <>
        <article className="st-card st-surf-white st-span-12">
          <StockHeading line1="PRICE" line2="PERFORMANCE" />
          <p className="st-subline">Chart expanded in modal view.</p>
        </article>
        <div className="st-modal-backdrop" role="dialog" aria-modal="true" aria-label="Expanded Price Chart">
          {chartBody}
        </div>
      </>
    )
  }

  return chartBody
}
