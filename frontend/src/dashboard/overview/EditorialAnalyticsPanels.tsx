import { useMemo, useState } from 'react'
import { ArrowRight, Info, ListFilter } from 'lucide-react'
import { Link } from '../ui'
import { change, count, rank, valid } from '../format'
import { percent } from '../quantMetrics'
import { href } from '../paths'
import { cost, swing, type Row } from '../selectors'
import type { Cohort } from '../types'
import { WidgetHeading } from './WidgetHeading'

type EditorialPanelsProps = {
  cohort: Cohort
  rows: Row[]
  medianDailyRms: number | null
  medianDownside: number | null
  onSelectStock: (symbol: string) => void
}

const bucketDefs = [
  { id: '<1.0%', label: '<1%', range: '< 1.0%/day', min: 0, max: 0.01 },
  { id: '1.0–1.5%', label: '1–1.5', range: '1.0–1.5%/day', min: 0.01, max: 0.015 },
  { id: '1.5–2.0%', label: '1.5–2', range: '1.5–2.0%/day', min: 0.015, max: 0.02 },
  { id: '2.0–2.5%', label: '2–2.5', range: '2.0–2.5%/day', min: 0.02, max: 0.025 },
  { id: '2.5–3.0%', label: '2.5–3', range: '2.5–3.0%/day', min: 0.025, max: 0.03 },
  { id: '3.0%+', label: '3%+', range: '≥ 3.0%/day', min: 0.03, max: Infinity },
]

function SplitNum({ value }: { value: string | null }) {
  if (!value || value === '—') return <span className="sr-hero-num">—</span>
  const match = value.match(/^([±−\-+]?)(.+?)((?:%\/day|%)?)$/)
  if (!match) return <span className="sr-hero-num">{value}</span>
  const [, prefix, core, suffix] = match
  return (
    <span className="sr-hero-num">
      {prefix && <span className="sr-num-prefix">{prefix}</span>}
      <span>{core}</span>
      {suffix && <span className="sr-num-suffix">{suffix}</span>}
    </span>
  )
}

export function EditorialAnalyticsPanels({
  cohort,
  rows,
  medianDailyRms,
  medianDownside,
  onSelectStock,
}: EditorialPanelsProps) {
  // --- 1. Yellow Volatility ---
  const [volMode, setVolMode] = useState<'buckets' | 'regimes'>('buckets')
  const [selectedVolId, setSelectedVolId] = useState<string>('1.5–2.0%')
  const [hoveredVolId, setHoveredVolId] = useState<string | null>(null)
  const [openPop, setOpenPop] = useState<'vol' | 'down' | 'downInfo' | 'liq' | null>(null)

  const volRows = useMemo(
    () => rows.filter((r) => !r.volatility_warning && valid(r.daily_rms_return)),
    [rows],
  )

  const volItems = useMemo(() => {
    if (volMode === 'buckets') {
      return bucketDefs.map((b) => {
        const matches = volRows
          .filter((r) => r.daily_rms_return! >= b.min && r.daily_rms_return! < b.max)
          .sort((a, b2) => a.rank - b2.rank)
        return {
          id: b.id,
          label: b.label,
          range: b.range,
          matches,
          pct: volRows.length ? (matches.length / volRows.length) * 100 : 0,
          screenerHref: href('/stocks', { universe: cohort, view: 'Risk' }),
        }
      })
    }
    const regimes = [
      { id: '0', label: 'Calm', range: '≤25th vol pct', swingVal: 0 },
      { id: '1', label: 'Normal', range: '25th–75th pct', swingVal: 1 },
      { id: '2', label: 'Turbulent', range: '≥75th vol pct', swingVal: 2 },
    ]
    const regimeTotal = Math.max(1, rows.filter((r) => swing(r) !== null).length)
    return regimes.map((reg) => {
      const matches = rows.filter((r) => swing(r) === reg.swingVal).sort((a, b) => a.rank - b.rank)
      return {
        id: reg.id,
        label: reg.label,
        range: reg.range,
        matches,
        pct: (matches.length / regimeTotal) * 100,
        screenerHref: href('/stocks', { universe: cohort, swing: reg.id, view: 'Risk' }),
      }
    })
  }, [volMode, volRows, rows, cohort])

  const maxVolPct = Math.max(1, ...volItems.map((v) => v.pct))
  const activeVol =
    volItems.find((v) => v.id === (hoveredVolId ?? selectedVolId)) ?? volItems[Math.min(2, volItems.length - 1)]

  // --- 2. Lavender Downside ---
  const [downThresholdPct, setDownThresholdPct] = useState<number>(-15)
  const [hoveredPillar, setHoveredPillar] = useState<number | null>(null)

  const downsideRows = useMemo(
    () =>
      rows
        .filter((r) => !r.volatility_warning && valid(r.raw_return_floor))
        .sort((a, b) => a.raw_return_floor! - b.raw_return_floor!),
    [rows],
  )

  const thresholdDecimal = downThresholdPct / 100
  const belowThreshold = useMemo(
    () => downsideRows.filter((r) => r.raw_return_floor! <= thresholdDecimal),
    [downsideRows, thresholdDecimal],
  )
  const belowPct = downsideRows.length ? (belowThreshold.length / downsideRows.length) * 100 : 0

  const pillarCount = 38
  const pillars = useMemo(() => {
    if (!downsideRows.length) return []
    const minV = downsideRows[0].raw_return_floor!
    const maxV = downsideRows[downsideRows.length - 1].raw_return_floor!
    const span = Math.max(0.01, maxV - minV)
    return Array.from({ length: pillarCount }, (_, i) => {
      const idx = Math.min(
        downsideRows.length - 1,
        Math.floor((i / (pillarCount - 1)) * (downsideRows.length - 1)),
      )
      const r = downsideRows[idx]
      const norm = 0.16 + 0.8 * (1 - (r.raw_return_floor! - minV) / span)
      return { norm, row: r, inTail: r.raw_return_floor! <= thresholdDecimal }
    })
  }, [downsideRows, thresholdDecimal])

  // Position of threshold marker along the 38-pillar x-axis
  const tailRatio = downsideRows.length ? belowThreshold.length / downsideRows.length : 0
  const markerX = 6 + Math.min(1, Math.max(0, tailRatio)) * 208

  // --- 3. Mint Liquidity ---
  const [selectedLiqBand, setSelectedLiqBand] = useState<'0' | '1' | '2'>('2')
  const validCostRows = useMemo(() => rows.filter((r) => cost(r) !== null), [rows])
  const unavailableCostCount = Math.max(0, rows.length - validCostRows.length)
  const liqBands = useMemo(() => {
    const defs: { id: '0' | '1' | '2'; label: string; interval: string; color: string }[] = [
      { id: '0', label: 'Low', interval: '<30% impact prob', color: '#0e9f6e' },
      { id: '1', label: 'Watch', interval: '30–60% impact prob', color: '#d97706' },
      { id: '2', label: 'High', interval: '>60% impact prob', color: '#dc2626' },
    ]
    const denom = Math.max(1, validCostRows.length)
    return defs.map((d) => {
      const matches = validCostRows
        .filter((r) => cost(r) === Number(d.id))
        .sort((a, b) => (b.liquidity_probability ?? 0) - (a.liquidity_probability ?? 0))
      return { ...d, matches, pct: (matches.length / denom) * 100 }
    })
  }, [validCostRows])

  const activeLiq = liqBands.find((b) => b.id === selectedLiqBand) ?? liqBands[0]
  const watchHighPct = liqBands[1].pct + liqBands[2].pct

  return (
    <section className="sr-editorial-trio" aria-label="Core predictive intelligence">
      {/* 1. EXPECTED VOLATILITY */}
      <article className="sr-ed-card sr-ed-yellow">
        <WidgetHeading
          line1="EXPECTED"
          line2="VOLATILITY"
          right={
            <div className="sr-seg-bar" role="tablist" aria-label="Volatility mode">
              <button
                type="button"
                role="tab"
                aria-selected={volMode === 'buckets'}
                className={volMode === 'buckets' ? 'active' : ''}
                onClick={() => {
                  setVolMode('buckets')
                  setSelectedVolId('1.5–2.0%')
                }}
              >
                RMS
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={volMode === 'regimes'}
                className={volMode === 'regimes' ? 'active' : ''}
                onClick={() => {
                  setVolMode('regimes')
                  setSelectedVolId('1')
                }}
              >
                Regimes
              </button>
            </div>
          }
        />

        <div className="sr-ed-metric-band">
          <SplitNum value={medianDailyRms === null ? '—' : `±${percent(medianDailyRms * 100)}/day`} />
          <div className="sr-ed-subline">
            Median daily RMS · next 21 trading days · {count(volRows.length)} listings
          </div>
        </div>

        <div className="sr-ed-chart-area">
          <div
            className={`sr-vol-bars${volMode === 'regimes' ? ' regimes' : ''}`}
            role="group"
            aria-label="Daily RMS variability distribution"
          >
            {volItems.map((b) => {
              const hPct = b.matches.length === 0 ? 0 : Math.max(8, Math.round((b.pct / maxVolPct) * 100))
              const isSelected = activeVol.id === b.id
              return (
                <button
                  key={b.id}
                  type="button"
                  className={`sr-vol-col${isSelected ? ' active' : ''}`}
                  onClick={() => setSelectedVolId(b.id)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' || e.key === ' ') {
                      e.preventDefault()
                      setSelectedVolId(b.id)
                    }
                  }}
                  onMouseEnter={() => setHoveredVolId(b.id)}
                  onMouseLeave={() => setHoveredVolId(null)}
                  title={`${b.range}: ${count(b.matches.length)} (${b.pct.toFixed(1)}%)`}
                  aria-pressed={isSelected}
                  aria-label={`${b.range}: ${count(b.matches.length)} listings (${b.pct.toFixed(1)}%)`}
                >
                  <span className="sr-vol-pct">{Math.round(b.pct)}%</span>
                  <span className="sr-vol-track">
                    <span className="sr-vol-bar" style={{ height: `${hPct}%` }} />
                  </span>
                  <span className="sr-vol-lbl">{b.label}</span>
                </button>
              )
            })}
          </div>
        </div>

        <div className="sr-foot-action">
          <div className="sr-popover-wrap">
            <button
              type="button"
              className="sr-foot-link"
              onClick={() => setOpenPop(openPop === 'vol' ? null : 'vol')}
              aria-expanded={openPop === 'vol'}
            >
              <ListFilter size={12} /> {count(activeVol.matches.length)} ({activeVol.pct.toFixed(0)}%)
            </button>
            {openPop === 'vol' && (
              <div className="sr-popover-panel" style={{ left: 0, right: 'auto' }} role="dialog" aria-label="Matching volatility stocks">
                <strong style={{ fontSize: 12 }}>{activeVol.range}</strong>
                {activeVol.matches.slice(0, 5).map((r) => (
                  <button
                    key={r.symbol}
                    type="button"
                    className="sr-delivery-row"
                    onClick={() => {
                      onSelectStock(r.symbol)
                      setOpenPop(null)
                    }}
                  >
                    <strong>{r.symbol}</strong>
                    <span className="sr-tabular">{rank(r.rank)}</span>
                    <span className="sr-tabular">
                      {valid(r.daily_rms_return) ? `±${(r.daily_rms_return * 100).toFixed(2)}%` : '—'}
                    </span>
                  </button>
                ))}
                {activeVol.matches.length > 5 && (
                  <Link href={activeVol.screenerHref} className="sr-ed-subline" style={{ marginTop: 4 }}>
                    +{count(activeVol.matches.length - 5)} more in Screener
                  </Link>
                )}
              </div>
            )}
          </div>
          <Link href={activeVol.screenerHref} className="sr-foot-link">
            Screener <ArrowRight size={12} />
          </Link>
        </div>
      </article>

      {/* 2. DOWNSIDE OUTLOOK */}
      <article className="sr-ed-card sr-ed-lavender">
        <WidgetHeading
          line1="DOWNSIDE"
          line2="OUTLOOK"
          right={
            <div className="sr-popover-wrap" style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
              <span className="sr-ed-subline">10th pct · 21D</span>
              <button
                type="button"
                className="sr-icon-btn"
                style={{ width: 22, height: 22 }}
                aria-label="Downside outlook methodology"
                aria-expanded={openPop === 'downInfo'}
                onClick={() => setOpenPop(openPop === 'downInfo' ? null : 'downInfo')}
              >
                <Info size={12} />
              </button>
              {openPop === 'downInfo' && (
                <div className="sr-popover-panel" role="dialog" aria-label="Downside outlook details">
                  <strong style={{ fontSize: 12 }}>10th-percentile 21-session estimate</strong>
                  <span className="sr-ed-subline">
                    Headline figure is the fixed cross-sectional median across eligible listings. Use the slider to inspect stocks with adverse estimates ≤ −{Math.abs(downThresholdPct)}%.
                  </span>
                  <span className="sr-ed-subline">
                    Statistical quantile estimate — not a loss cap or maximum-loss guarantee. Forward validation in progress (0/6 matured windows).
                  </span>
                </div>
              )}
            </div>
          }
        />

        <div className="sr-ed-metric-band">
          <SplitNum value={change(medianDownside) ?? '—'} />
          <div className="sr-ed-subline">
            Cross-sectional median · {count(belowThreshold.length)} ({belowPct.toFixed(1)}%) ≤ −{Math.abs(downThresholdPct)}%
          </div>
        </div>

        <div className="sr-ed-chart-area">
          <div className="sr-down-chart-wrap">
            <svg viewBox="0 0 220 124" className="sr-down-svg" role="img" aria-label="Cross-sectional downside distribution">
              <line x1="4" y1="108" x2="216" y2="108" stroke="currentColor" strokeOpacity="0.35" strokeWidth="1.2" />
              {pillars.map((p, i) => {
                const x = 6 + (i / Math.max(1, pillars.length - 1)) * 208
                const yTop = 108 - p.norm * 90
                const isHov = hoveredPillar === i
                return (
                  <g
                    key={i}
                    onMouseEnter={() => setHoveredPillar(i)}
                    onMouseLeave={() => setHoveredPillar(null)}
                    onClick={() => onSelectStock(p.row.symbol)}
                    style={{ cursor: 'pointer' }}
                  >
                    <line
                      x1={x}
                      y1={108}
                      x2={x}
                      y2={yTop}
                      stroke={isHov ? 'currentColor' : p.inTail ? '#f2f068' : 'currentColor'}
                      strokeOpacity={isHov ? 1 : p.inTail ? 0.95 : 0.28}
                      strokeWidth={isHov ? 3.5 : p.inTail ? 2.6 : 1.7}
                    />
                  </g>
                )
              })}
              {/* Integrated Threshold Marker */}
              <line
                x1={markerX}
                y1={10}
                x2={markerX}
                y2={112}
                stroke="currentColor"
                strokeWidth="1.5"
                strokeDasharray="3 3"
              />
              <circle cx={markerX} cy={12} r="4" fill="currentColor" />
              <text
                x={Math.min(190, Math.max(26, markerX))}
                y={8}
                textAnchor="middle"
                fontSize="8.5"
                fontWeight="700"
                fill="currentColor"
                opacity="0.85"
              >
                ≤ −{Math.abs(downThresholdPct)}%
              </text>
              <text x="6" y="121" textAnchor="start" fontSize="8.5" fill="currentColor" opacity="0.6">
                Deepest tail
              </text>
              <text x="214" y="121" textAnchor="end" fontSize="8.5" fill="currentColor" opacity="0.6">
                Mildest
              </text>
            </svg>
            {hoveredPillar !== null && pillars[hoveredPillar] && (
              <div className="sr-ed-lav-tip" style={{ top: 4, right: 4 }}>
                {pillars[hoveredPillar].row.symbol}: {change(pillars[hoveredPillar].row.raw_return_floor)}
              </div>
            )}
            <label className="sr-down-slider-row">
              <span className="sr-down-slider-val" title="Stocks with adverse estimate at or below this threshold">
                Adverse est. ≤ −{Math.abs(downThresholdPct)}%
              </span>
              <input
                type="range"
                min={-25}
                max={-5}
                step={1}
                value={downThresholdPct}
                onChange={(e) => setDownThresholdPct(Number(e.target.value))}
                aria-label="Stocks with adverse estimate threshold percentage"
              />
            </label>
          </div>
        </div>

        <div className="sr-foot-action">
          <div className="sr-popover-wrap">
            <button
              type="button"
              className="sr-foot-link"
              onClick={() => setOpenPop(openPop === 'down' ? null : 'down')}
              aria-expanded={openPop === 'down'}
            >
              <ListFilter size={12} /> {count(belowThreshold.length)} tail
            </button>
            {openPop === 'down' && (
              <div className="sr-popover-panel" style={{ left: 0, right: 'auto' }} role="dialog" aria-label="Deepest downside estimates">
                <strong style={{ fontSize: 12 }}>≤ −{Math.abs(downThresholdPct)}% adverse est.</strong>
                {belowThreshold.slice(0, 5).map((r) => (
                  <button
                    key={r.symbol}
                    type="button"
                    className="sr-delivery-row"
                    onClick={() => {
                      onSelectStock(r.symbol)
                      setOpenPop(null)
                    }}
                  >
                    <strong>{r.symbol}</strong>
                    <span className="sr-tabular">{rank(r.rank)}</span>
                    <span className="sr-tabular">{change(r.raw_return_floor)}</span>
                  </button>
                ))}
                {belowThreshold.length > 5 && (
                  <Link href={href('/stocks', { universe: cohort, floorBand: 'tail' })} className="sr-ed-subline" style={{ marginTop: 4 }}>
                    +{count(belowThreshold.length - 5)} more in Screener
                  </Link>
                )}
              </div>
            )}
          </div>
          <Link href={href('/stocks', { universe: cohort, floorBand: 'tail' })} className="sr-foot-link">
            Screener <ArrowRight size={12} />
          </Link>
        </div>
      </article>

      {/* 3. LIQUIDITY EXPOSURE */}
      <article className="sr-ed-card sr-ed-mint">
        <WidgetHeading
          line1="LIQUIDITY"
          line2="EXPOSURE"
          right={<span className="sr-ed-subline">{count(unavailableCostCount)} unavail.</span>}
        />

        <div className="sr-ed-metric-band">
          <SplitNum value={validCostRows.length ? `${watchHighPct.toFixed(1)}%` : '—'} />
          <div className="sr-ed-subline">Elevated impact risk (Watch + High) · {count(validCostRows.length)} valid</div>
        </div>

        <div className="sr-ed-chart-area">
          <div className="sr-liq-stack-wrap">
            <div className="sr-liq-bar" role="group" aria-label="Liquidity impact risk distribution">
              {liqBands.map((b) => {
                const isSel = b.id === activeLiq.id
                return (
                  <button
                    key={b.id}
                    type="button"
                    className={`sr-liq-seg band-${b.id}${isSel ? ' active' : ''}`}
                    style={{
                      width: `${Math.max(4, b.pct)}%`,
                      background: b.color,
                      color: '#ffffff',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      fontSize: 10.5,
                      fontWeight: 700,
                    }}
                    onClick={() => setSelectedLiqBand(b.id)}
                    title={`${b.label} (${b.interval}): ${count(b.matches.length)} (${b.pct.toFixed(1)}%)`}
                    aria-label={`${b.label} (${b.interval}): ${count(b.matches.length)} listings (${b.pct.toFixed(1)}%)`}
                    aria-pressed={isSel}
                  >
                    {b.pct >= 14 ? b.label : ''}
                  </button>
                )
              })}
            </div>

            <div className="sr-liq-cols">
              {liqBands.map((b) => (
                <button
                  key={b.id}
                  type="button"
                  className={`sr-liq-col-btn${b.id === activeLiq.id ? ' active' : ''}`}
                  onClick={() => setSelectedLiqBand(b.id)}
                  aria-pressed={b.id === activeLiq.id}
                >
                  <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                    <i className="sr-dot" style={{ background: b.color }} aria-hidden="true" />
                    {b.label}
                  </span>
                  <strong>{b.pct.toFixed(1)}%</strong>
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="sr-foot-action">
          <div className="sr-popover-wrap">
            <button
              type="button"
              className="sr-foot-link"
              onClick={() => setOpenPop(openPop === 'liq' ? null : 'liq')}
              aria-expanded={openPop === 'liq'}
            >
              <ListFilter size={12} /> {activeLiq.label} · {count(activeLiq.matches.length)}
            </button>
            {openPop === 'liq' && (
              <div className="sr-popover-panel" style={{ left: 0, right: 'auto' }} role="dialog" aria-label="Matching liquidity band stocks">
                <strong style={{ fontSize: 12 }}>
                  {activeLiq.label} ({activeLiq.interval})
                </strong>
                {activeLiq.matches.slice(0, 5).map((r) => (
                  <button
                    key={r.symbol}
                    type="button"
                    className="sr-delivery-row"
                    onClick={() => {
                      onSelectStock(r.symbol)
                      setOpenPop(null)
                    }}
                  >
                    <strong>{r.symbol}</strong>
                    <span className="sr-tabular">{rank(r.rank)}</span>
                    <span className="sr-tabular">
                      {valid(r.liquidity_probability) ? `${(r.liquidity_probability * 100).toFixed(0)}%` : '—'}
                    </span>
                  </button>
                ))}
                {activeLiq.matches.length > 5 && (
                  <Link href={href('/stocks', { universe: cohort, cost: activeLiq.id, view: 'Risk' })} className="sr-ed-subline" style={{ marginTop: 4 }}>
                    +{count(activeLiq.matches.length - 5)} more in Screener
                  </Link>
                )}
              </div>
            )}
          </div>
          <Link href={href('/stocks', { universe: cohort, cost: activeLiq.id, view: 'Risk' })} className="sr-foot-link">
            Screener <ArrowRight size={12} />
          </Link>
        </div>
      </article>
    </section>
  )
}
