import { useState } from 'react'
import {
  Activity,
  ArrowUpRight,
  ArrowUpDown,
  Award,
  ChevronDown,
  ChevronUp,
  Layers,
  Plus,
  ShieldAlert,
  Sparkles,
  TrendingDown,
} from 'lucide-react'
import { toggleWatch, usePersonal } from './personalStore'
import { HeroPriceChart } from './HeroPriceChart'
import { Sparkline, useSparklines } from './Sparkline'
import { LollipopGlowChart, OverlappingBubbles } from './BentoVisuals'
import type { Pulse } from './predictionTypes'
import { median, percent } from './quantMetrics'
import { MarketMap } from './QuantCharts'
import { useData } from './client'
import type { RiskProof } from './risk_first_data'
import { useDashboard, stockPath } from './context'
import { Link } from './ui'
import { InfoPopover, State } from './shared'
import { cost, filterRows, swing, type Row } from './selectors'
import { useRows } from './useRows'
import { change, cleanName, count, fixed, priceInr, tickerStyle, valid } from './format'
import { href } from './paths'

export default function Home() {
  const { cohort } = useDashboard()
  const { rows, state, summary } = useRows()
  const [heroMode, setHeroMode] = useState<'chart' | 'map'>('chart')
  const [activeSymbol, setActiveSymbol] = useState<string | null>(null)
  const [expandedAlert, setExpandedAlert] = useState<string | null | undefined>(undefined)
  const [compareA, setCompareA] = useState<string>('')
  const [compareB, setCompareB] = useState<string>('')

  const pulse = useData<Pulse>('/market-pulse?cohort=' + cohort)
  const proof = useData<RiskProof>('/risk-evidence')
  const { watch: savedWatch } = usePersonal()

  const list = rows && filterRows(rows, new URLSearchParams())
  const params = (preset: string) => ({
    universe: cohort,
    preset,
    ...(preset === 'volume' ? { view: 'Activity' } : {}),
  })
  const table = (k: string) => (rows ? filterRows(rows, new URLSearchParams(params(k))) : [])
  const calm = table('calmer')
  const watchBreakout = table('volume')
  const missing = table('missing')

  calm.sort((a, b) => a.rank - b.rank)
  watchBreakout.sort(
    (a, b) =>
      (a.settlement_delivery_probability ?? Infinity) - (b.settlement_delivery_probability ?? Infinity),
  )

  const reliable = list?.filter((r) => !r.volatility_warning && valid(r.daily_rms_return)) ?? []
  const moves =
    summary?.median_daily_rms ??
    median(reliable.flatMap((r) => (valid(r.daily_rms_return) ? [r.daily_rms_return] : [])))
  const downside =
    summary?.median_raw_return_floor ??
    median(reliable.flatMap((r) => (valid(r.raw_return_floor) ? [r.raw_return_floor] : [])))

  const calmCount = list ? list.filter((r) => swing(r) === 0).length : 0
  const normalCount = list ? list.filter((r) => swing(r) === 1).length : 0
  const turbCount = list ? list.filter((r) => swing(r) === 2).length : 0
  const scoredRegimeCount = calmCount + normalCount + turbCount
  const severeFloorCount =
    summary?.severe_floor_count_lt_15pct ??
    reliable.filter((r) => valid(r.raw_return_floor) && r.raw_return_floor < -0.15).length
  const lowCostCount = list ? list.filter((r) => cost(r) === 0).length : 0
  const midCostCount = list ? list.filter((r) => cost(r) === 1).length : 0
  const highCostCount = list ? list.filter((r) => cost(r) === 2).length : 0
  const coverage = proof.value?.data.floor.data.coverage

  const rowMap = new Map((list ?? []).map((r) => [r.symbol, r]))
  const watchSet = new Set(savedWatch.map((h) => h.symbol))
  const watchRows = savedWatch.map((h) => rowMap.get(h.symbol)).filter((r): r is Row => Boolean(r))
  const stripRows = (watchRows.length > 0 ? watchRows : calm).slice(0, 4)
  const sparklines = useSparklines(stripRows.map((r) => r.symbol), 21)

  const featuredRow = (activeSymbol && rowMap.get(activeSymbol)) || stripRows[0] || list?.[0] || null

  // Non-redundant Market Movers & Alerts (stocks NOT already in My Stocks)
  const moverCandidates = [
    ...watchBreakout.filter((r) => !watchSet.has(r.symbol)),
    ...calm.filter((r) => !watchSet.has(r.symbol)),
  ].slice(0, 4)
  const currentExpanded = expandedAlert === undefined ? moverCandidates[0]?.symbol ?? null : expandedAlert

  const slotA = compareA || stripRows[0]?.symbol || list?.[0]?.symbol || ''
  const slotB = compareB || stripRows[1]?.symbol || list?.[1]?.symbol || ''
  const rowA = rowMap.get(slotA)
  const rowB = rowMap.get(slotB)

  const macro = pulse.value?.data.macro
  const vix = macro?.india_vix_level
  const vixRegime = vix == null ? '—' : vix < 14 ? 'Calm' : vix <= 20 ? 'Normal' : 'Elevated'
  const breadth = macro?.market_breadth_pct_up

  const totalRegime = Math.max(1, scoredRegimeCount)
  const normPct = Number(((normalCount / totalRegime) * 100).toFixed(1))
  const calmPct = Number(((calmCount / totalRegime) * 100).toFixed(1))
  const turbPct = Number(Math.max(0, 100 - normPct - calmPct).toFixed(1))

  // Match QuantCharts.tsx Histogram bin edges: [0.5, 1.0), [1.0, 1.5), [1.5, 2.0), ...
  const moveBins = [
    { label: '0.5%', min: 0, max: 0.01 },
    { label: '1.0%', min: 0.01, max: 0.015 },
    { label: '1.5%', min: 0.015, max: 0.02 },
    { label: '2.0%', min: 0.02, max: 0.025 },
    { label: '2.5%', min: 0.025, max: 0.03 },
    { label: '3.0%', min: 0.03, max: 0.035 },
    { label: '3.5%+', min: 0.035, max: Infinity },
  ].map((b) => ({
    label: b.label,
    value: reliable.filter((r) => valid(r.daily_rms_return) && r.daily_rms_return >= b.min && r.daily_rms_return < b.max).length,
    unit: ' stocks',
  }))

  const climbers = (pulse.value?.data.movers.rank_up ?? []).slice(0, 3)
  const heating = (pulse.value?.data.movers.heating ?? []).slice(0, 3)

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      {/* Page Header */}
      <div className="line" style={{ alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
        <div>
          <h1 style={{ fontSize: 26, letterSpacing: '-0.025em' }}>Market overview</h1>
          {list && (
            <div style={{ fontSize: 13, color: 'var(--text-secondary)', marginTop: 2, display: 'flex', flexWrap: 'wrap', gap: 10, alignItems: 'center' }}>
              <span>
                {count(list.length)} listings ·{' '}
                <Link href={href('/stocks', { universe: cohort, funds: 'show' })} style={{ color: 'var(--brand-indigo)' }}>
                  {count(rows!.length - list.length)} funds and exchange-traded funds hidden
                </Link>
              </span>
              {missing.length > 0 && (
                <Link
                  href={href('/stocks', { ...params('missing'), view: 'Risk' })}
                  data-expected={missing.length}
                  className="bento-pill warn"
                >
                  {count(missing.length)} missing or flagged listings →
                </Link>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Row 1: 4 Bento KPI Cards */}
      {!list ? (
        <State request={state} />
      ) : (
        <>
          <section aria-label="The market picture">
            <div className="bento-kpi-grid">
              <article className="bento-kpi-card hero-accent">
                <div className="bento-kpi-top">
                  <span className="bento-kpi-icon" aria-hidden="true">
                    <Activity size={17} />
                  </span>
                  <Link
                    href={href('/stocks', { universe: cohort, view: 'Risk' })}
                    className="bento-kpi-jump"
                    aria-label="Open Expected Swings in Screener"
                  >
                    <ArrowUpRight size={16} />
                  </Link>
                </div>
                <div className="bento-kpi-mid">
                  <span className="bento-kpi-value">
                    {moves === null ? '—' : `±${percent(moves * 100)}`}
                  </span>
                  <span style={{ fontSize: 14, fontWeight: 600 }}>per day</span>
                </div>
                <div className="bento-kpi-foot">
                  <span>
                    {count(calmCount)} Calm · {count(normalCount)} Normal · {count(turbCount)} Turbulent
                  </span>
                  <div className="bento-seg-bar" aria-hidden="true">
                    <span style={{ flex: calmCount || 1, background: 'currentColor' }} />
                    <span style={{ flex: normalCount || 1, background: 'currentColor', opacity: 0.45 }} />
                    <span style={{ flex: turbCount || 1, background: 'currentColor', opacity: 0.2 }} />
                  </div>
                </div>
              </article>

              <article className="bento-kpi-card">
                <div className="bento-kpi-top">
                  <span className="bento-kpi-icon" aria-hidden="true">
                    <TrendingDown size={17} />
                  </span>
                  <Link
                    href={href('/stocks', { universe: cohort, floorBand: 'tail' })}
                    className="bento-kpi-jump"
                    aria-label="Open Bad-Case Floor in Screener"
                  >
                    <ArrowUpRight size={16} />
                  </Link>
                </div>
                <div className="bento-kpi-mid">
                  <span className="bento-kpi-value">{change(downside) ?? '—'}</span>
                  <InfoPopover term="raw_return_floor" />
                </div>
                <div className="bento-kpi-foot">
                  <strong style={{ color: 'var(--text-primary)', fontSize: 12.5 }}>
                    Median 1-Month Downside Estimate
                  </strong>
                  <span>
                    {count(severeFloorCount)} stocks worse than −15%
                    {valid(coverage) ? ` · ${percent(coverage * 100)} historical coverage` : ''}
                  </span>
                </div>
              </article>

              <article className="bento-kpi-card">
                <div className="bento-kpi-top">
                  <span className="bento-kpi-icon" aria-hidden="true">
                    <Layers size={17} />
                  </span>
                  <Link
                    href={href('/stocks', { universe: cohort, cost: '0', view: 'Risk' })}
                    className="bento-kpi-jump"
                    aria-label="Open Trading Cost Risk in Screener"
                  >
                    <ArrowUpRight size={16} />
                  </Link>
                </div>
                <div className="bento-kpi-mid">
                  <span className="bento-kpi-value">
                    {list.length ? percent((lowCostCount / list.length) * 100) : '—'}
                  </span>
                  <InfoPopover term="liquidity_probability" />
                </div>
                <div className="bento-kpi-foot">
                  <strong style={{ color: 'var(--positive)', fontSize: 12.5 }}>
                    {count(lowCostCount)} of {count(list.length)} stocks are low cost
                  </strong>
                  <span>
                    {count(midCostCount)} Medium · {count(highCostCount)} High cost risk
                  </span>
                </div>
              </article>

              <article className="bento-kpi-card">
                <div className="bento-kpi-top">
                  <span className="bento-kpi-icon" aria-hidden="true">
                    <ShieldAlert size={17} />
                  </span>
                  <Link
                    href={href('/stocks', { universe: cohort, preset: 'volume', view: 'Activity' })}
                    className="bento-kpi-jump"
                    aria-label="Open Delivery Breakout Watch in Screener"
                  >
                    <ArrowUpRight size={16} />
                  </Link>
                </div>
                <div className="bento-kpi-mid">
                  <span className="bento-kpi-value">{count(watchBreakout.length)}</span>
                  <span className="bento-pill warn">Flagged</span>
                  <InfoPopover term="settlement_delivery_probability" />
                </div>
                <div className="bento-kpi-foot">
                  <strong style={{ color: 'var(--text-primary)', fontSize: 12.5 }}>
                    Delivery Breakout Watch
                  </strong>
                  <span>High trading volume with low expected delivery</span>
                </div>
              </article>
            </div>
          </section>

          {/* Row 2: My Stocks Horizontal Portfolio Strip */}
          <section className="bento-card-compact" aria-label="My Stocks strip">
            <div className="line" style={{ marginBottom: 14, flexWrap: 'wrap', gap: 10 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
                <h2 style={{ fontSize: 17, fontWeight: 600 }}>
                  {watchRows.length > 0 ? 'My Stocks' : 'Top-Ranked & Calmer Leaders'}
                </h2>
                {watchRows.length === 0 && calm.length > 0 && (
                  <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
                    {calm.slice(0, 5).map((r) => (
                      <button
                        key={r.symbol}
                        type="button"
                        className="bento-pill neu"
                        style={{ border: '1px solid var(--border-control)', cursor: 'pointer', minHeight: 26 }}
                        onClick={() => toggleWatch(r.symbol)}
                      >
                        <Plus size={11} /> {r.symbol}
                      </button>
                    ))}
                  </div>
                )}
              </div>
              <Link href="/watchlist" style={{ fontSize: 13 }}>
                Open workspace →
              </Link>
            </div>
            <div className="bento-strip-grid">
              {stripRows.map((r) => {
                const isActive = featuredRow?.symbol === r.symbol
                return (
                  <button
                    key={r.symbol}
                    type="button"
                    className={`bento-stock-mini${isActive ? ' active' : ''}`}
                    onClick={() => {
                      setActiveSymbol(r.symbol)
                      setHeroMode('chart')
                    }}
                  >
                    <div className="bento-stock-mini-head">
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0 }}>
                        <span className="bento-monogram" style={tickerStyle(r.symbol)}>
                          {r.symbol.slice(0, 2)}
                        </span>
                        <div style={{ textAlign: 'left', minWidth: 0 }}>
                          <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
                            <strong style={{ fontSize: 14, color: 'var(--text-primary)' }}>
                              {r.symbol}
                            </strong>
                            {isActive && (
                              <span
                                style={{
                                  fontSize: 9.5,
                                  fontWeight: 700,
                                  padding: '1px 6px',
                                  borderRadius: 9999,
                                  background: 'var(--brand-indigo)',
                                  color: '#ffffff',
                                }}
                              >
                                Viewing
                              </span>
                            )}
                          </div>
                          <span
                            style={{
                              fontSize: 11,
                              color: 'var(--text-muted)',
                              display: 'block',
                              overflow: 'hidden',
                              textOverflow: 'ellipsis',
                              whiteSpace: 'nowrap',
                              maxWidth: 90,
                            }}
                          >
                            {r.name ? cleanName(r.name) : r.symbol}
                          </span>
                        </div>
                      </div>
                      <Sparkline series={sparklines[r.symbol]} width={64} height={26} />
                    </div>
                    <div className="bento-stock-mini-row">
                      <span>Close</span>
                      <strong>{priceInr(r.close)}</strong>
                    </div>
                    <div className="bento-stock-mini-row">
                      <span>1-Month / Bad-case</span>
                      <span style={{ display: 'inline-flex', gap: 6, fontWeight: 600 }}>
                        <span style={{ color: (r.ret_21d ?? 0) >= 0 ? 'var(--positive)' : 'var(--danger)' }}>
                          {change(r.ret_21d) ?? '—'}
                        </span>
                        <span style={{ color: 'var(--danger)' }}>{change(r.raw_return_floor) ?? '—'}</span>
                      </span>
                    </div>
                  </button>
                )
              })}
            </div>
          </section>

          {/* Row 3: Asymmetric 2-Column Bento Workspace */}
          <section className="bento-home-split" aria-label="Featured chart and market alerts">
            <div className="bento-card">
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 10, marginBottom: 14, flexWrap: 'wrap' }}>
                <div className="bento-seg-pill" role="tablist" aria-label="Workspace visual mode">
                  <button
                    type="button"
                    role="tab"
                    aria-selected={heroMode === 'chart'}
                    className={heroMode === 'chart' ? 'active' : ''}
                    onClick={() => setHeroMode('chart')}
                  >
                    Selected Stock Chart
                  </button>
                  <button
                    type="button"
                    role="tab"
                    aria-selected={heroMode === 'map'}
                    className={heroMode === 'map' ? 'active' : ''}
                    onClick={() => setHeroMode('map')}
                  >
                    NSE Risk–Return Map
                  </button>
                </div>
                {featuredRow && heroMode === 'chart' && (
                  <Link href={stockPath(featuredRow.symbol)} style={{ fontSize: 12.5 }}>
                    Open Full Stock View →
                  </Link>
                )}
              </div>
              {heroMode === 'chart' && featuredRow ? (
                <HeroPriceChart row={featuredRow} />
              ) : (
                <div className="bento-embedded-map">
                  <MarketMap rows={list} />
                </div>
              )}
            </div>

            <div className="bento-home-side">
              {/* Top Card: Non-redundant Market Movers & Alerts Accordion */}
              <article className="bento-card-compact">
                <div className="line" style={{ marginBottom: 10 }}>
                  <div>
                    <h2 style={{ fontSize: 16, fontWeight: 600 }}>Market Movers &amp; Alerts</h2>
                    <span style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                      Notable stocks outside My Stocks
                    </span>
                  </div>
                  <Link
                    href={href('/stocks', { universe: cohort, preset: 'volume', view: 'Activity' })}
                    className="bento-kpi-jump"
                    style={{ width: 32, height: 32 }}
                    aria-label="Open Breakout Watch in Screener"
                  >
                    <ArrowUpRight size={15} />
                  </Link>
                </div>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 4 }}>
                  {moverCandidates.map((r) => {
                    const isOpen = currentExpanded === r.symbol
                    return (
                      <div key={r.symbol} className="bento-acc-row">
                        <button
                          type="button"
                          className="bento-acc-trigger"
                          aria-expanded={isOpen}
                          onClick={() => setExpandedAlert(isOpen ? null : r.symbol)}
                        >
                          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
                            <span className="bento-monogram" style={{ width: 28, height: 28, fontSize: 10 }}>
                              {r.symbol.slice(0, 3)}
                            </span>
                            <div>
                              <strong style={{ fontSize: 13.5, color: 'var(--text-primary)' }}>{r.symbol}</strong>
                              <span style={{ fontSize: 11.5, color: 'var(--text-muted)', marginLeft: 6 }}>
                                {priceInr(r.close)}
                              </span>
                            </div>
                          </div>
                          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                            <span className={`bento-pill ${r.breakout_watch ? 'warn' : 'pos'}`}>
                              {r.breakout_watch ? 'Volume Spike' : change(r.ret_21d) ?? '—'}
                            </span>
                            {isOpen ? <ChevronUp size={15} /> : <ChevronDown size={15} />}
                          </div>
                        </button>
                        {isOpen && (
                          <div className="bento-acc-well">
                            <div className="bento-acc-kv">
                              <span style={{ color: 'var(--text-secondary)' }}>Expected swings</span>
                              <strong>
                                {valid(r.daily_rms_return) ? `±${(r.daily_rms_return * 100).toFixed(2)}% per day` : '—'}
                              </strong>
                            </div>
                            <div className="bento-acc-kv">
                              <span style={{ color: 'var(--text-secondary)' }}>1-Month bad-case</span>
                              <strong style={{ color: 'var(--danger)' }}>
                                {change(r.raw_return_floor) ?? '—'}
                              </strong>
                            </div>
                            <div className="bento-acc-kv">
                              <span style={{ color: 'var(--text-secondary)' }}>Trading cost risk</span>
                              <strong>
                                {valid(r.liquidity_probability)
                                  ? `${(r.liquidity_probability * 100).toFixed(1)}%`
                                  : '—'}
                              </strong>
                            </div>
                            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 4 }}>
                              <Link href={stockPath(r.symbol)} style={{ fontSize: 12.5, fontWeight: 600 }}>
                                Open Stock View ↗
                              </Link>
                              <button
                                type="button"
                                className="bento-pill neu"
                                style={{ border: '1px solid var(--border-control)', cursor: 'pointer', minHeight: 26 }}
                                onClick={() => toggleWatch(r.symbol)}
                              >
                                <Plus size={11} /> Watch
                              </button>
                            </div>
                          </div>
                        )}
                      </div>
                    )
                  })}
                </div>
                <Link
                  href={href('/stocks', { universe: cohort })}
                  style={{
                    marginTop: 12,
                    height: 40,
                    width: '100%',
                    borderRadius: 9999,
                    border: '1px solid var(--border-control)',
                    display: 'inline-flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    fontSize: 13,
                    fontWeight: 600,
                    color: 'var(--text-primary)',
                  }}
                >
                  Browse All {count(list.length)} Stocks →
                </Link>
              </article>

              {/* Bottom Card: Dark Obsidian Quick Compare */}
              <article className="bento-obsidian-card">
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                  <span style={{ fontSize: 14, fontWeight: 600, display: 'inline-flex', alignItems: 'center', gap: 6 }}>
                    <Sparkles size={14} /> Quick Compare
                  </span>
                  <button
                    type="button"
                    aria-label="Swap comparison stocks"
                    onClick={() => {
                      setCompareA(slotB)
                      setCompareB(slotA)
                    }}
                    style={{
                      width: 28,
                      height: 28,
                      minHeight: 28,
                      padding: 0,
                      borderRadius: 9999,
                      background: 'rgba(255,255,255,0.12)',
                      border: 'none',
                      color: '#ffffff',
                      display: 'inline-flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      cursor: 'pointer',
                    }}
                  >
                    <ArrowUpDown size={13} />
                  </button>
                </div>
                <div className="bento-obsidian-slot">
                  <select aria-label="Compare Stock A" value={slotA} onChange={(e) => setCompareA(e.target.value)}>
                    {list.map((r) => (
                      <option key={r.symbol} value={r.symbol}>
                        {r.symbol}
                      </option>
                    ))}
                  </select>
                  <span style={{ fontSize: 11.5, color: '#e5e7eb', fontVariantNumeric: 'tabular-nums' }}>
                    {rowA && valid(rowA.daily_rms_return) ? `Swing ±${(rowA.daily_rms_return * 100).toFixed(2)}%` : '—'} ·{' '}
                    {rowA ? `Floor ${change(rowA.raw_return_floor) ?? '—'}` : '—'}
                  </span>
                </div>
                <div className="bento-obsidian-slot">
                  <select aria-label="Compare Stock B" value={slotB} onChange={(e) => setCompareB(e.target.value)}>
                    {list.map((r) => (
                      <option key={r.symbol} value={r.symbol}>
                        {r.symbol}
                      </option>
                    ))}
                  </select>
                  <span style={{ fontSize: 11.5, color: '#e5e7eb', fontVariantNumeric: 'tabular-nums' }}>
                    {rowB && valid(rowB.daily_rms_return) ? `Swing ±${(rowB.daily_rms_return * 100).toFixed(2)}%` : '—'} ·{' '}
                    {rowB ? `Floor ${change(rowB.raw_return_floor) ?? '—'}` : '—'}
                  </span>
                </div>
                {rowA && rowB && valid(rowA.daily_rms_return) && valid(rowB.daily_rms_return) && (
                  <div style={{ fontSize: 11.5, color: '#d1d5db', textAlign: 'center' }}>
                    Difference in daily swings:{' '}
                    <strong>
                      {Math.abs((rowA.daily_rms_return - rowB.daily_rms_return) * 100).toFixed(2)} percentage points
                    </strong>
                  </div>
                )}
                <Link
                  href={href('/compare', { universe: cohort, symbols: [slotA, slotB].filter(Boolean).join(',') })}
                  className="bento-white-cta"
                >
                  Open Side-by-Side Compare →
                </Link>
              </article>
            </div>
          </section>

          {/* Row 4: Wide Hero Macro + Lollipop Glow Pillar Chart (65%) & Overlapping Bubbles (35%) */}
          <section className="bento-home-split" aria-label="Macro pulse and regime analytics">
            <article className="bento-card" style={{ display: 'flex', flexDirection: 'column', gap: 18 }}>
              <div className="line">
                <div>
                  <h2 style={{ fontSize: 19, fontWeight: 700, letterSpacing: '-0.02em' }}>
                    Market Pulse &amp; Swing Distribution
                  </h2>
                  <p style={{ margin: '2px 0 0', fontSize: 12.5, color: 'var(--text-muted)' }}>
                    End-of-day regime across {count(scoredRegimeCount)} scored listings
                  </p>
                </div>
                <Link
                  href="/trends"
                  style={{
                    height: 34,
                    padding: '0 14px',
                    borderRadius: 9999,
                    border: '1px solid var(--border-control)',
                    display: 'inline-flex',
                    alignItems: 'center',
                    fontSize: 12.5,
                    fontWeight: 600,
                    color: 'var(--text-primary)',
                  }}
                >
                  Explore Trends ↗
                </Link>
              </div>

              <div className="bento-tiles-3">
                <div className="bento-tile" style={{ background: '#f4f94e', color: '#111317' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 12, fontWeight: 600 }}>
                    <span>NIFTY 50 Index</span>
                    <span className="bento-pill" style={{ background: '#111317', color: '#ffffff' }}>
                      {macro?.nifty50_ret_21d != null ? `1-Month ${change(macro.nifty50_ret_21d)}` : 'Close'}
                    </span>
                  </div>
                  <div className="bento-tile-val">
                    {macro?.nifty_close != null
                      ? macro.nifty_close.toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
                      : '—'}
                  </div>
                </div>

                <div className="bento-tile" style={{ background: '#555962', color: '#ffffff' }}>
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 12, fontWeight: 600 }}>
                    <span>India Volatility Index</span>
                    <span className="bento-pill" style={{ background: '#ffffff', color: '#111317' }}>
                      {vixRegime}
                    </span>
                  </div>
                  <div className="bento-tile-val">
                    {vix != null ? fixed(vix, 2) : '—'}
                    {macro?.india_vix_change_5d != null && (
                      <span style={{ fontSize: 11.5, fontWeight: 500, opacity: 0.85, marginLeft: 8 }}>
                        {macro.india_vix_change_5d >= 0 ? '+' : '−'}
                        {fixed(Math.abs(macro.india_vix_change_5d), 2)} (5-Day)
                      </span>
                    )}
                  </div>
                </div>

                <div className="bento-tile soft">
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 12, fontWeight: 600 }}>
                    <span>Market Breadth (All NSE)</span>
                    <span className={`bento-pill ${breadth != null && breadth >= 0.5 ? 'pos' : 'neg'}`}>
                      {breadth == null ? '—' : breadth >= 0.5 ? 'Firm' : 'Weak'}
                    </span>
                  </div>
                  <div className="bento-tile-val">{breadth != null ? percent(breadth * 100) : '—'}</div>
                  {breadth != null && (
                    <span style={{ fontSize: 11.5, color: 'var(--text-muted)' }}>
                      {Math.round(breadth * 100)}% advancing · {100 - Math.round(breadth * 100)}% declining
                    </span>
                  )}
                </div>
              </div>

              <div
                style={{
                  display: 'grid',
                  gridTemplateColumns: '185px minmax(0, 1fr)',
                  gap: 20,
                  alignItems: 'end',
                }}
              >
                <div style={{ display: 'flex', flexDirection: 'column', gap: 6, paddingBottom: 8 }}>
                  <span style={{ fontSize: 12, fontWeight: 600, color: 'var(--text-muted)' }}>
                    Expected Daily Move
                  </span>
                  <strong style={{ fontSize: 36, fontWeight: 700, letterSpacing: '-0.03em', lineHeight: 1.05 }}>
                    {moves === null ? '—' : `±${percent(moves * 100)}`}
                  </strong>
                  <span style={{ fontSize: 12, color: 'var(--text-secondary)', lineHeight: 1.4 }}>
                    Median expected daily swing across {count(scoredRegimeCount)} listings. Mode bucket: 1.5%
                  </span>
                </div>
                <LollipopGlowChart bins={moveBins} defaultActive="1.5%" height={205} />
              </div>
            </article>

            <article className="bento-card" style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
              <div className="line">
                <h2 style={{ fontSize: 17, fontWeight: 600 }}>Swing Regimes</h2>
                <span className="bento-pill neu">{count(scoredRegimeCount)} scored</span>
              </div>
              <OverlappingBubbles
                items={[
                  {
                    label: 'Normal',
                    value: normalCount,
                    displayValue: count(normalCount),
                    pct: normPct,
                    color: '#ddfb39',
                  },
                  {
                    label: 'Calm',
                    value: calmCount,
                    displayValue: count(calmCount),
                    pct: calmPct,
                    color: '#9ab8ff',
                  },
                  {
                    label: 'Turbulent',
                    value: turbCount,
                    displayValue: count(turbCount),
                    pct: turbPct,
                    color: '#eceef3',
                  },
                ]}
              />
            </article>
          </section>

          {/* Row 5: 4-Card Curated Highlights Strip (replaces bloated 8-row screener table on Home) */}
          <section aria-label="Curated highlights">
            <div className="line" style={{ marginBottom: 12 }}>
              <h2 style={{ fontSize: 17, fontWeight: 600 }}>Curated Screener Highlights</h2>
              <Link href={href('/stocks', { universe: cohort })} style={{ fontSize: 13 }}>
                Open full Screener →
              </Link>
            </div>
            <div className="bento-kpi-grid">
              {[
                {
                  title: 'Top-Ranked & Calmer',
                  sub: `${count(calm.length)} matching`,
                  to: href('/stocks', params('calmer')),
                  items: calm.slice(0, 3).map((r) => ({
                    symbol: r.symbol,
                    metric: `Rank #${r.rank}`,
                  })),
                },
                {
                  title: 'Volume Breakout Watch',
                  sub: `${count(watchBreakout.length)} flagged`,
                  to: href('/stocks', params('volume')),
                  items: watchBreakout.slice(0, 3).map((r) => ({
                    symbol: r.symbol,
                    metric: valid(r.volume_ratio) ? `${fixed(r.volume_ratio, 1)}× vol` : '—',
                  })),
                },
                {
                  title: 'Biggest Rank Climbers',
                  sub: '21-Day gainers',
                  to: href('/trends', { universe: cohort }),
                  items: climbers.map((m) => ({
                    symbol: m.symbol,
                    metric: `+${Math.round(m.value)} spots`,
                  })),
                },
                {
                  title: 'Volatility Heating Up',
                  sub: 'Swings rising',
                  to: href('/trends', { universe: cohort }),
                  items: heating.map((m) => ({
                    symbol: m.symbol,
                    metric: `+${(m.value * 100).toFixed(1)}%`,
                  })),
                },
              ].map((card) => (
                <article key={card.title} className="bento-card-compact" style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
                  <div className="line">
                    <strong style={{ fontSize: 14 }}>{card.title}</strong>
                    <span className="bento-pill neu">{card.sub}</span>
                  </div>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
                    {card.items.map((it) => (
                      <Link
                        key={it.symbol}
                        href={stockPath(it.symbol)}
                        style={{
                          display: 'flex',
                          justifyContent: 'space-between',
                          fontSize: 13,
                          color: 'var(--text-primary)',
                        }}
                      >
                        <strong>{it.symbol}</strong>
                        <span style={{ color: 'var(--text-secondary)', fontVariantNumeric: 'tabular-nums' }}>
                          {it.metric}
                        </span>
                      </Link>
                    ))}
                  </div>
                  <Link href={card.to} style={{ marginTop: 'auto', fontSize: 12.5, fontWeight: 600 }}>
                    View in Screener →
                  </Link>
                </article>
              ))}
            </div>
          </section>

          {/* Sleek Single-Row Bento Trust Banner (replaces legacy Has it worked before? 3-card block) */}
          <section
            className="bento-card-compact"
            style={{
              display: 'flex',
              flexWrap: 'wrap',
              alignItems: 'center',
              justifyContent: 'space-between',
              gap: 14,
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
              <span className="bento-kpi-icon" aria-hidden="true">
                <Award size={18} />
              </span>
              <div>
                <strong style={{ fontSize: 14.5 }}>Model Track Record</strong>
                <div style={{ fontSize: 12.5, color: 'var(--text-secondary)' }}>
                  Verified across 7.95 lakh historical stock-sessions · Active forward test tracking 4 risk models
                </div>
              </div>
            </div>
            <Link
              href="/track-record"
              style={{
                height: 38,
                padding: '0 16px',
                borderRadius: 9999,
                background: 'var(--bg-obsidian)',
                color: '#ffffff',
                fontSize: 13,
                fontWeight: 600,
                display: 'inline-flex',
                alignItems: 'center',
              }}
            >
              View Full Track Record →
            </Link>
          </section>
        </>
      )}
    </div>
  )
}
