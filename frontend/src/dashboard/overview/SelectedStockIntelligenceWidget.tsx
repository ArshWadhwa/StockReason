import { useMemo, useState } from 'react'
import { ArrowUpRight } from 'lucide-react'
import { Link } from '../ui'
import { useData } from '../client'
import { State } from '../shared'
import { stockPath } from '../context'
import { change, cleanName, count, fixed, priceInr, rank, valid } from '../format'
import type { Prediction } from '../predictionTypes'
import type { Row } from '../selectors'
import type { Cohort, Stock } from '../types'
import { WidgetHeading } from './WidgetHeading'

function percentileOf(val: number | null | undefined, sortedAsc: number[]): number | null {
  if (!valid(val) || sortedAsc.length === 0) return null
  let idx = 0
  for (let i = 0; i < sortedAsc.length; i++) {
    if (sortedAsc[i] <= val) idx = i + 1
  }
  const raw = (idx / sortedAsc.length) * 100
  const capped = sortedAsc.length > 1 ? Math.min(99.9, raw) : raw
  return Number(capped.toFixed(1))
}

export type StockIntelligenceTab = 'profile' | 'activity' | 'models'

export function SelectedStockIntelligenceWidget({
  cohort,
  rows,
  row,
  tab,
  onChangeTab,
}: {
  cohort: Cohort
  rows: Row[]
  row: Row | null
  tab: StockIntelligenceTab
  onChangeTab: (tab: StockIntelligenceTab) => void
}) {
  const [activeAxisIdx, setActiveAxisIdx] = useState<number>(0)

  const detail = useData<Stock>(
    row && tab === 'activity' ? `/stocks/${encodeURIComponent(row.symbol)}?cohort=${cohort}` : '',
  )
  const predictions = useData<Prediction>(
    row && tab === 'models' ? `/stocks/${encodeURIComponent(row.symbol)}/predictions` : '',
  )

  const distributions = useMemo(() => {
    const eligible = rows.filter((r) => !r.volatility_warning)
    const floors = eligible.flatMap((r) => (valid(r.raw_return_floor) ? [r.raw_return_floor] : [])).sort((a, b) => a - b)
    const liqEase = eligible
      .flatMap((r) => (valid(r.liquidity_probability) ? [1 - r.liquidity_probability] : []))
      .sort((a, b) => a - b)
    const deliv = eligible
      .flatMap((r) => (valid(r.settlement_delivery_probability) ? [r.settlement_delivery_probability] : []))
      .sort((a, b) => a - b)
    return { floors, liqEase, deliv }
  }, [rows])

  if (!row) {
    return (
      <article id="overview-stock-profile" tabIndex={-1} className="sr-card sr-profile-card" aria-label="Selected Stock Profile">
        <WidgetHeading line1="SELECTED STOCK" line2="PROFILE" />
        <div className="sr-ed-subline">Select a stock from the explorer, panels, or watchlist to inspect its profile.</div>
      </article>
    )
  }

  const exactPct =
    !row.volatility_warning && valid(row.percentile)
      ? Number(Math.min(99.9, row.percentile).toFixed(1))
      : null
  const axes = [
    {
      label: 'Return rank',
      pct: exactPct,
      raw: row.volatility_warning ? 'Withheld' : `${fixed(exactPct, 1)}th percentile`,
      desc: '58-input relative return rank percentile within cohort (not expected return %).',
    },
    {
      label: 'Vol calmness',
      pct:
        row.volatility_warning || !valid(row.volatility_percentile)
          ? null
          : Number((100 - row.volatility_percentile).toFixed(1)),
      raw: valid(row.daily_rms_return) ? `±${(row.daily_rms_return * 100).toFixed(2)}% / day` : '—',
      desc: 'Inverted volatility percentile (100 = calmest expected daily RMS).',
    },
    {
      label: 'Downside res.',
      pct: row.volatility_warning ? null : percentileOf(row.raw_return_floor, distributions.floors),
      raw: change(row.raw_return_floor) ?? '—',
      desc: 'Percentile of 21-session 10th-percentile downside estimate.',
    },
    {
      label: 'Liquidity ease',
      pct:
        row.volatility_warning || !valid(row.liquidity_probability)
          ? null
          : percentileOf(1 - row.liquidity_probability, distributions.liqEase),
      raw: valid(row.liquidity_probability) ? `${(row.liquidity_probability * 100).toFixed(1)}% impact prob` : '—',
      desc: 'Inverted liquidity-impact probability percentile.',
    },
    {
      label: 'Delivery prob',
      pct: row.volatility_warning
        ? null
        : percentileOf(row.settlement_delivery_probability, distributions.deliv),
      raw: valid(row.settlement_delivery_probability)
        ? `${(row.settlement_delivery_probability * 100).toFixed(1)}% high-deliv`
        : '—',
      desc: 'Predicted probability of high settlement delivery share (descriptive).',
    },
  ]

  const incomplete = row.volatility_warning || axes.some((a) => a.pct === null)
  const selectedAxis = axes[activeAxisIdx] ?? axes[0]

  // Larger Radar SVG geometry
  const cx = 180
  const cy = 140
  const maxR = 96
  const levels = [0.25, 0.5, 0.75, 1]
  const pointAt = (idx: number, pctVal: number) => {
    const angle = (-90 + idx * 72) * (Math.PI / 180)
    const r = (pctVal / 100) * maxR
    return { x: cx + Math.cos(angle) * r, y: cy + Math.sin(angle) * r }
  }
  const labelPos = (idx: number) => {
    const angle = (-90 + idx * 72) * (Math.PI / 180)
    const r = maxR + 24
    return {
      x: cx + Math.cos(angle) * r,
      y: cy + Math.sin(angle) * r,
      anchor: Math.abs(Math.cos(angle)) < 0.2 ? 'middle' : Math.cos(angle) > 0 ? 'start' : 'end',
    }
  }
  const polyPoints = !incomplete
    ? axes.map((a, i) => {
        const pt = pointAt(i, a.pct!)
        return `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`
      })
    : []
  const medianPoints = axes.map((_, i) => {
    const pt = pointAt(i, 50)
    return `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`
  })

  // Activity dot matrix
  const prices = detail.value?.data.prices ?? []
  const dailyReturns: { date: string; ret: number }[] = []
  for (let i = Math.max(1, prices.length - 45); i < prices.length; i++) {
    const prev = prices[i - 1]?.close
    const cur = prices[i]?.close
    if (prev != null && cur != null && prev > 0) {
      dailyReturns.push({ date: prices[i].date, ret: (cur - prev) / prev })
    }
  }
  const blocks = [0, 1, 2].map((bIdx) => ({
    label: bIdx === 0 ? 'Earlier' : bIdx === 1 ? 'Mid' : 'Recent',
    slice: dailyReturns.slice(bIdx * 15, (bIdx + 1) * 15),
  }))

  const modEntries = predictions.value?.data.modules
  const overnightVol = modEntries?.volatility_yz

  return (
    <article id="overview-stock-profile" tabIndex={-1} className="sr-card sr-profile-card" aria-label="Selected Stock Profile">
      <WidgetHeading
        line1="SELECTED STOCK"
        line2="PROFILE"
        right={
          <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <div className="sr-seg-bar" role="tablist" aria-label="Selected stock view">
              {(['profile', 'activity', 'models'] as const).map((t) => (
                <button
                  key={t}
                  type="button"
                  role="tab"
                  aria-selected={tab === t}
                  className={tab === t ? 'active' : ''}
                  onClick={() => onChangeTab(t)}
                >
                  {t === 'profile' ? 'Profile' : t === 'activity' ? 'Activity' : 'Models'}
                </button>
              ))}
            </div>
            <Link
              href={stockPath(row.symbol) + '?universe=' + cohort}
              className="sr-icon-btn"
              aria-label={`Open ${row.symbol} terminal`}
            >
              <ArrowUpRight size={15} />
            </Link>
          </div>
        }
      />

      <div className="sr-profile-identity">
        <div>
          <div className="sr-profile-sym">{row.symbol}</div>
          <div className="sr-profile-meta">
            {row.name ? cleanName(row.name) : row.symbol} · {priceInr(row.close)}
          </div>
        </div>
        <div className="sr-sec-num" style={{ textAlign: 'right' }}>
          {row.volatility_warning ? 'Review' : `${rank(row.rank)}`}
          <div className="sr-profile-meta">
            {row.volatility_warning
              ? 'Percentiles withheld'
              : `of ${count(rows.length)} · ${exactPct ?? '—'}th pct (${cohort === 'liquid' ? 'Liquid 400' : 'All scored'})`}
          </div>
        </div>
      </div>

      {tab === 'profile' && (
        <>
          {incomplete ? (
            <div style={{ padding: '18px 0', borderTop: '1px solid var(--sr-line-profile)' }}>
              <strong>Incomplete percentile profile</strong>
              <p className="sr-ed-subline" style={{ marginTop: 4 }}>
                {row.volatility_warning
                  ? 'Split or corporate-action boundary under review; model percentiles are withheld.'
                  : 'One or more required risk estimates are unavailable for this listing.'}
              </p>
            </div>
          ) : (
            <svg viewBox="0 0 360 280" className="sr-radar-svg" role="img" aria-label={`${row.symbol} percentile radar`}>
              {levels.map((lv) => (
                <g key={lv}>
                  <polygon
                    points={axes
                      .map((_, i) => {
                        const pt = pointAt(i, lv * 100)
                        return `${pt.x.toFixed(1)},${pt.y.toFixed(1)}`
                      })
                      .join(' ')}
                    fill="none"
                    stroke="currentColor"
                    strokeOpacity={0.14}
                    strokeWidth={1}
                  />
                  <text
                    x={cx + 4}
                    y={cy - lv * maxR + 9}
                    fontSize="8.5"
                    fontWeight="600"
                    fill="currentColor"
                    opacity="0.52"
                  >
                    {lv === 1 ? '100th pct' : `${Math.round(lv * 100)}`}
                  </text>
                </g>
              ))}
              {axes.map((_, i) => {
                const outer = pointAt(i, 100)
                return (
                  <line
                    key={i}
                    x1={cx}
                    y1={cy}
                    x2={outer.x}
                    y2={outer.y}
                    stroke="currentColor"
                    strokeOpacity={0.12}
                    strokeWidth={1}
                  />
                )
              })}
              <polygon
                points={medianPoints.join(' ')}
                fill="none"
                stroke="currentColor"
                strokeOpacity={0.3}
                strokeDasharray="3 3"
                strokeWidth={1.1}
              />
              <polygon
                points={polyPoints.join(' ')}
                fill="#0e9f6e"
                fillOpacity={0.22}
                stroke="#0b6b4d"
                strokeWidth={2.2}
                style={{ transition: 'all 260ms ease' }}
              />
              {axes.map((a, i) => {
                const pt = pointAt(i, a.pct!)
                const isSel = activeAxisIdx === i
                return (
                  <circle
                    key={a.label}
                    cx={pt.x}
                    cy={pt.y}
                    r={isSel ? 5.5 : 3.8}
                    fill={isSel ? '#10201b' : '#0e9f6e'}
                    stroke="#ffffff"
                    strokeWidth={1.5}
                    style={{ cursor: 'pointer' }}
                    onClick={() => setActiveAxisIdx(i)}
                    onMouseEnter={() => setActiveAxisIdx(i)}
                  />
                )
              })}
              {axes.map((a, i) => {
                const pos = labelPos(i)
                const isSel = activeAxisIdx === i
                return (
                  <g
                    key={a.label}
                    style={{ cursor: 'pointer' }}
                    onClick={() => setActiveAxisIdx(i)}
                    onMouseEnter={() => setActiveAxisIdx(i)}
                  >
                    <text
                      x={pos.x}
                      y={pos.y - 4}
                      textAnchor={pos.anchor as 'start' | 'middle' | 'end'}
                      fill="currentColor"
                      opacity={isSel ? 1 : 0.72}
                      fontSize="10.5"
                      fontWeight="700"
                    >
                      {a.label}
                    </text>
                    <text
                      x={pos.x}
                      y={pos.y + 10}
                      textAnchor={pos.anchor as 'start' | 'middle' | 'end'}
                      fill="currentColor"
                      fontSize="11.5"
                      fontWeight="700"
                    >
                      {a.pct !== null ? `${fixed(a.pct, 1)}th` : '—'}
                    </text>
                  </g>
                )
              })}
            </svg>
          )}

          <div style={{ borderTop: '1px solid var(--sr-line-profile)', paddingTop: 10 }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5, fontWeight: 700 }}>
              <span>{selectedAxis.label}</span>
              <span className="sr-tabular">{selectedAxis.raw}</span>
            </div>
            <div className="sr-ed-subline" style={{ marginTop: 2 }}>{selectedAxis.desc}</div>
            <div
              role="list"
              aria-label="All 5 percentile dimensions"
              style={{
                display: 'grid',
                gridTemplateColumns: 'repeat(5, minmax(0, 1fr))',
                gap: 6,
                marginTop: 8,
              }}
            >
              {axes.map((a, i) => (
                <button
                  key={a.label}
                  type="button"
                  role="listitem"
                  onClick={() => setActiveAxisIdx(i)}
                  style={{
                    border: '1px solid var(--sr-line-profile)',
                    borderRadius: 8,
                    padding: '4px 6px',
                    background: activeAxisIdx === i ? 'rgba(14, 159, 110, 0.12)' : 'transparent',
                    textAlign: 'left',
                    cursor: 'pointer',
                    color: 'inherit',
                  }}
                  title={`${a.label}: ${a.raw} (${a.pct !== null ? `${fixed(a.pct, 1)}th pct` : 'Withheld'})`}
                >
                  <div style={{ fontSize: 10, opacity: 0.72, whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                    {a.label}
                  </div>
                  <div className="sr-tabular" style={{ fontSize: 11, fontWeight: 700 }}>
                    {a.pct !== null ? `${fixed(a.pct, 1)}th` : '—'}
                  </div>
                </button>
              ))}
            </div>
          </div>

          <div
            className="sr-rank-gradient-bar"
            role="img"
            aria-label={`Cross-sectional rank percentile: ${exactPct !== null ? `${fixed(exactPct, 1)}th` : 'Withheld'} on 0 to 100 scale`}
          >
            <span>0</span>
            <span>Cross-sectional rank scale</span>
            <span>100th</span>
            {exactPct !== null && (
              <span
                className="sr-rank-marker"
                style={{ left: `${Math.min(98.5, Math.max(1.5, exactPct))}%` }}
                title={`${fixed(exactPct, 1)}th percentile`}
              />
            )}
          </div>
        </>
      )}

      {tab === 'activity' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
          <div style={{ display: 'flex', gap: 14, fontSize: 12, color: 'var(--sr-muted-profile)' }}>
            <span>
              <i className="sr-dot" style={{ background: '#64748b' }} /> &lt; 0% close-to-close
            </span>
            <span>
              <i className="sr-dot" style={{ background: '#0e9f6e' }} /> ≥ 0% close-to-close
            </span>
          </div>
          {dailyReturns.length > 0 ? (
            <div className="sr-act-grid" role="img" aria-label="45-session adjusted daily return dot matrix">
              {blocks.map((blk) => (
                <div key={blk.label}>
                  <span style={{ fontSize: 11, fontWeight: 700, color: 'var(--sr-muted-profile)', textTransform: 'uppercase' }}>
                    {blk.label}
                  </span>
                  <div className="sr-act-dots">
                    {blk.slice.map((d) => {
                      const pos = d.ret >= 0
                      const mag = Math.min(1, Math.abs(d.ret) / 0.035)
                      return (
                        <span
                          key={d.date}
                          className="sr-act-dot"
                          style={{
                            background: pos ? '#0e9f6e' : '#64748b',
                            opacity: 0.35 + mag * 0.65,
                          }}
                          title={`${d.date}: ${(d.ret * 100).toFixed(2)}%`}
                        />
                      )
                    })}
                  </div>
                </div>
              ))}
            </div>
          ) : (
            detail.value
              ? <div className="sr-ed-subline">At least two verified closes are needed to calculate daily returns.</div>
              : <State request={detail} />
          )}
          {dailyReturns.length > 0 && (
            <div className="sr-ed-subline">
              Adjusted close-to-close daily returns over the last {dailyReturns.length} verified NSE sessions.
            </div>
          )}
        </div>
      )}

      {tab === 'models' && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          {!predictions.value && <State request={predictions} />}
          {[
            ['Expected daily RMS', valid(row.daily_rms_return) ? `±${(row.daily_rms_return * 100).toFixed(2)}%` : '—'],
            ['21-session downside (10th pct)', change(row.raw_return_floor) ?? '—'],
            ['Liquidity-impact probability', valid(row.liquidity_probability) ? `${(row.liquidity_probability * 100).toFixed(1)}%` : '—'],
            ['High delivery-share probability', valid(row.settlement_delivery_probability) ? `${(row.settlement_delivery_probability * 100).toFixed(1)}%` : '—'],
            ['Overnight swing volatility (21D)', overnightVol?.prediction != null ? `±${(overnightVol.prediction * 100).toFixed(2)}%/day` : 'Unavailable'],
          ].map(([k, v]) => (
            <div key={k} className="sr-delivery-row" style={{ cursor: 'default' }}>
              <span style={{ fontSize: 12.5 }}>{k}</span>
              <strong className="sr-tabular" style={{ fontSize: 13 }}>{v}</strong>
            </div>
          ))}
          <div className="sr-ed-subline" style={{ marginTop: 4 }}>
            Radar polygon area is descriptive and not an aggregate safety score.
          </div>
        </div>
      )}
    </article>
  )
}
