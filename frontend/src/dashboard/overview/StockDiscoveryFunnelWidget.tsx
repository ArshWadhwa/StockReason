import { useMemo, useState } from 'react'
import { ArrowRight, ArrowUpRight, SlidersHorizontal } from 'lucide-react'
import { Link } from '../ui'
import { count, rank, valid } from '../format'
import { href } from '../paths'
import { hideFund, missingRisk, type Row } from '../selectors'
import type { Cohort } from '../types'
import { WidgetHeading } from './WidgetHeading'

type Stage = {
  id: string
  label: string
  matches: Row[]
  color: string
  fill: string
  criteria: string
  to: string
}

function seededUnit(seed: number) {
  const x = Math.sin(seed * 12.9898 + 78.233) * 43758.5453
  return x - Math.floor(x)
}

export function StockDiscoveryFunnelWidget({
  cohort,
  rows,
  onSelectStock,
}: {
  cohort: Cohort
  rows: Row[]
  onSelectStock: (symbol: string) => void
}) {
  const [activeStage, setActiveStage] = useState<string>('risk_pass')
  const [minRankPct, setMinRankPct] = useState<number>(80)
  const [maxVolPct, setMaxVolPct] = useState<number>(50)
  const [maxLiqPct, setMaxLiqPct] = useState<number>(30)
  const [hideFunds, setHideFunds] = useState<boolean>(true)
  const [filterOpen, setFilterOpen] = useState<boolean>(false)

  const stages: Stage[] = useMemo(() => {
    const s1 = rows
    const s2 = hideFunds ? s1.filter((r) => !hideFund(r)) : s1
    const s3 = s2.filter((r) => !r.volatility_warning && !missingRisk(r) && !r.missing_lookback)
    const s4 = s3.filter((r) => valid(r.percentile) && r.percentile >= minRankPct)
    const s5 = s4
      .filter(
        (r) =>
          valid(r.volatility_percentile) &&
          r.volatility_percentile <= maxVolPct &&
          valid(r.liquidity_probability) &&
          r.liquidity_probability * 100 <= maxLiqPct,
      )
      .sort((a, b) => a.rank - b.rank)

    return [
      {
        id: 'ranked',
        label: 'Ranked universe',
        matches: s1,
        color: '#2563eb',
        fill: 'rgba(37, 99, 235, 0.16)',
        criteria: `All listings in ${cohort === 'liquid' ? 'Liquid 400' : 'All scored stocks'}.`,
        to: href('/stocks', { universe: cohort, funds: 'show' }),
      },
      {
        id: 'equities',
        label: hideFunds ? 'Excl. funds/ETFs' : 'Incl. funds/ETFs',
        matches: s2,
        color: '#a855f7',
        fill: 'rgba(168, 85, 247, 0.16)',
        criteria: hideFunds ? 'Operating equities after hiding funds & liquid-debt ETFs.' : 'All listings retained.',
        to: href('/stocks', { universe: cohort, ...(hideFunds ? {} : { funds: 'show' }) }),
      },
      {
        id: 'eligible',
        label: 'Complete models',
        matches: s3,
        color: '#ec4899',
        fill: 'rgba(236, 72, 153, 0.16)',
        criteria: 'Unflagged listings with full lookback & all primary risk models.',
        to: href('/stocks', { universe: cohort, missing: 'hide' }),
      },
      {
        id: 'rank_pass',
        label: `Rank ≥ ${minRankPct}th`,
        matches: s4,
        color: '#f97316',
        fill: 'rgba(249, 115, 22, 0.16)',
        criteria: `Relative return rank at or above ${minRankPct}th percentile.`,
        to: href('/stocks', { universe: cohort, ...(minRankPct >= 80 ? { preset: 'top' } : {}) }),
      },
      {
        id: 'risk_pass',
        label: `Vol ≤ ${maxVolPct} · Liq ≤ ${maxLiqPct}%`,
        matches: s5,
        color: '#10b981',
        fill: 'rgba(16, 185, 129, 0.18)',
        criteria: `Rank ≥ ${minRankPct}th, volatility ≤ ${maxVolPct}th, liquidity impact ≤ ${maxLiqPct}%.`,
        to: href('/stocks', { universe: cohort, preset: 'calmer' }),
      },
    ]
  }, [rows, cohort, minRankPct, maxVolPct, maxLiqPct, hideFunds])

  const maxCount = Math.max(1, stages[0]?.matches.length ?? 1)
  const selected = stages.find((s) => s.id === activeStage) ?? stages[stages.length - 1]

  const svgW = 720
  const svgH = 92
  const midY = svgH / 2
  const maxHalfH = 40
  const colW = (svgW - 32) / stages.length
  const startX = 20
  const halfHeightFor = (c: number) => (c === 0 ? 3 : Math.max(5, (c / maxCount) * maxHalfH))

  return (
    <article className="sr-card sr-card-neutral" aria-label="Stock Discovery Funnel">
      <WidgetHeading
        line1="STOCK DISCOVERY"
        line2="FUNNEL"
        right={
          <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <div className="sr-popover-wrap">
              <button
                type="button"
                className="sr-icon-btn"
                onClick={() => setFilterOpen((v) => !v)}
                aria-expanded={filterOpen}
                aria-label="Funnel threshold settings"
                title="Funnel thresholds"
              >
                <SlidersHorizontal size={14} />
              </button>
              {filterOpen && (
                <div className="sr-popover-panel" role="dialog" aria-label="Screening thresholds">
                  <strong>Screening thresholds</strong>
                  <div>
                    <small style={{ color: 'var(--text-muted)', display: 'block', marginBottom: 4 }}>Min rank</small>
                    <div className="sr-seg-bar" style={{ flexWrap: 'wrap' }}>
                      {[0, 50, 70, 80, 90].map((v) => (
                        <button key={v} type="button" className={minRankPct === v ? 'active' : ''} onClick={() => setMinRankPct(v)}>
                          {v}th
                        </button>
                      ))}
                    </div>
                  </div>
                  <div>
                    <small style={{ color: 'var(--text-muted)', display: 'block', marginBottom: 4 }}>Max volatility pct</small>
                    <div className="sr-seg-bar">
                      {[100, 75, 50, 25].map((v) => (
                        <button key={v} type="button" className={maxVolPct === v ? 'active' : ''} onClick={() => setMaxVolPct(v)}>
                          {v}th
                        </button>
                      ))}
                    </div>
                  </div>
                  <div>
                    <small style={{ color: 'var(--text-muted)', display: 'block', marginBottom: 4 }}>Max liquidity prob</small>
                    <div className="sr-seg-bar">
                      {[100, 60, 30, 15].map((v) => (
                        <button key={v} type="button" className={maxLiqPct === v ? 'active' : ''} onClick={() => setMaxLiqPct(v)}>
                          {v}%
                        </button>
                      ))}
                    </div>
                  </div>
                  <label style={{ display: 'flex', alignItems: 'center', gap: 8, cursor: 'pointer' }}>
                    <input type="checkbox" checked={hideFunds} onChange={(e) => setHideFunds(e.target.checked)} />
                    <span>Hide funds &amp; ETFs</span>
                  </label>
                </div>
              )}
            </div>
            <Link href={selected.to} className="sr-icon-btn" aria-label="Open stage in Screener">
              <ArrowUpRight size={15} />
            </Link>
          </div>
        }
      />

      <div className="sr-funnel-stages">
        {stages.map((st, idx) => {
          const univShare = maxCount > 0 ? ((st.matches.length / maxCount) * 100).toFixed(0) : '0'
          const priorCount = idx > 0 ? stages[idx - 1].matches.length : maxCount
          const priorShare = priorCount > 0 ? ((st.matches.length / priorCount) * 100).toFixed(0) : '0'
          const isSel = st.id === selected.id
          return (
            <button
              key={st.id}
              type="button"
              className={`sr-funnel-stage-btn${isSel ? ' active' : ''}`}
              onClick={() => setActiveStage(st.id)}
              aria-pressed={isSel}
              title={
                idx === 0
                  ? `${count(st.matches.length)} listings (100% of ranked universe)`
                  : `${count(st.matches.length)} listings (${univShare}% of ranked universe · ${priorShare}% of prior stage)`
              }
            >
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5, fontSize: 11, fontWeight: 600, color: 'var(--text-muted)' }}>
                <i className="sr-dot" style={{ background: st.color }} />
                {st.label}
              </span>
              <div style={{ display: 'flex', alignItems: 'baseline', gap: 6 }}>
                <strong className="sr-sec-num">{count(st.matches.length)}</strong>
                <span className="sr-tabular" style={{ fontSize: 11, color: 'var(--text-muted)', fontWeight: 600 }}>
                  {idx === 0 ? '100% univ.' : `${univShare}% univ.`}
                </span>
              </div>
            </button>
          )
        })}
      </div>

      <div role="img" aria-label="Proportional screening funnel">
        <svg viewBox={`0 0 ${svgW} ${svgH}`} preserveAspectRatio="none" style={{ width: '100%', height: 92, display: 'block' }}>
          <ellipse cx={startX} cy={midY} rx={10} ry={halfHeightFor(stages[0].matches.length)} fill={stages[0].color} />
          {stages.map((st, idx) => {
            const x0 = startX + idx * colW
            const x1 = x0 + colW
            const h0 = halfHeightFor(st.matches.length)
            const nextCount = idx < stages.length - 1 ? stages[idx + 1].matches.length : Math.max(1, st.matches.length * 0.72)
            const h1 = halfHeightFor(nextCount)
            const pts = `${x0},${midY - h0} ${x1},${midY - h1} ${x1},${midY + h1} ${x0},${midY + h0}`

            const dotCount = st.matches.length === 0 ? 0 : Math.max(6, Math.round((st.matches.length / maxCount) * 26))
            const dots = Array.from({ length: dotCount }, (_, dIdx) => {
              const t = 0.1 + 0.8 * seededUnit(idx * 100 + dIdx + 1)
              const x = x0 + t * colW
              const localH = (h0 * (1 - t) + h1 * t) * 0.78
              const y = midY + (seededUnit(idx * 200 + dIdx + 7) * 2 - 1) * localH
              return { x, y }
            })

            return (
              <g key={st.id} onClick={() => setActiveStage(st.id)} style={{ cursor: 'pointer' }}>
                <polygon points={pts} fill={st.fill} style={{ transition: 'all 220ms ease' }} />
                {idx > 0 && <line x1={x0} y1={0} x2={x0} y2={svgH} stroke="var(--border-subtle)" strokeWidth={1} />}
                {dots.map((d, dIdx) => (
                  <circle key={dIdx} cx={d.x} cy={d.y} r={2.2} fill={st.color} opacity={0.85} />
                ))}
              </g>
            )
          })}
        </svg>
      </div>

      <div className="sr-foot-action">
        <span className="sr-foot-meta">
          <strong style={{ color: selected.color }}>{selected.label}:</strong> {selected.criteria} ·{' '}
          <span style={{ opacity: 0.78 }}>Research filter — not investment advice</span>
        </span>
        <div style={{ display: 'inline-flex', alignItems: 'center', gap: 10, flexWrap: 'wrap' }}>
          {selected.matches[0] && (
            <button
              type="button"
              className="sr-foot-link"
              onClick={() => onSelectStock(selected.matches[0].symbol)}
              title={`Inspect ${selected.matches[0].symbol} (original model rank ${rank(selected.matches[0].rank)}; higher-ranked listings may be excluded by stage filters or universe)`}
            >
              Top: {selected.matches[0].symbol} {rank(selected.matches[0].rank)} (orig.)
            </button>
          )}
          <Link href={selected.to} className="sr-foot-link">
            View {count(selected.matches.length)} matching stocks <ArrowRight size={12} />
          </Link>
        </div>
      </div>
    </article>
  )
}
