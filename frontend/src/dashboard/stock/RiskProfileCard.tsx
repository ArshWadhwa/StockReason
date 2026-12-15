import { useState } from 'react'
import type { Row } from '../selectors'
import type { Cohort } from '../types'
import { StockHeading } from './StockHeading'
import { computeRiskProfileAxes } from './stockMetrics'

export function RiskProfileCard({
  row,
  cohortRows,
  cohort,
  outside,
}: {
  row: Row
  cohortRows: Row[]
  cohort: Cohort
  outside: boolean
}) {
  const [activeIdx, setActiveIdx] = useState(0)
  const { axes, incomplete } = computeRiskProfileAxes(row, cohortRows)
  const selected = axes[activeIdx] ?? axes[0]

  const cx = 175
  const cy = 132
  const maxR = 88
  const levels = [0.25, 0.5, 0.75, 1]

  const pointAt = (idx: number, pctVal: number) => {
    const angle = (-90 + idx * 72) * (Math.PI / 180)
    const r = (pctVal / 100) * maxR
    return { x: cx + Math.cos(angle) * r, y: cy + Math.sin(angle) * r }
  }

  const labelPos = (idx: number) => {
    const angle = (-90 + idx * 72) * (Math.PI / 180)
    const r = maxR + 22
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

  return (
    <article className="st-card st-surf-mint st-span-4" aria-label="Risk Profile">
      <StockHeading
        line1="RISK"
        line2="PROFILE"
        right={
          <span style={{ fontSize: 11, fontWeight: 700, color: 'var(--card-muted)' }}>
            {outside || cohort === 'full' ? 'All scored pct' : 'Liquid 400 pct'}
          </span>
        }
      />

      <svg viewBox="0 0 350 264" style={{ width: '100%', height: 'auto', display: 'block' }} aria-label="5-axis risk profile radar">
        {/* Concentric pentagons */}
        {levels.map((lv) => {
          const pts = axes
            .map((_, i) => {
              const p = pointAt(i, lv * 100)
              return `${p.x.toFixed(1)},${p.y.toFixed(1)}`
            })
            .join(' ')
          return (
            <polygon
              key={lv}
              points={pts}
              fill="none"
              stroke="var(--card-line)"
              strokeWidth={lv === 1 ? '1.3' : '0.9'}
            />
          )
        })}

        {/* Axis spokes */}
        {axes.map((a, i) => {
          const outer = pointAt(i, 100)
          const lp = labelPos(i)
          const isSel = i === activeIdx
          return (
            <g key={a.id}>
              <line x1={cx} y1={cy} x2={outer.x} y2={outer.y} stroke="var(--card-line)" strokeWidth="1" />
              <text
                x={lp.x}
                y={lp.y}
                textAnchor={lp.anchor as 'start' | 'middle' | 'end'}
                dominantBaseline="central"
                fontSize="11"
                fontWeight={isSel ? '800' : '600'}
                fill={isSel ? 'var(--card-ink)' : 'var(--card-muted)'}
                style={{ cursor: 'pointer' }}
                onClick={() => setActiveIdx(i)}
              >
                {a.label}
              </text>
            </g>
          )
        })}

        {/* Cohort 50th percentile reference */}
        <polygon
          points={medianPoints.join(' ')}
          fill="none"
          stroke="var(--card-muted)"
          strokeDasharray="3 3"
          strokeWidth="1.2"
          opacity={0.75}
        />

        {/* Selected stock polygon */}
        {!incomplete && (
          <polygon
            points={polyPoints.join(' ')}
            fill="var(--card-ink)"
            fillOpacity={0.16}
            stroke="var(--card-ink)"
            strokeWidth="2"
            style={{ transition: 'all 260ms cubic-bezier(0.22, 1, 0.36, 1)' }}
          />
        )}

        {/* Interactive vertices */}
        {!incomplete &&
          axes.map((a, i) => {
            const pt = pointAt(i, a.pct!)
            const isSel = i === activeIdx
            return (
              <circle
                key={a.id}
                cx={pt.x}
                cy={pt.y}
                r={isSel ? 6 : 4.2}
                fill={isSel ? 'var(--card-ink)' : 'var(--st-surf-mint)'}
                stroke="var(--card-ink)"
                strokeWidth="2"
                style={{ cursor: 'pointer', transition: 'r 150ms ease' }}
                onMouseEnter={() => setActiveIdx(i)}
                onClick={() => setActiveIdx(i)}
              />
            )
          })}

        {incomplete && (
          <text x={cx} y={cy} textAnchor="middle" fontSize="12" fontWeight="700" fill="var(--card-muted)">
            Incomplete profile · axis withheld
          </text>
        )}
      </svg>

      {/* Selected Vertex Detail Strip */}
      <div style={{ borderTop: '1px solid var(--card-line)', paddingTop: 10 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', gap: 8 }}>
          <strong style={{ fontSize: 13.5, color: 'var(--card-ink)' }}>{selected.label}</strong>
          <span style={{ fontSize: 13, fontWeight: 700, color: 'var(--card-ink)' }}>
            {selected.pct !== null ? `${selected.pct.toFixed(1)}th pct · ` : ''}
            {selected.raw}
          </span>
        </div>
        <p className="st-subline" style={{ marginTop: 4 }}>
          {selected.desc}
        </p>
      </div>
    </article>
  )
}
