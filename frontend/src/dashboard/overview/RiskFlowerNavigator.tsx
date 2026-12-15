import { useState } from 'react'
import { ArrowUpRight } from 'lucide-react'
import { Link } from '../ui'
import { useData } from '../client'
import { WidgetHeading } from './WidgetHeading'

type EnginesPayload = {
  release_version?: string
  prospective_windows_matured?: number
  prospective_windows_required?: number
}

type DimensionDef = {
  id: string
  label: string
  countLabel: string
  angleDeg: number
  gradId: string
  c1: string
  c2: string
  engines: { name: string; status: string; metric?: string }[]
}

export function RiskFlowerNavigator() {
  const enginesInfo = useData<EnginesPayload>('/engines')
  const [activeId, setActiveId] = useState<string>('volatility')
  const [hoveredId, setHoveredId] = useState<string | null>(null)

  const matured = (enginesInfo.value as unknown as EnginesPayload | undefined)?.prospective_windows_matured ?? 0
  const required = (enginesInfo.value as unknown as EnginesPayload | undefined)?.prospective_windows_required ?? 6

  const dimensions: DimensionDef[] = [
    {
      id: 'volatility',
      label: 'Volatility',
      countLabel: '2 engines',
      angleDeg: -90,
      gradId: 'fl-vol',
      c1: '#86efac',
      c2: '#ecfdf5',
      engines: [
        { name: 'Overall Volatility (Yang–Zhang)', status: '21-session OHLC', metric: '77.29% hist. pairwise' },
        { name: 'Overnight Swing Volatility', status: '21-session overnight', metric: '66.75% hist. pairwise' },
      ],
    },
    {
      id: 'liquidity',
      label: 'Liquidity',
      countLabel: '1 engine',
      angleDeg: -18,
      gradId: 'fl-liq',
      c1: '#6ee7b7',
      c2: '#e6fff7',
      engines: [
        { name: 'Liquidity Risk', status: '21-session illiquidity prob.', metric: '0.886 hist. AUC' },
      ],
    },
    {
      id: 'delivery',
      label: 'Delivery',
      countLabel: '1 engine',
      angleDeg: 54,
      gradId: 'fl-del',
      c1: '#c4b5fd',
      c2: '#f5f3ff',
      engines: [
        { name: 'Settlement Delivery', status: '21-session delivery prob.', metric: '0.919 hist. AUC' },
      ],
    },
    {
      id: 'downside',
      label: 'Downside',
      countLabel: '1 engine',
      angleDeg: 126,
      gradId: 'fl-down',
      c1: '#fde047',
      c2: '#fefce8',
      engines: [
        { name: 'Downside Floor (10th pct)', status: '21-session quantile', metric: '88.7% hist. cov.' },
      ],
    },
    {
      id: 'ranking',
      label: 'Ranking',
      countLabel: '1 engine',
      angleDeg: 198,
      gradId: 'fl-rank',
      c1: '#93c5fd',
      c2: '#eff6ff',
      engines: [
        { name: 'Broad Return Ranking', status: '21-session cross-sectional', metric: '0.111 hist. IC' },
      ],
    },
  ]

  const activeDim = dimensions.find((d) => d.id === (hoveredId ?? activeId)) ?? dimensions[0]

  const cx = 150
  const cy = 126
  const petalPath = 'M 150 126 C 110 92, 98 28, 150 14 C 202 28, 190 92, 150 126 Z'

  return (
    <article id="risk-engines" className="sr-card sr-intel-card" aria-label="Analytical Domains">
      <WidgetHeading
        line1="ANALYTICAL"
        line2="DOMAINS"
        right={
          <Link href="/track-record" className="sr-icon-btn" aria-label="Open Track Record">
            <ArrowUpRight size={15} />
          </Link>
        }
      />

      <div className="sr-flower-stage">
        <svg viewBox="0 0 300 248" className="sr-flower-svg" role="tablist" aria-label="Five analytical domains">
          <defs>
            {dimensions.map((d) => (
              <radialGradient key={d.gradId} id={d.gradId} cx="50%" cy="72%" r="78%">
                <stop offset="0%" stopColor={d.c1} stopOpacity="0.92" />
                <stop offset="100%" stopColor={d.c2} stopOpacity="0.98" />
              </radialGradient>
            ))}
            <filter id="sr-petal-glow" x="-25%" y="-25%" width="150%" height="150%">
              <feDropShadow dx="0" dy="4" stdDeviation="5" floodColor="rgba(19, 27, 41, 0.22)" />
            </filter>
          </defs>

          {dimensions.map((d) => {
            const rot = d.angleDeg + 90
            const rad = (d.angleDeg * Math.PI) / 180
            const lx = cx + Math.cos(rad) * 69
            const ly = cy + Math.sin(rad) * 69
            const isSel = activeDim.id === d.id
            return (
              <g
                key={d.id}
                role="tab"
                tabIndex={0}
                aria-selected={isSel}
                aria-label={`${d.label}: ${d.countLabel}`}
                className={`sr-svg-petal${isSel ? ' active' : ''}`}
                style={{ transformOrigin: `${cx}px ${cy}px` }}
                onClick={() => setActiveId(d.id)}
                onMouseEnter={() => setHoveredId(d.id)}
                onMouseLeave={() => setHoveredId(null)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter' || e.key === ' ') {
                    e.preventDefault()
                    setActiveId(d.id)
                  }
                }}
              >
                <path
                  d={petalPath}
                  transform={`rotate(${rot} ${cx} ${cy})`}
                  fill={`url(#${d.gradId})`}
                  stroke={isSel ? '#131b29' : 'rgba(19, 27, 41, 0.14)'}
                  strokeWidth={isSel ? 2 : 1}
                  filter={isSel ? 'url(#sr-petal-glow)' : undefined}
                />
                <text x={lx} y={ly - 4} textAnchor="middle" fill="#131b29" fontSize="11.5" fontWeight="700">
                  {d.label}
                </text>
                <text x={lx} y={ly + 10} textAnchor="middle" fill="#41557a" fontSize="10" fontWeight="600">
                  {d.countLabel}
                </text>
              </g>
            )
          })}

          <circle cx={cx} cy={cy} r={30} fill="#ffffff" stroke="rgba(19, 27, 41, 0.16)" strokeWidth={1.5} />
          <text x={cx} y={cy - 1} textAnchor="middle" fill="#131b29" fontSize="20" fontWeight="700">
            6
          </text>
          <text x={cx} y={cy + 13} textAnchor="middle" fill="#41557a" fontSize="9.5" fontWeight="700">
            ENGINES
          </text>
        </svg>
      </div>

      <div className="sr-flower-detail" role="tabpanel" aria-label={`${activeDim.label} engines`}>
        <div className="sr-flower-detail-head">
          <strong>{activeDim.label}</strong>
          <span>{matured} of {required} prospective windows</span>
        </div>
        {activeDim.engines.map((e) => (
          <div key={e.name} className="sr-flower-engine-row">
            <span>{e.name}</span>
            <small>
              {e.status}
              {e.metric ? ` · ${e.metric}` : ''}
            </small>
          </div>
        ))}
      </div>
    </article>
  )
}
