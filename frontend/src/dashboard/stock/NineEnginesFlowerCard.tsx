import { useState } from 'react'
import { ArrowUpRight } from 'lucide-react'
import { fixed, pct } from '../format'
import { estimateText } from '../predictionMetrics'
import type { Estimator, Prediction } from '../predictionTypes'
import type { RiskProof } from '../risk_first_data'
import { Link } from '../ui'
import { StockHeading } from './StockHeading'
import { countAvailableModules } from './stockMetrics'

type DimensionDef = {
  id: string
  label: string
  countLabel: string
  angleDeg: number
  c1: string
  c2: string
  engines: {
    key: Estimator
    name: string
    tier: string
    evidence?: string
  }[]
}

export function NineEnginesFlowerCard({
  predictions,
  evidence,
}: {
  predictions: Prediction | undefined
  evidence: RiskProof | undefined
}) {
  const [activeId, setActiveId] = useState('volatility')
  const [hoveredId, setHoveredId] = useState<string | null>(null)

  const availCount = countAvailableModules(predictions)

  const dimensions: DimensionDef[] = [
    {
      id: 'volatility',
      label: 'Volatility',
      countLabel: '3 engines',
      angleDeg: -90,
      c1: '#86efac',
      c2: '#ecfdf5',
      engines: [
        {
          key: 'pairwise_risk_ranking',
          name: 'Pairwise Volatility',
          tier: 'Primary',
          evidence: evidence ? `${pct(evidence.volatility.data.model_accuracy)} pairwise acc.` : undefined,
        },
        {
          key: 'volatility_huber_range',
          name: 'Huber Range',
          tier: 'Challenger',
          evidence: evidence ? `${pct(evidence.research.volatility_huber.metrics.pairwise_accuracy)} pairwise` : undefined,
        },
        {
          key: 'volatility_yz',
          name: 'Yang–Zhang',
          tier: 'Challenger',
          evidence: evidence ? `${pct(evidence.research.volatility_yz.metrics.pairwise_accuracy)} pairwise` : undefined,
        },
      ],
    },
    {
      id: 'liquidity',
      label: 'Liquidity',
      countLabel: '2 engines',
      angleDeg: -18,
      c1: '#6ee7b7',
      c2: '#e6fff7',
      engines: [
        {
          key: 'liquidity_regime',
          name: 'Primary Liquidity',
          tier: 'Primary',
          evidence: evidence ? `${fixed(evidence.liquidity.data.roc_auc, 3)} AUC` : undefined,
        },
        {
          key: 'liquidity_challenger',
          name: 'Liquidity Challenger',
          tier: 'Shadow',
          evidence: evidence ? `${fixed(evidence.research.liquidity_challenger.roc_auc, 3)} AUC` : undefined,
        },
      ],
    },
    {
      id: 'downside',
      label: 'Downside',
      countLabel: '1 engine',
      angleDeg: 54,
      c1: '#fde047',
      c2: '#fefce8',
      engines: [
        {
          key: 'raw_downside_floor',
          name: 'Raw 10% Floor',
          tier: 'Forward val.',
          evidence: evidence ? `${pct(evidence.floor.data.coverage)} cov.` : undefined,
        },
      ],
    },
    {
      id: 'gap',
      label: 'Gap Risk',
      countLabel: '2 engines',
      angleDeg: 126,
      c1: '#fdba74',
      c2: '#fff7ed',
      engines: [
        { key: 'gap_1d', name: 'Next-session Gap', tier: 'Experimental · 1D' },
        { key: 'gap_21d', name: '21-session Gap', tier: 'Experimental · 21D' },
      ],
    },
    {
      id: 'delivery',
      label: 'Delivery',
      countLabel: '1 engine',
      angleDeg: 198,
      c1: '#c4b5fd',
      c2: '#f5f3ff',
      engines: [
        {
          key: 'delivery_churn',
          name: 'Settlement Delivery',
          tier: 'Primary',
          evidence: evidence ? `${fixed(evidence.delivery.data.roc_auc, 3)} AUC` : undefined,
        },
      ],
    },
  ]

  const currentDim = dimensions.find((d) => d.id === (hoveredId ?? activeId)) ?? dimensions[0]
  const cx = 155
  const cy = 128
  const petalPath = 'M 155 128 C 113 92, 100 26, 155 12 C 210 26, 197 92, 155 128 Z'

  return (
    <article className="st-card st-surf-blue st-span-5" aria-label="Nine Risk Engines">
      <StockHeading
        line1="NINE RISK"
        line2="ENGINES"
        right={
          <span style={{ fontSize: 11.5, fontWeight: 700, color: 'var(--card-muted)' }}>
            {availCount} / 9 active
          </span>
        }
      />

      <svg viewBox="0 0 310 256" style={{ width: '100%', maxWidth: 320, margin: '0 auto', height: 'auto', display: 'block' }} aria-label="Five analytical dimensions flower">
        <defs>
          {dimensions.map((d) => (
            <radialGradient key={d.id} id={`st-fl-${d.id}`} cx="50%" cy="30%" r="70%">
              <stop offset="0%" stopColor={d.c2} />
              <stop offset="100%" stopColor={d.c1} />
            </radialGradient>
          ))}
        </defs>

        {dimensions.map((d) => {
          const isActive = d.id === currentDim.id
          const rad = (d.angleDeg * Math.PI) / 180
          const lx = cx + Math.cos(rad) * 80
          const ly = cy + Math.sin(rad) * 80
          return (
            <g
              key={d.id}
              style={{ cursor: 'pointer' }}
              onMouseEnter={() => setHoveredId(d.id)}
              onMouseLeave={() => setHoveredId(null)}
              onClick={() => setActiveId(d.id)}
            >
              <g
                transform={`translate(${cx} ${cy}) rotate(${d.angleDeg + 90}) scale(${isActive ? 1.06 : 0.98}) translate(${-cx} ${-cy})`}
                style={{ transition: 'transform 200ms cubic-bezier(0.22, 1, 0.36, 1)' }}
              >
                <path
                  d={petalPath}
                  fill={`url(#st-fl-${d.id})`}
                  stroke={isActive ? 'var(--card-ink)' : 'rgba(19, 27, 41, 0.24)'}
                  strokeWidth={isActive ? '2' : '1.1'}
                  opacity={isActive ? 1 : 0.85}
                />
              </g>
              <text
                x={lx}
                y={ly}
                textAnchor="middle"
                dominantBaseline="central"
                fontSize="10"
                fontWeight="800"
                fill="#131b29"
                pointerEvents="none"
              >
                {d.label}
              </text>
            </g>
          )
        })}

        {/* Central Hub */}
        <circle cx={cx} cy={cy} r="28" fill="var(--st-surf-blue)" stroke="var(--card-ink)" strokeWidth="1.6" />
        <text x={cx} y={cy - 4} textAnchor="middle" fontSize="14" fontWeight="800" fill="var(--card-ink)">
          9
        </text>
        <text x={cx} y={cy + 10} textAnchor="middle" fontSize="8.5" fontWeight="700" fill="var(--card-muted)">
          ENGINES
        </text>
      </svg>

      {/* Fixed Contextual Engine Output Strip */}
      <div style={{ borderTop: '1px solid var(--card-line)', paddingTop: 10, display: 'flex', flexDirection: 'column', gap: 8 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <strong style={{ fontSize: 13.5, color: 'var(--card-ink)' }}>
            {currentDim.label} · {currentDim.countLabel}
          </strong>
          <Link href="/track-record" style={{ fontSize: 11.5, fontWeight: 700, color: 'var(--card-ink)', display: 'inline-flex', alignItems: 'center', gap: 3 }}>
            Evidence <ArrowUpRight size={13} />
          </Link>
        </div>
        {currentDim.engines.map((eng) => {
          const mod = predictions?.modules[eng.key]
          const valText =
            mod?.status === 'available'
              ? estimateText(eng.key, mod.prediction)
              : mod?.status === 'under_review'
                ? 'Under review'
                : 'Unavailable'
          return (
            <div
              key={eng.key}
              style={{
                display: 'flex',
                alignItems: 'baseline',
                justifyContent: 'space-between',
                gap: 8,
                fontSize: 12.5,
              }}
            >
              <div>
                <strong style={{ color: 'var(--card-ink)' }}>{eng.name}</strong>
                <span style={{ color: 'var(--card-muted)', marginLeft: 6, fontSize: 11.5 }}>
                  {eng.tier}
                  {eng.evidence ? ` · ${eng.evidence}` : ''}
                </span>
              </div>
              <strong style={{ color: 'var(--card-ink)', whiteSpace: 'nowrap' }}>{valText}</strong>
            </div>
          )
        })}
      </div>
    </article>
  )
}
