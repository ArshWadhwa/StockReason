import { AlertTriangle, CheckCircle2, ExternalLink, GitCompare, Star, X } from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import {
  cleanName,
  count,
  dailyMove,
  money,
  probability,
  share,
  signed,
  tickerStyle,
  valid,
} from '../format'
import { setCompare, toggleCompare, toggleWatch, usePersonal } from '../personalStore'
import { cost, swing, type Row } from '../selectors'
import { Link } from '../ui'
import type { MatchReason } from './screenerFilters'

interface StockInspectionDrawerProps {
  row: Row | null
  cohort: 'liquid' | 'full'
  reasons: MatchReason[]
  onClose: () => void
}

function PriceHistoryChart({ points, positive }: { points: number[]; positive: boolean }) {
  if (points.length < 2) {
    return (
      <div style={{ height: 64, display: 'flex', alignItems: 'center', fontSize: 12, color: 'var(--sc-muted-white)' }}>
        Loading recent price series...
      </div>
    )
  }
  const min = Math.min(...points)
  const max = Math.max(...points)
  const span = max - min || 1
  const coords = points
    .map((v, i) => {
      const x = (i / (points.length - 1)) * 360 + 4
      const y = 60 - ((v - min) / span) * 52 + 4
      return `${x.toFixed(1)},${y.toFixed(1)}`
    })
    .join(' ')

  return (
    <svg viewBox="0 0 368 68" style={{ width: '100%', height: 68 }} aria-label="63-session price trend">
      <polyline
        fill="none"
        stroke={positive ? 'var(--sc-pos)' : 'var(--sc-neg)'}
        strokeWidth="2"
        strokeLinecap="round"
        strokeLinejoin="round"
        points={coords}
      />
    </svg>
  )
}

function RiskProfileRadar({ row }: { row: Row }) {
  const axes = useMemo(() => {
    if (
      row.volatility_warning ||
      !valid(row.percentile) ||
      !valid(row.volatility_percentile) ||
      !valid(row.raw_return_floor) ||
      !valid(row.liquidity_probability) ||
      !valid(row.settlement_delivery_probability)
    ) {
      return null
    }
    const rankScore = Math.max(0, Math.min(100, row.percentile))
    const volCalmness = Math.max(0, Math.min(100, 100 - row.volatility_percentile))
    // Map downside floor [-0.30, 0] -> [0, 100]
    const downsideRes = Math.max(0, Math.min(100, ((row.raw_return_floor + 0.3) / 0.3) * 100))
    const liqEase = Math.max(0, Math.min(100, (1 - row.liquidity_probability) * 100))
    const delivProb = Math.max(0, Math.min(100, row.settlement_delivery_probability * 100))
    return [
      { label: 'Rank', val: rankScore },
      { label: 'Calmness', val: volCalmness },
      { label: 'Downside', val: downsideRes },
      { label: 'Impact Ease', val: liqEase },
      { label: 'Delivery', val: delivProb },
    ]
  }, [row])

  if (!axes) {
    return (
      <div style={{ fontSize: 12, color: 'var(--sc-muted-white)', padding: '8px 0' }}>
        5-axis profile unavailable when lookback estimates are missing or quarantined.
      </div>
    )
  }

  const cx = 110
  const cy = 92
  const rMax = 62
  const pts = axes.map((a, i) => {
    const angle = -Math.PI / 2 + (i * 2 * Math.PI) / axes.length
    const r = (a.val / 100) * rMax
    return {
      ...a,
      x: cx + r * Math.cos(angle),
      y: cy + r * Math.sin(angle),
      lx: cx + (rMax + 20) * Math.cos(angle),
      ly: cy + (rMax + 16) * Math.sin(angle),
    }
  })

  return (
    <svg viewBox="0 0 220 184" style={{ width: '100%', maxHeight: 184 }} aria-label="5-axis risk profile radar">
      {[0.33, 0.66, 1].map((scale) => (
        <polygon
          key={scale}
          points={axes
            .map((_, i) => {
              const a = -Math.PI / 2 + (i * 2 * Math.PI) / axes.length
              return `${(cx + rMax * scale * Math.cos(a)).toFixed(1)},${(cy + rMax * scale * Math.sin(a)).toFixed(1)}`
            })
            .join(' ')}
          fill="none"
          stroke="currentColor"
          strokeOpacity={0.14}
        />
      ))}
      <polygon
        points={pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ')}
        fill="var(--sc-pos)"
        fillOpacity={0.22}
        stroke="var(--sc-pos)"
        strokeWidth="2"
      />
      {pts.map((p) => (
        <g key={p.label}>
          <circle cx={p.x} cy={p.y} r="3" fill="var(--sc-pos)" />
          <text
            x={p.lx}
            y={p.ly}
            textAnchor="middle"
            dominantBaseline="middle"
            fontSize="10"
            fontWeight="600"
            fill="var(--sc-muted-white)"
          >
            {p.label}
          </text>
        </g>
      ))}
    </svg>
  )
}

export function StockInspectionDrawer({
  row,
  cohort,
  reasons,
  onClose,
}: StockInspectionDrawerProps) {
  const { watch, compare } = usePersonal()
  const [series, setSeries] = useState<number[]>([])
  const [showReplace, setShowReplace] = useState(false)

  useEffect(() => {
    if (!row) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [row, onClose])

  const symbol = row?.symbol
  useEffect(() => {
    if (!symbol) return
    let cancelled = false
    fetch(`/api/v2/sparklines?symbols=${encodeURIComponent(symbol)}&points=63`)
      .then((r) => (r.ok ? r.json() : null))
      .then((res) => {
        if (cancelled) return
        const pts = res?.data?.sparklines?.[symbol] || res?.data?.series?.[symbol] || res?.series?.[symbol]
        const arr = Array.isArray(pts) ? pts : (pts as { closes?: unknown[] })?.closes
        if (Array.isArray(arr)) {
          setSeries(
            arr
              .map((p) => (typeof p === 'number' ? p : (p as { close?: number })?.close))
              .filter((n): n is number => typeof n === 'number' && Number.isFinite(n)),
          )
        } else {
          setSeries([])
        }
      })
      .catch(() => {
        if (!cancelled) setSeries([])
      })
    return () => {
      cancelled = true
    }
  }, [symbol])

  if (!row) return null

  const warn = !!row.volatility_warning
  const inWatch = watch.some((h) => h.symbol === row.symbol)
  const inCompare = compare.includes(row.symbol)
  const swLabels = ['Calm', 'Normal', 'Turbulent']
  const costLabels = ['Lower (<30%)', 'Intermediate (30–60%)', 'Higher (>60%)']
  const sBand = swing(row)
  const cBand = cost(row)

  return (
    <div
      className="sc-drawer-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={`Inspect ${row.symbol}`}
      onClick={onClose}
    >
      <aside className="sc-drawer" onClick={(e) => e.stopPropagation()}>
        <div className="sc-drawer-head">
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            <span className="bento-monogram" style={tickerStyle(row.symbol)}>
              {row.symbol.slice(0, 3)}
            </span>
            <div>
              <h2 style={{ margin: 0, fontSize: 17, fontWeight: 700 }}>{row.symbol}</h2>
              <span style={{ fontSize: 12.5, color: 'var(--sc-muted-white)' }}>
                {cleanName(row.name || row.symbol)}
              </span>
            </div>
          </div>
          <button type="button" className="sc-icon-btn" aria-label="Close inspection" onClick={onClose}>
            <X size={16} />
          </button>
        </div>

        <div className="sc-drawer-body">
          {/* Price + Rank Header */}
          <div className="sc-filter-group">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline' }}>
              <span style={{ fontSize: 28, fontWeight: 700, fontVariantNumeric: 'tabular-nums' }}>
                {valid(row.close) ? money(row.close) : '—'}
              </span>
              {!warn && valid(row.ret_21d) && (
                <span className={row.ret_21d >= 0 ? 'sc-pos' : 'sc-neg'} style={{ fontWeight: 700 }}>
                  {row.ret_21d >= 0 ? '+' : ''}
                  {(row.ret_21d * 100).toFixed(1)}% (1M)
                </span>
              )}
            </div>
            <PriceHistoryChart points={series} positive={(row.ret_21d ?? 0) >= 0} />
            <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5, color: 'var(--sc-muted-white)' }}>
              <span>
                Rank: <strong>{warn ? 'Withheld' : `#${count(row.rank)} of ${count(row.size)}`}</strong>
              </span>
              {!warn && valid(row.rank_change) && row.rank_change !== 0 && (
                <span className={row.rank_change > 0 ? 'sc-pos' : 'sc-neg'}>
                  {row.rank_change > 0 ? '↑' : '↓'} {count(Math.abs(row.rank_change))} places
                </span>
              )}
            </div>
          </div>

          {/* Data-Quality / Quarantine Notice */}
          {(warn || row.missing_lookback) && (
            <div
              style={{
                padding: '10px 12px',
                borderRadius: 12,
                background: 'var(--sc-surf-sand)',
                color: 'var(--sc-ink-sand)',
                fontSize: 12.5,
                display: 'flex',
                gap: 8,
                alignItems: 'flex-start',
              }}
            >
              <AlertTriangle size={16} style={{ flexShrink: 0, marginTop: 2 }} />
              <div>
                {warn
                  ? `Quarantined (${row.volatility_warning?.reason || 'Corporate action boundary'}): affected rank and model estimates are withheld.`
                  : 'Insufficient trailing lookback history: volatility and 21-day downside estimates are unavailable.'}
              </div>
            </div>
          )}

          {/* Screening Match Explanation */}
          <div className="sc-filter-group">
            <div className="sc-filter-group-title">
              <span>Why it matches</span>
              <span>Active screener criteria</span>
            </div>
            {reasons.length === 0 ? (
              <span style={{ fontSize: 12.5, color: 'var(--sc-muted-white)' }}>
                Included in the default {cohort === 'liquid' ? 'Top 400' : 'All stocks'} equity pool.
              </span>
            ) : (
              <ul style={{ margin: 0, padding: 0, listStyle: 'none', display: 'flex', flexDirection: 'column', gap: 6 }}>
                {reasons.map((r) => (
                  <li key={r.key} style={{ display: 'flex', alignItems: 'center', gap: 7, fontSize: 12.5 }}>
                    <CheckCircle2 size={14} className="sc-pos" style={{ flexShrink: 0 }} />
                    <span>{r.label}</span>
                  </li>
                ))}
              </ul>
            )}
          </div>

          {/* Primary Risk Estimates */}
          <div className="sc-field-grid">
            <div className="sc-filter-group" style={{ padding: 10 }}>
              <span style={{ fontSize: 11, color: 'var(--sc-muted-white)' }}>Expected Volatility</span>
              <strong style={{ fontSize: 15 }}>
                {warn ? 'Withheld' : valid(row.daily_rms_return) ? dailyMove(row.daily_rms_return) : 'Missing'}
              </strong>
              <span style={{ fontSize: 11, color: 'var(--sc-muted-white)' }}>
                {sBand !== null ? `${swLabels[sBand]} · ${Math.round(row.volatility_percentile!)}/100` : '—'}
              </span>
            </div>
            <div className="sc-filter-group" style={{ padding: 10 }}>
              <span style={{ fontSize: 11, color: 'var(--sc-muted-white)' }}>21d Downside (10th pct)</span>
              <strong style={{ fontSize: 15 }}>
                {warn ? 'Withheld' : valid(row.raw_return_floor) ? signed(row.raw_return_floor) : 'Missing'}
              </strong>
              <span style={{ fontSize: 11, color: 'var(--sc-muted-white)' }}>
                {!warn && valid(row.raw_return_floor) && valid(row.close)
                  ? `≈ ${money(row.close * (1 + row.raw_return_floor))}`
                  : '21-session horizon'}
              </span>
            </div>
            <div className="sc-filter-group" style={{ padding: 10 }}>
              <span style={{ fontSize: 11, color: 'var(--sc-muted-white)' }}>Trading-Impact Prob</span>
              <strong style={{ fontSize: 15 }}>
                {warn ? 'Withheld' : valid(row.liquidity_probability) ? probability(row.liquidity_probability) : '—'}
              </strong>
              <span style={{ fontSize: 11, color: 'var(--sc-muted-white)' }}>
                {cBand !== null ? costLabels[cBand] : '—'}
              </span>
            </div>
            <div className="sc-filter-group" style={{ padding: 10 }}>
              <span style={{ fontSize: 11, color: 'var(--sc-muted-white)' }}>Delivery Intelligence</span>
              <strong style={{ fontSize: 15 }}>
                {valid(row.settlement_delivery_probability) ? probability(row.settlement_delivery_probability) : '—'}
              </strong>
              <span style={{ fontSize: 11, color: 'var(--sc-muted-white)' }}>
                Obs. {valid(row.delivery_pct) ? share(row.delivery_pct) : '—'}
              </span>
            </div>
          </div>

          {/* 5-Axis Risk Profile Radar */}
          <div className="sc-filter-group">
            <div className="sc-filter-group-title">
              <span>Risk Profile</span>
              <span>Cohort percentiles (0–100)</span>
            </div>
            <RiskProfileRadar row={row} />
          </div>

          {/* 4/4 Compare Replacement Workflow */}
          {showReplace && (
            <div className="sc-filter-group" style={{ background: 'var(--sc-surf-sand)', color: 'var(--sc-ink-sand)' }}>
              <span style={{ fontSize: 12.5, fontWeight: 600 }}>
                Compare basket is full (4/4). Select a stock to replace with {row.symbol}:
              </span>
              <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
                {compare.map((existing) => (
                  <button
                    key={existing}
                    type="button"
                    className="sc-btn sc-btn-sm"
                    onClick={() => {
                      setCompare(compare.map((x) => (x === existing ? row.symbol : x)))
                      setShowReplace(false)
                    }}
                  >
                    Replace {existing}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>

        <div className="sc-drawer-foot" style={{ flexWrap: 'wrap' }}>
          <div style={{ display: 'flex', gap: 8 }}>
            <button
              type="button"
              className={`sc-btn sc-btn-sm${inWatch ? ' sc-btn-primary' : ''}`}
              onClick={() => toggleWatch(row.symbol)}
            >
              <Star size={13} fill={inWatch ? 'currentColor' : 'none'} />
              <span>{inWatch ? 'Watched' : 'Watch'}</span>
            </button>
            <button
              type="button"
              className={`sc-btn sc-btn-sm${inCompare ? ' sc-btn-primary' : ''}`}
              onClick={() => {
                if (inCompare || compare.length < 4) {
                  toggleCompare(row.symbol)
                } else {
                  setShowReplace((v) => !v)
                }
              }}
            >
              <GitCompare size={13} />
              <span>{inCompare ? 'In Compare' : `Compare (${compare.length}/4)`}</span>
            </button>
          </div>

          <Link
            href={`/stocks/${row.symbol}?universe=${cohort}`}
            className="sc-btn sc-btn-sm sc-btn-primary"
            style={{ textDecoration: 'none' }}
          >
            <span>Open Full Stock</span>
            <ExternalLink size={13} />
          </Link>
        </div>
      </aside>
    </div>
  )
}
