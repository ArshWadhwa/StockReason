import { useState } from 'react'
import { ArrowUpRight } from 'lucide-react'
import { Link } from '../ui'
import { useData } from '../client'
import { change, dateText, fixed, indexPoints, whole } from '../format'
import type { NiftySeries, Pulse } from '../predictionTypes'
import { WidgetHeading } from './WidgetHeading'

const dotPalettes = ['#8b5cf6', '#3b82f6', '#10b981', '#f59e0b']

type ColSample = {
  date: string
  close: number
  dots: number
}

function buildDotColumns(slice: { date: string; close: number }[], colCount = 12): ColSample[] {
  if (slice.length < 2) return []
  const closes = slice.map((s) => s.close)
  const min = Math.min(...closes)
  const max = Math.max(...closes)
  const span = max - min || 1
  return Array.from({ length: colCount }, (_, i) => {
    const idx = Math.min(slice.length - 1, Math.floor((i / (colCount - 1)) * (slice.length - 1)))
    const norm = (slice[idx].close - min) / span
    return {
      date: slice[idx].date,
      close: slice[idx].close,
      dots: Math.max(1, Math.min(6, Math.round(1 + norm * 5))),
    }
  })
}

export function BenchmarkDottedCardsWidget({ pulse }: { pulse: Pulse | undefined }) {
  const nifty = useData<NiftySeries>('/benchmark/nifty50')
  const [hoveredDot, setHoveredDot] = useState<{ period: string; date: string; close: number } | null>(null)
  const series = nifty.value?.data.series ?? []
  const close = series.at(-1)
  const m = pulse?.macro

  const periods = [
    { label: '5 Sessions', fullLabel: '5 trading sessions', sessions: 5 },
    { label: '21 Sessions', fullLabel: '21 trading sessions (~1 month)', sessions: 21 },
    { label: '63 Sessions', fullLabel: '63 trading sessions (~3 months)', sessions: 63 },
    { label: '126 Sessions (~6 mo)', fullLabel: '126 trading sessions (~6 months)', sessions: 126 },
  ]

  const cards = periods.map((p, idx) => {
    const slice = series.slice(-(p.sessions + 1))
    let ret: number | null = null
    let ptsDelta: number | null = null
    if (slice.length >= 2) {
      const start = slice[0].close
      const end = slice[slice.length - 1].close
      if (start > 0) {
        ret = (end - start) / start
        ptsDelta = end - start
      }
    }
    return {
      ...p,
      ret,
      ptsDelta,
      cols: buildDotColumns(slice, 12),
      color: dotPalettes[idx % dotPalettes.length],
    }
  })

  const vix = m?.india_vix_level
  const vixChange = m?.india_vix_change_5d
  const breadth = m?.market_breadth_pct_up

  return (
    <article className="sr-card sr-card-neutral" aria-label="NIFTY 50 Performance">
      <WidgetHeading
        line1="NIFTY 50"
        line2="PERFORMANCE"
        right={
          <div style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <span className="sr-ed-subline sr-tabular">
              {hoveredDot
                ? `${hoveredDot.period} · ${dateText(hoveredDot.date)}: ${fixed(hoveredDot.close, 1)}`
                : close ? `Close ${whole(close.close)} · ${dateText(close.date)}` : 'Close unavailable'}
            </span>
            <Link href="/trends" className="sr-icon-btn" aria-label="Open Market Trends">
              <ArrowUpRight size={15} />
            </Link>
          </div>
        }
      />

      <div className="sr-bench-grid">
        {cards.map((c) => {
          const isUp = (c.ret ?? 0) >= 0
          return (
            <div key={c.label} className="sr-bench-cell">
              <span
                style={{ fontSize: 11.5, fontWeight: 700, color: 'var(--text-muted)', textTransform: 'uppercase', letterSpacing: '0.03em' }}
                title={c.fullLabel}
              >
                {c.label}
              </span>
              <div className="sr-bench-body">
                <div>
                  <div className="sr-sec-num" style={{ display: 'inline-flex', alignItems: 'baseline', gap: 4 }}>
                    <span>{c.ret !== null ? change(c.ret) : '—'}</span>
                    {c.ret !== null && (
                      <span style={{ fontSize: '0.65em', color: isUp ? 'var(--positive)' : 'var(--danger)' }}>
                        {isUp ? '↑' : '↓'}
                      </span>
                    )}
                  </div>
                  <div className="sr-ed-subline sr-tabular" style={{ marginTop: 2 }}>
                    {c.ptsDelta !== null
                      ? `${indexPoints(c.ptsDelta, true)} pts`
                      : 'Loading'}
                  </div>
                </div>

                <div className="sr-bench-dots" role="img" aria-label={`${c.label} normalized close dots`}>
                  {c.cols.map((col, colIdx) => (
                    <button
                      key={colIdx}
                      type="button"
                      className="sr-bench-dot-col"
                      onMouseEnter={() => setHoveredDot({ period: c.label, date: col.date, close: col.close })}
                      onFocus={() => setHoveredDot({ period: c.label, date: col.date, close: col.close })}
                      onMouseLeave={() => setHoveredDot(null)}
                      aria-label={`${dateText(col.date)}: ${fixed(col.close, 1)}`}
                    >
                      {Array.from({ length: 6 }, (_, rowIdx) => {
                        const active = 6 - rowIdx <= col.dots
                        return (
                          <i
                            key={rowIdx}
                            style={{
                              background: active ? c.color : 'var(--border-subtle)',
                              opacity: active ? 0.92 : 0.35,
                            }}
                          />
                        )
                      })}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          )
        })}
      </div>

      <div className="sr-foot-action">
        <span className="sr-foot-meta">
          India VIX <strong>{vix != null ? fixed(vix, 2) : '—'}</strong>
          {vixChange != null && (
            <span style={{ color: vixChange <= 0 ? 'var(--positive)' : 'var(--warning)' }}>
              {' '}({indexPoints(vixChange, true)} pts 5D)
            </span>
          )}
        </span>
        <span className="sr-foot-meta">
          Breadth{' '}
          <strong>{breadth != null ? `${(breadth * 100).toFixed(1)}% advancing` : '—'}</strong>
          {breadth != null && ` · ${(100 - breadth * 100).toFixed(1)}% non-advancing`}
        </span>
      </div>
    </article>
  )
}
