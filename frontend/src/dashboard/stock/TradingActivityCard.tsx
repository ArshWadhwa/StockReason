import { useMemo, useState } from 'react'
import { count, dateText, fixed, money, ordinal, share, traded, valid } from '../format'
import type { Row } from '../selectors'
import type { Stock } from '../types'
import { StockHeading } from './StockHeading'

type ActivityMode = 'volume' | 'value' | 'delivery'

export function TradingActivityCard({ data, row }: { data: Stock; row: Row }) {
  const [mode, setMode] = useState<ActivityMode>('volume')
  const [hoverIdx, setHoverIdx] = useState<number | null>(null)

  const sessions = useMemo(() => {
    const slice = data.prices.slice(-60)
    return slice.map((p) => {
      const act = data.price_activity?.[p.date]
      const vol = valid(act?.volume) ? act!.volume! : null
      const val = vol !== null && valid(p.close) ? vol * p.close : null
      return {
        date: p.date,
        close: p.close,
        open: act?.open ?? null,
        high: act?.high ?? null,
        low: act?.low ?? null,
        volume: vol,
        tradedValue: val,
      }
    })
  }, [data.prices, data.price_activity])

  const activeIdx =
    hoverIdx !== null && hoverIdx >= 0 && hoverIdx < sessions.length
      ? hoverIdx
      : Math.max(0, sessions.length - 1)
  const inspected = sessions[activeIdx]

  const values = sessions.map((s) => (mode === 'volume' ? s.volume : s.tradedValue))
  const validVals = values.filter((v): v is number => valid(v))
  const maxVal = validVals.length ? Math.max(...validVals) : 1
  const avgVal = validVals.length ? validVals.reduce((a, b) => a + b, 0) / validVals.length : null

  return (
    <article className="st-card st-surf-cream st-span-7" aria-label="Trading and Delivery Activity">
      <StockHeading
        line1="TRADING & DELIVERY"
        line2="ACTIVITY"
        right={
          <div className="st-seg-bar" role="group" aria-label="Activity view mode">
            {(
              [
                ['volume', 'Volume'],
                ['value', 'Traded Value'],
                ['delivery', 'Delivery'],
              ] as [ActivityMode, string][]
            ).map(([m, label]) => (
              <button
                key={m}
                type="button"
                aria-pressed={mode === m}
                onClick={() => {
                  setMode(m)
                  setHoverIdx(null)
                }}
              >
                {label}
              </button>
            ))}
          </div>
        }
      />

      {mode === 'delivery' ? (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', gap: 16 }}>
            <div>
              <div className="st-hero-num" style={{ fontSize: 44 }}>
                {valid(row.delivery_pct) ? row.delivery_pct.toFixed(1) : '—'}
                <span className="st-unit">%</span>
              </div>
              <div className="st-subline">Latest observed settlement delivery share ({dateText(row.close_date, true)})</div>
            </div>
            {valid(row.delivery_pct_percentile) && (
              <div style={{ textAlign: 'right' }}>
                <div className="st-sec-num">{ordinal(row.delivery_pct_percentile)} pct</div>
                <div className="st-subline">Cohort delivery percentile</div>
              </div>
            )}
          </div>

          <div className="st-kv-grid">
            <div className="st-kv">
              <span className="st-kv-label">Latest traded value</span>
              <span className="st-kv-val">{traded(row.turnover_value) ?? '—'}</span>
            </div>
            <div className="st-kv">
              <span className="st-kv-label">Relative volume vs 20d avg</span>
              <span className="st-kv-val">{valid(row.volume_ratio) ? `${fixed(row.volume_ratio, 2)}×` : '—'}</span>
            </div>
          </div>

          <p className="st-subline">
            Historical daily delivery series is not published in the price-activity feed; only the latest verified session observation is shown here.
          </p>
        </div>
      ) : !validVals.length ? (
        <p className="st-subline">No historical volume observations available for this listing.</p>
      ) : (
        <>
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'baseline', justifyContent: 'space-between', gap: 12 }}>
            <div>
              <div style={{ fontSize: 11.5, color: 'var(--card-muted)' }}>
                {inspected ? dateText(inspected.date) : '—'}
              </div>
              <div className="st-sec-num" style={{ fontSize: 28 }}>
                {mode === 'volume'
                  ? valid(inspected?.volume)
                    ? `${count(inspected?.volume)} shares`
                    : '—'
                  : valid(inspected?.tradedValue)
                    ? traded(inspected?.tradedValue) ?? '—'
                    : '—'}
              </div>
            </div>
            <div style={{ display: 'flex', gap: 18 }}>
              <div className="st-kv">
                <span className="st-kv-label">60d avg</span>
                <span className="st-kv-val">
                  {mode === 'volume' ? count(avgVal) : traded(avgVal) ?? '—'}
                </span>
              </div>
              <div className="st-kv">
                <span className="st-kv-label">Rel. vol (20d)</span>
                <span className="st-kv-val">
                  {valid(row.volume_ratio) ? `${fixed(row.volume_ratio, 2)}×` : '—'}
                </span>
              </div>
            </div>
          </div>

          {/* 60-Session Dotted Activity Matrix (12 columns x 5 rows or sequential dot columns) */}
          <svg
            viewBox="0 0 540 112"
            style={{ width: '100%', height: 'auto', display: 'block' }}
            aria-label={`60-session ${mode} activity matrix`}
          >
            {sessions.map((s, i) => {
              const v = mode === 'volume' ? s.volume : s.tradedValue
              const ratio = valid(v) ? v / maxVal : 0
              const x = 6 + i * 8.9
              const dots = Math.max(1, Math.round(ratio * 8))
              const isSel = i === activeIdx
              const unusual = avgVal !== null && valid(v) && v >= avgVal * 1.8
              return (
                <g
                  key={s.date}
                  style={{ cursor: 'pointer' }}
                  onMouseEnter={() => setHoverIdx(i)}
                  onClick={() => setHoverIdx(i)}
                >
                  <rect x={x - 3} y={0} width={8.5} height={94} fill="transparent" />
                  {Array.from({ length: 8 }, (_, rowIdx) => {
                    const active = rowIdx < dots
                    const cy = 84 - rowIdx * 10.5
                    return (
                      <circle
                        key={rowIdx}
                        cx={x + 1.5}
                        cy={cy}
                        r={isSel ? 3.2 : 2.6}
                        fill={
                          !active
                            ? 'var(--card-line)'
                            : unusual
                              ? '#d97706'
                              : 'var(--card-ink)'
                        }
                        opacity={!active ? 0.45 : isSel ? 1 : 0.78}
                      />
                    )
                  })}
                </g>
              )
            })}
            <text x="6" y="107" fontSize="10" fill="var(--card-muted)">
              {dateText(sessions[0]?.date, true)}
            </text>
            <text x="270" y="107" textAnchor="middle" fontSize="10" fill="var(--card-muted)">
              Amber dots ≥ 1.8× 60d average
            </text>
            <text x="534" y="107" textAnchor="end" fontSize="10" fill="var(--card-muted)">
              {dateText(sessions.at(-1)?.date, true)}
            </text>
          </svg>

          {inspected && (
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: '4px 16px', fontSize: 12, color: 'var(--card-muted)' }}>
              <span>O {money(inspected.open) ?? '—'}</span>
              <span>H {money(inspected.high) ?? '—'}</span>
              <span>L {money(inspected.low) ?? '—'}</span>
              <span>C {money(inspected.close) ?? '—'}</span>
              <span>Latest delivery {share(row.delivery_pct) ?? '—'}</span>
            </div>
          )}
        </>
      )}
    </article>
  )
}
