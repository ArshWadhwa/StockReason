import { useMemo, useState } from 'react'
import { count, dateText, ordinal } from '../format'
import type { Stock } from '../types'
import { StockHeading } from './StockHeading'

export function RankTrajectoryCard({ data }: { data: Stock }) {
  const [hoverIdx, setHoverIdx] = useState<number | null>(null)

  const validRanks = useMemo(() => {
    return data.history.filter(
      (r) => !data.rank_history_warning_from || r.date < data.rank_history_warning_from,
    )
  }, [data.history, data.rank_history_warning_from])

  const recentRanks = useMemo(() => validRanks.slice(-24), [validRanks])
  const latest = recentRanks.at(-1)
  const previous = recentRanks.length >= 2 ? recentRanks[recentRanks.length - 2] : undefined
  const activeIdx =
    hoverIdx !== null && hoverIdx >= 0 && hoverIdx < recentRanks.length
      ? hoverIdx
      : Math.max(0, recentRanks.length - 1)
  const inspected = recentRanks[activeIdx]

  const W = 340
  const H = 164
  const padL = 12
  const padR = 36
  const padT = 12
  const padB = 22
  const plotW = W - padL - padR
  const plotH = H - padT - padB
  const n = recentRanks.length
  const xOf = (i: number) => (n <= 1 ? padL + plotW / 2 : padL + (i / (n - 1)) * plotW)
  const yOf = (pct: number) => padT + ((100 - Math.max(0, Math.min(100, pct))) / 100) * plotH

  const linePts = recentRanks.map((r, i) => `${xOf(i).toFixed(1)},${yOf(r.percentile).toFixed(1)}`).join(' ')

  return (
    <article className="st-card st-surf-misty st-span-6" aria-label="Rank Trajectory">
      <StockHeading
        line1="RANK"
        line2="TRAJECTORY"
        right={
          <span style={{ fontSize: 11, fontWeight: 700, color: 'var(--card-muted)' }}>
            {recentRanks.length} saved obs.
          </span>
        }
      />

      {!recentRanks.length ? (
        <div>
          <div className="st-sec-num">No verified ranks</div>
          <p className="st-subline" style={{ marginTop: 6 }}>
            No saved rank observations are available outside the review window.
          </p>
        </div>
      ) : recentRanks.length === 1 ? (
        <div>
          <div className="st-sec-num">#{count(latest?.rank)} / {count(latest?.size)}</div>
          <p className="st-subline">{dateText(latest?.date, true)} · Rank movement requires a second snapshot from the same model release.</p>
        </div>
      ) : (
        <>
          <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', gap: 12 }}>
            <div>
              <div style={{ fontSize: 11, color: 'var(--card-muted)', textTransform: 'uppercase' }}>
                {inspected ? dateText(inspected.date, true) : 'Latest'}
              </div>
              <div className="st-sec-num" style={{ fontSize: 30 }}>
                #{count(inspected?.rank)}
                <span style={{ fontSize: 14, fontWeight: 600, color: 'var(--card-muted)' }}>
                  {' '}
                  / {count(inspected?.size)}
                </span>
              </div>
            </div>
            <div style={{ textAlign: 'right' }}>
              <div style={{ fontSize: 11, color: 'var(--card-muted)', textTransform: 'uppercase' }}>
                Previous saved
              </div>
              <div style={{ fontSize: 16, fontWeight: 700, color: 'var(--card-ink)' }}>
                {previous ? `#${count(previous.rank)} (${ordinal(previous.percentile)})` : '—'}
              </div>
            </div>
          </div>

          <svg viewBox={`0 0 ${W} ${H}`} style={{ width: '100%', height: 'auto', display: 'block' }} aria-label="Saved rank percentile trajectory">
            {/* Quintile Bands */}
            {[0, 20, 40, 60, 80].map((band, idx) => (
              <rect
                key={band}
                x={padL}
                y={yOf(band + 20)}
                width={plotW}
                height={plotH / 5}
                fill="var(--card-ink)"
                opacity={idx % 2 === 0 ? 0.045 : 0.015}
              />
            ))}

            {[0, 20, 40, 60, 80, 100].map((tick) => (
              <text key={tick} x={W - 4} y={yOf(tick) + 3} textAnchor="end" fontSize="9.5" fill="var(--card-muted)">
                {tick}%
              </text>
            ))}

            {/* Discrete Dashed Connector */}
            {recentRanks.length > 1 && (
              <polyline
                fill="none"
                stroke="var(--card-ink)"
                strokeWidth="1.6"
                strokeDasharray="3 3"
                opacity={0.7}
                points={linePts}
              />
            )}

            {/* Editorial Pillars + Dotted Observations */}
            {recentRanks.map((r, i) => {
              const cx = xOf(i)
              const cy = yOf(r.percentile)
              const isSel = i === activeIdx
              return (
                <g
                  key={r.date}
                  style={{ cursor: 'pointer' }}
                  onMouseEnter={() => setHoverIdx(i)}
                  onClick={() => setHoverIdx(i)}
                >
                  <line
                    x1={cx}
                    x2={cx}
                    y1={cy}
                    y2={padT + plotH}
                    stroke="var(--card-ink)"
                    strokeWidth={isSel ? '3' : '2'}
                    opacity={isSel ? 0.45 : 0.16}
                  />
                  <circle
                    cx={cx}
                    cy={cy}
                    r={isSel ? 5 : 3.2}
                    fill={isSel ? 'var(--card-ink)' : 'var(--st-surf-misty)'}
                    stroke="var(--card-ink)"
                    strokeWidth="1.8"
                  />
                </g>
              )
            })}

            <text x={padL} y={H - 4} fontSize="10" fill="var(--card-muted)">
              {dateText(recentRanks[0].date, true)}
            </text>
            <text x={padL + plotW} y={H - 4} textAnchor="end" fontSize="10" fill="var(--card-muted)">
              {dateText(latest?.date, true)}
            </text>
          </svg>

          <p className="st-subline">
            {data.rank_history_warning_from
              ? `Pre-split saved ranks shown before ${dateText(data.rank_history_warning_from)}. Dashed line connects discrete observations.`
              : 'Higher percentile is stronger. Dashed line connects genuine saved observations without interpolation.'}
          </p>
        </>
      )}
    </article>
  )
}
