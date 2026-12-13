import { useId, useState } from 'react'
import { count, fixed, pct, valid } from './format'
import { Empty } from './ui'
import type { Value } from './types'

export type BarEntry = { label: string; values: Value[] }
export function Bars({
  rows,
  names,
  label,
  mode = 'decimal',
  mean,
}: {
  rows: BarEntry[]
  names: string[]
  label: string
  mode?: 'count' | 'percent' | 'decimal'
  mean?: Value
}) {
  const id = useId().replaceAll(':', '')
  const [selected, setSelected] = useState<{ key: string; text: string } | null>(null)
  const values = rows.flatMap((r) => r.values).filter(valid)
  if (!values.length)
    return <Empty title="No chart values" detail="The selected series has no comparable observations." />
  const metrics = valid(mean) ? [...values, mean] : values
  const lo = Math.min(0, ...metrics)
  const hi = Math.max(0, ...metrics)
  const step = (hi - lo || 1) / 4
  const bottom = 204,
    top = 24,
    left = 54,
    right = 674
  const y = (value: number) => bottom - ((value - lo) / (hi - lo || 1)) * (bottom - top)
  const group = (right - left) / rows.length
  const thickness = Math.min(38, group / (names.length + 1))
  const format = mode === 'percent' ? pct : mode === 'count' ? count : (a: number) => fixed(a, 3)
  return (
    <div className="sr-chart">
      <svg className="sr-bars" viewBox="0 0 704 247" role="img" aria-label={label}>
        <defs>
          <pattern id={id} width="6" height="6" patternUnits="userSpaceOnUse">
            <path d="M-2 2L2 -2M0 6L6 0M4 8L8 4" className="sr-hatch" />
          </pattern>
        </defs>
        {[0, 1, 2, 3, 4].map((i) => {
          const v = lo + step * i
          return (
            <g key={i}>
              <line x1={left} x2={right} y1={y(v)} y2={y(v)} className="sr-grid" />
              <text x={left - 9} y={y(v) + 4} textAnchor="end">
                {format(v)}
              </text>
            </g>
          )
        })}
        <line x1={left} x2={right} y1={y(0)} y2={y(0)} className="sr-zero" />
        {rows.map(({ label: groupLabel, values: series }, index) => (
          <g key={groupLabel}>
            {series.map((value, j) => {
              const x =
                left + group * (index + 0.5) + (j - (names.length - 1) / 2) * thickness - (thickness - 3) / 2
              const key = groupLabel + j
              const message =
                groupLabel + ' · ' + names[j] + ' · ' + (valid(value) ? format(value) : 'Unavailable')
              return (
                valid(value) && (
                  <g
                    key={key}
                    tabIndex={0}
                    role="img"
                    aria-label={message}
                    onMouseEnter={() => setSelected({ key, text: message })}
                    onMouseLeave={() => setSelected(null)}
                    onFocus={() => setSelected({ key, text: message })}
                    onBlur={() => setSelected(null)}
                  >
                    <title>{message}</title>
                    <rect
                      x={x}
                      y={Math.min(y(value), y(0))}
                      width={thickness - 3}
                      height={Math.max(1, Math.abs(y(value) - y(0)))}
                      className={j === 0 ? 'sr-bar-primary' : 'sr-bar-secondary'}
                    />
                    {j > 0 && (
                      <rect
                        x={x}
                        y={Math.min(y(value), y(0))}
                        width={thickness - 3}
                        height={Math.max(1, Math.abs(y(value) - y(0)))}
                        fill={'url(#' + id + ')'}
                      />
                    )}
                  </g>
                )
              )
            })}
            <text x={left + group * (index + 0.5)} y={bottom + 22} textAnchor="middle">
              {groupLabel}
            </text>
          </g>
        ))}
        {valid(mean) && (
          <line x1={left} x2={right} y1={y(mean)} y2={y(mean)} className="sr-mean">
            <title>Selected cohort mean {format(mean)}</title>
          </line>
        )}
      </svg>
      <div className="sr-chart-key">
        {names.map((name, i) => (
          <span key={name}>
            <i className={i ? 'sr-swatch striped' : 'sr-swatch'} />
            {name}
          </span>
        ))}
        {valid(mean) && (
          <span>
            <i className="sr-mean-key" />
            Selected cohort mean {format(mean)}
          </span>
        )}
        <output aria-live="polite">{selected?.text}</output>
      </div>
    </div>
  )
}
