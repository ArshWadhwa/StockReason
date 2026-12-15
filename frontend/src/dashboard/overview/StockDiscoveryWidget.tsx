import { useState } from 'react'
import { ArrowUpRight } from 'lucide-react'
import { Link } from '../ui'
import { stockPath } from '../context'
import { change, cleanName, count, fixed, valid } from '../format'
import { href } from '../paths'
import { filterRows, type Row } from '../selectors'
import type { Pulse } from '../predictionTypes'
import type { Cohort } from '../types'

type CategoryKey = 'calmer' | 'climbers' | 'liquidity' | 'delivery' | 'vol_shift'

const categories: { key: CategoryKey; label: string }[] = [
  { key: 'calmer', label: 'Higher-ranked & calmer' },
  { key: 'climbers', label: 'Rank climbers' },
  { key: 'liquidity', label: 'Elevated liquidity impact' },
  { key: 'delivery', label: 'Unusual volume & delivery' },
  { key: 'vol_shift', label: 'Volatility shifts' },
]

export function StockDiscoveryWidget({
  cohort,
  rows,
  pulse,
}: {
  cohort: Cohort
  rows: Row[]
  pulse: Pulse | undefined
}) {
  const [cat, setCat] = useState<CategoryKey>('calmer')

  const rowMap = new Map(rows.map((r) => [r.symbol, r]))
  const calmerRows = filterRows(rows, new URLSearchParams({ universe: cohort, preset: 'calmer' }))
    .sort((a, b) => a.rank - b.rank)
    .slice(0, 5)

  const climberRows = (pulse?.movers.rank_up ?? [])
    .map((m) => ({ mover: m, row: rowMap.get(m.symbol) }))
    .slice(0, 5)

  const liquidityRows = rows
    .filter((r) => !r.volatility_warning && valid(r.liquidity_probability))
    .sort((a, b) => (b.liquidity_probability ?? 0) - (a.liquidity_probability ?? 0))
    .slice(0, 5)

  const deliveryRows = filterRows(rows, new URLSearchParams({ universe: cohort, preset: 'volume' }))
    .sort((a, b) => (b.volume_ratio ?? 0) - (a.volume_ratio ?? 0))
    .slice(0, 5)

  const volShiftRows = rows
    .filter((r) => !r.volatility_warning && valid(r.daily_rms_return) && valid(r.vol_20d) && r.vol_20d > 0)
    .sort((a, b) => Math.abs(b.daily_rms_return! - b.vol_20d!) - Math.abs(a.daily_rms_return! - a.vol_20d!))
    .slice(0, 5)

  const viewAllHref =
    cat === 'calmer'
      ? href('/stocks', { universe: cohort, preset: 'calmer' })
      : cat === 'climbers'
        ? href('/stocks', { universe: cohort, sort: 'rank_change', order: 'desc' })
        : cat === 'liquidity'
          ? href('/stocks', { universe: cohort, cost: '2', view: 'Risk' })
          : cat === 'delivery'
            ? href('/stocks', { universe: cohort, preset: 'volume', view: 'Activity' })
            : href('/stocks', { universe: cohort, view: 'Risk' })

  return (
    <article className="sr-widget sr-span-6 sr-discovery-widget" aria-label="Model-Driven Stock Discovery">
      <div className="sr-widget-head">
        <div>
          <h2 className="sr-widget-title">Model-Driven Stock Discovery</h2>
          <p className="sr-widget-sub">Documented screening presets &amp; cross-sectional movers</p>
        </div>
        <Link href={viewAllHref} className="sr-inline-action">
          View all <ArrowUpRight size={14} />
        </Link>
      </div>

      <div className="sr-discovery-tabs" role="tablist" aria-label="Discovery categories">
        {categories.map((c) => (
          <button
            key={c.key}
            type="button"
            role="tab"
            aria-selected={cat === c.key}
            className={cat === c.key ? 'active' : ''}
            onClick={() => setCat(c.key)}
          >
            {c.label}
          </button>
        ))}
      </div>

      <div className="sr-discovery-list">
        {cat === 'calmer' &&
          calmerRows.map((r) => (
            <Link key={r.symbol} href={stockPath(r.symbol) + '?universe=' + cohort} className="sr-disc-row">
              <div className="sr-disc-id">
                <strong>{r.symbol}</strong>
                <span>{r.name ? cleanName(r.name) : r.symbol}</span>
              </div>
              <div className="sr-disc-metrics">
                <span>
                  <small>Rank</small>
                  <strong>#{count(r.rank)}</strong>
                </span>
                <span>
                  <small>Daily RMS</small>
                  <strong>{valid(r.daily_rms_return) ? `±${(r.daily_rms_return * 100).toFixed(2)}%` : '—'}</strong>
                </span>
                <span>
                  <small>21D Downside</small>
                  <strong style={{ color: 'var(--danger)' }}>{change(r.raw_return_floor) ?? '—'}</strong>
                </span>
                <span>
                  <small>Liq prob</small>
                  <strong>{valid(r.liquidity_probability) ? `${(r.liquidity_probability * 100).toFixed(0)}%` : '—'}</strong>
                </span>
              </div>
            </Link>
          ))}

        {cat === 'climbers' &&
          climberRows.map(({ mover, row }) => (
            <Link key={mover.symbol} href={stockPath(mover.symbol) + '?universe=' + cohort} className="sr-disc-row">
              <div className="sr-disc-id">
                <strong>{mover.symbol}</strong>
                <span>{mover.name ? cleanName(mover.name) : mover.symbol}</span>
              </div>
              <div className="sr-disc-metrics">
                <span>
                  <small>Current rank</small>
                  <strong>{row ? `#${count(row.rank)}` : '—'}</strong>
                </span>
                <span>
                  <small>Rank move</small>
                  <strong style={{ color: 'var(--positive)' }}>+{count(Math.round(mover.value))}</strong>
                </span>
                <span>
                  <small>21D return</small>
                  <strong style={{ color: (row?.ret_21d ?? 0) >= 0 ? 'var(--positive)' : 'var(--danger)' }}>
                    {row ? change(row.ret_21d) ?? '—' : '—'}
                  </strong>
                </span>
              </div>
            </Link>
          ))}

        {cat === 'liquidity' &&
          liquidityRows.map((r) => {
            const p = (r.liquidity_probability ?? 0) * 100
            return (
              <Link key={r.symbol} href={stockPath(r.symbol) + '?universe=' + cohort} className="sr-disc-row">
                <div className="sr-disc-id">
                  <strong>{r.symbol}</strong>
                  <span>{r.name ? cleanName(r.name) : r.symbol}</span>
                </div>
                <div className="sr-disc-bar-metric">
                  <div className="sr-disc-bar-track">
                    <span style={{ width: `${Math.min(100, p)}%`, background: 'var(--warning)' }} />
                  </div>
                  <strong className="sr-tabular">{p.toFixed(1)}% impact prob</strong>
                </div>
              </Link>
            )
          })}

        {cat === 'delivery' &&
          deliveryRows.map((r) => (
            <Link key={r.symbol} href={stockPath(r.symbol) + '?universe=' + cohort} className="sr-disc-row">
              <div className="sr-disc-id">
                <strong>{r.symbol}</strong>
                <span>{r.name ? cleanName(r.name) : r.symbol}</span>
              </div>
              <div className="sr-disc-metrics">
                <span>
                  <small>Rel volume</small>
                  <strong style={{ color: 'var(--warning)' }}>
                    {valid(r.volume_ratio) ? `${fixed(r.volume_ratio, 1)}×` : '—'}
                  </strong>
                </span>
                <span>
                  <small>High-deliv prob</small>
                  <strong>
                    {valid(r.settlement_delivery_probability)
                      ? `${(r.settlement_delivery_probability * 100).toFixed(1)}%`
                      : '—'}
                  </strong>
                </span>
              </div>
            </Link>
          ))}

        {cat === 'vol_shift' &&
          volShiftRows.map((r) => {
            const diff = (r.daily_rms_return! - r.vol_20d!) * 100
            return (
              <Link key={r.symbol} href={stockPath(r.symbol) + '?universe=' + cohort} className="sr-disc-row">
                <div className="sr-disc-id">
                  <strong>{r.symbol}</strong>
                  <span>{r.name ? cleanName(r.name) : r.symbol}</span>
                </div>
                <div className="sr-disc-metrics">
                  <span>
                    <small>Expected RMS</small>
                    <strong>±{(r.daily_rms_return! * 100).toFixed(2)}%</strong>
                  </span>
                  <span>
                    <small>20D realized</small>
                    <strong>±{(r.vol_20d! * 100).toFixed(2)}%</strong>
                  </span>
                  <span>
                    <small>Spread</small>
                    <strong style={{ color: diff >= 0 ? 'var(--warning)' : 'var(--positive)' }}>
                      {diff >= 0 ? `+${diff.toFixed(2)}` : diff.toFixed(2)} pts
                    </strong>
                  </span>
                </div>
              </Link>
            )
          })}
      </div>
    </article>
  )
}
