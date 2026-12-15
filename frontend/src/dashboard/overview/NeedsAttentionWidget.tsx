import { useMemo, useState } from 'react'
import { ArrowRight, ArrowUpRight, Filter } from 'lucide-react'
import { Link } from '../ui'
import { stockPath } from '../context'
import { usePersonal } from '../personalStore'
import { change, count, rank, valid, volumeMultiple } from '../format'
import { href } from '../paths'
import { missingRisk, type Row } from '../selectors'
import type { Cohort } from '../types'
import { WidgetHeading } from './WidgetHeading'

type Category = 'all' | 'watched' | 'anomalies' | 'shifts' | 'data'

type AttentionItem = {
  id: string
  category: Exclude<Category, 'all'>
  symbol: string
  kind: 'Data review' | 'Model signal' | 'My Stock'
  reason: string
  metric: string
  row: Row
  to: string
}

export function NeedsAttentionWidget({
  cohort,
  rows,
  onSelectStock,
}: {
  cohort: Cohort
  rows: Row[]
  onSelectStock: (symbol: string) => void
}) {
  const { watch } = usePersonal()
  const [cat, setCat] = useState<Category>('all')
  const [menuOpen, setMenuOpen] = useState<boolean>(false)
  const [expandedId, setExpandedId] = useState<string | null>(null)
  const watchSet = useMemo(() => new Set(watch.map((h) => h.symbol)), [watch])

  const allItems = useMemo(() => {
    const items: AttentionItem[] = []
    const seen = new Set<string>()

    const dataRows = rows
      .filter((r) => r.volatility_warning || missingRisk(r) || r.missing_lookback)
      .sort((a, b) => Number(watchSet.has(b.symbol)) - Number(watchSet.has(a.symbol)))
    for (const r of dataRows) {
      const isWatched = watchSet.has(r.symbol)
      items.push({
        id: `data-${r.symbol}`,
        category: isWatched ? 'watched' : 'data',
        symbol: r.symbol,
        kind: isWatched ? 'My Stock' : 'Data review',
        reason: r.volatility_warning
          ? `Split/action boundary (${r.volatility_warning.action_date})`
          : r.missing_lookback
            ? 'Insufficient lookback history'
            : 'Missing risk estimate',
        metric: r.volatility_warning ? 'Withheld' : 'Incomplete',
        row: r,
        to: stockPath(r.symbol) + '?universe=' + cohort,
      })
      seen.add(r.symbol)
    }

    for (const r of rows) {
      if (!watchSet.has(r.symbol) || seen.has(r.symbol)) continue
      if (r.breakout_watch) {
        items.push({
          id: `watch-vol-${r.symbol}`,
          category: 'watched',
          symbol: r.symbol,
          kind: 'My Stock',
          reason: 'Unusual volume · low high-delivery prob',
          metric: valid(r.volume_ratio) ? `${volumeMultiple(r.volume_ratio, 1)} vol` : 'Flagged',
          row: r,
          to: stockPath(r.symbol) + '?universe=' + cohort,
        })
        seen.add(r.symbol)
      }
    }

    const shiftRows = rows
      .filter(
        (r) =>
          !r.volatility_warning &&
          !seen.has(r.symbol) &&
          valid(r.daily_rms_return) &&
          valid(r.vol_20d) &&
          r.vol_20d > 0 &&
          r.daily_rms_return - r.vol_20d > 0.004,
      )
      .sort((a, b) => b.daily_rms_return! - b.vol_20d! - (a.daily_rms_return! - a.vol_20d!))
      .slice(0, 6)
    for (const r of shiftRows) {
      const diffPts = ((r.daily_rms_return! - r.vol_20d!) * 100).toFixed(2)
      items.push({
        id: `shift-${r.symbol}`,
        category: 'shifts',
        symbol: r.symbol,
        kind: 'Model signal',
        reason: 'Expected vol above 20D realized',
        metric: `+${diffPts} pts`,
        row: r,
        to: stockPath(r.symbol) + '?universe=' + cohort,
      })
      seen.add(r.symbol)
    }

    const anomRows = rows
      .filter((r) => r.breakout_watch && !seen.has(r.symbol))
      .sort((a, b) => (b.volume_ratio ?? 0) - (a.volume_ratio ?? 0))
      .slice(0, 6)
    for (const r of anomRows) {
      items.push({
        id: `anom-${r.symbol}`,
        category: 'anomalies',
        symbol: r.symbol,
        kind: 'Model signal',
        reason: `Low high-delivery prob (${
          valid(r.settlement_delivery_probability)
            ? `${(r.settlement_delivery_probability * 100).toFixed(0)}%`
            : '—'
        })`,
        metric: valid(r.volume_ratio) ? `${volumeMultiple(r.volume_ratio, 1)} vol` : 'Flagged',
        row: r,
        to: stockPath(r.symbol) + '?universe=' + cohort,
      })
    }

    return items
  }, [rows, watchSet, cohort])

  const counts = {
    all: allItems.length,
    watched: allItems.filter((i) => i.category === 'watched').length,
    anomalies: allItems.filter((i) => i.category === 'anomalies').length,
    shifts: allItems.filter((i) => i.category === 'shifts').length,
    data: allItems.filter((i) => i.category === 'data' || i.kind === 'Data review').length,
  }

  const visible = useMemo(() => {
    if (cat === 'all') {
      const pick = (c: Exclude<Category, 'all'>, n: number) => allItems.filter((i) => i.category === c).slice(0, n)
      const mixed = [...pick('watched', 2), ...pick('data', 2), ...pick('anomalies', 2), ...pick('shifts', 2)]
      return (mixed.length ? mixed : allItems).slice(0, 5)
    }
    if (cat === 'data') return allItems.filter((i) => i.category === 'data' || i.kind === 'Data review').slice(0, 5)
    return allItems.filter((i) => i.category === cat).slice(0, 5)
  }, [cat, allItems])

  const categoryTotal =
    cat === 'all'
      ? allItems.length
      : cat === 'data'
        ? counts.data
        : allItems.filter((i) => i.category === cat).length

  const viewAllHref =
    cat === 'data'
      ? href('/stocks', { universe: cohort, preset: 'missing', view: 'Risk' })
      : cat === 'anomalies'
        ? href('/stocks', { universe: cohort, view: 'Activity' })
        : href('/stocks', { universe: cohort, view: 'Risk' })

  const catLabels: Record<Category, string> = {
    all: `All (${count(counts.all)})`,
    watched: `Watched (${count(counts.watched)})`,
    anomalies: `Anomalies (${count(counts.anomalies)})`,
    shifts: `Vol shifts (${count(counts.shifts)})`,
    data: `Data (${count(counts.data)})`,
  }

  return (
    <article className="sr-card sr-card-neutral" aria-label="Market Observations">
      <WidgetHeading
        line1="MARKET"
        line2="OBSERVATIONS"
        right={
          <div style={{ display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <div className="sr-popover-wrap">
              <button
                type="button"
                className="sr-foot-link"
                onClick={() => setMenuOpen((v) => !v)}
                aria-expanded={menuOpen}
              >
                <Filter size={12} /> {catLabels[cat]}
              </button>
              {menuOpen && (
                <div className="sr-popover-panel" style={{ width: 190 }} role="menu" aria-label="Observation category">
                  {(Object.keys(catLabels) as Category[]).map((key) => (
                    <button
                      key={key}
                      type="button"
                      className={`sr-compact-btn${cat === key ? ' active' : ''}`}
                      style={{ justifyContent: 'flex-start' }}
                      onClick={() => {
                        setCat(key)
                        setMenuOpen(false)
                      }}
                    >
                      {catLabels[key]}
                    </button>
                  ))}
                </div>
              )}
            </div>
            <Link
              href={href('/stocks', { universe: cohort, preset: 'missing', view: 'Risk' })}
              className="sr-icon-btn"
              aria-label="Open Screener observations"
            >
              <ArrowUpRight size={15} />
            </Link>
          </div>
        }
      />

      <div style={{ display: 'flex', flexDirection: 'column' }}>
        {visible.length === 0 ? (
          <div className="sr-ed-subline" style={{ padding: '12px 0' }}>
            No observations in this category for the current universe.
          </div>
        ) : (
          visible.map((item) => {
            const isExp = expandedId === item.id
            return (
              <div key={item.id} style={{ borderBottom: '1px solid var(--sr-line-neutral)' }}>
                <div
                  style={{
                    display: 'grid',
                    gridTemplateColumns: 'minmax(0, 1fr) auto auto',
                    alignItems: 'center',
                    gap: 10,
                    padding: '10px 2px',
                  }}
                >
                  <button
                    type="button"
                    style={{
                      border: 'none',
                      background: 'transparent',
                      padding: 0,
                      textAlign: 'left',
                      cursor: 'pointer',
                      minHeight: 0,
                      color: 'inherit',
                      display: 'flex',
                      flexDirection: 'column',
                      alignItems: 'flex-start',
                    }}
                    onClick={() => {
                      onSelectStock(item.symbol)
                      setExpandedId(isExp ? null : item.id)
                    }}
                  >
                    <div style={{ display: 'flex', alignItems: 'baseline', gap: 8 }}>
                      <strong style={{ fontSize: 13 }}>{item.symbol}</strong>
                      <span
                        style={{
                          fontSize: 10.5,
                          fontWeight: 700,
                          padding: '1px 6px',
                          borderRadius: 999,
                          background:
                            item.kind === 'Data review'
                              ? 'rgba(217, 119, 6, 0.14)'
                              : item.kind === 'My Stock'
                                ? 'rgba(14, 159, 110, 0.14)'
                                : 'rgba(59, 102, 245, 0.12)',
                          color:
                            item.kind === 'Data review'
                              ? 'var(--warning)'
                              : item.kind === 'My Stock'
                                ? 'var(--positive)'
                                : 'var(--text-muted)',
                        }}
                      >
                        {item.kind === 'Data review' ? 'Data quality' : item.kind}
                      </span>
                    </div>
                    <span style={{ fontSize: 12, color: 'var(--text-secondary)' }}>{item.reason}</span>
                  </button>

                  <span className="sr-tabular" style={{ fontSize: 12.5, fontWeight: 700 }}>
                    {item.metric}
                  </span>

                  <Link href={item.to} className="sr-mini-btn" aria-label={`Open ${item.symbol}`}>
                    <ArrowUpRight size={13} />
                  </Link>
                </div>

                {isExp && (
                  <div
                    style={{
                      padding: '0 2px 10px',
                      display: 'flex',
                      flexWrap: 'wrap',
                      gap: 14,
                      fontSize: 11.5,
                      color: 'var(--text-muted)',
                    }}
                  >
                    <span>Rank: {rank(item.row.rank)}</span>
                    <span>
                      Daily RMS:{' '}
                      {valid(item.row.daily_rms_return) ? `±${(item.row.daily_rms_return * 100).toFixed(2)}%` : '—'}
                    </span>
                    <span>21D Downside: {change(item.row.raw_return_floor) ?? '—'}</span>
                  </div>
                )}
              </div>
            )
          })
        )}
      </div>

      <div className="sr-foot-action">
        <span className="sr-foot-meta">
          Showing {count(visible.length)} of {count(categoryTotal)} observations
        </span>
        <Link href={viewAllHref} className="sr-foot-link">
          View all <ArrowRight size={12} />
        </Link>
      </div>
    </article>
  )
}
