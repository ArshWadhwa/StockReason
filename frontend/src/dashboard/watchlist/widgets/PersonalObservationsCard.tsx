import { useMemo, useState } from 'react'
import { WatchlistHeading } from '../WatchlistHeading'
import type { buildPersonalObservations } from '../watchlistMetrics'

type Props = {
  observations: ReturnType<typeof buildPersonalObservations>
  selectedSymbol: string | null
  onSelectSymbol: (symbol: string) => void
}

export function PersonalObservationsCard({ observations, selectedSymbol, onSelectSymbol }: Props) {
  const [obsFilter, setObsFilter] = useState<'all' | 'risk' | 'movers'>('all')

  const filteredObservations = useMemo(() => {
    if (obsFilter === 'all') return observations
    return observations
      .map((g) => ({
        ...g,
        items: g.items.filter((it) =>
          obsFilter === 'risk'
            ? ['data_quality', 'liquidity', 'model_disagreement'].includes(it.kind)
            : ['rank_move', 'volume_delivery', 'ownership_shift'].includes(it.kind),
        ),
      }))
      .filter((g) => g.items.length > 0)
  }, [observations, obsFilter])

  return (
    <article className="wl-card wl-card--peach wl-col-6" aria-label="Personal Observations">
      <WatchlistHeading
        line1="PERSONAL"
        line2="OBSERVATIONS"
        right={
          <div className="wl-seg" role="tablist" aria-label="Filter observations">
            {(['all', 'risk', 'movers'] as const).map((f) => (
              <button
                key={f}
                type="button"
                role="tab"
                aria-selected={obsFilter === f}
                onClick={() => setObsFilter(f)}
              >
                {f === 'all' ? 'All' : f === 'risk' ? 'Risk & Data' : 'Movers'}
              </button>
            ))}
          </div>
        }
      />
      <div style={{ display: 'flex', flexDirection: 'column', gap: 10, maxHeight: 300, overflowY: 'auto' }}>
        {filteredObservations.length === 0 ? (
          <div className="wl-meta-note">No noteworthy anomalies or shifts detected for the current filter.</div>
        ) : (
          filteredObservations.map((group) => (
            <div
              key={group.symbol}
              style={{
                background: 'var(--wl-surface)',
                borderRadius: 12,
                padding: '10px 12px',
                border: selectedSymbol === group.symbol ? '1.5px solid var(--wl-ink)' : '1px solid var(--wl-border)',
                display: 'flex',
                flexDirection: 'column',
                gap: 6,
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                <button
                  type="button"
                  onClick={() => onSelectSymbol(group.symbol)}
                  style={{
                    background: 'none',
                    border: 'none',
                    padding: 0,
                    fontWeight: 700,
                    fontSize: 13.5,
                    color: 'var(--wl-ink)',
                    cursor: 'pointer',
                  }}
                >
                  {group.symbol}
                </button>
                <span className="wl-meta-note">{group.asOf ?? 'Latest'}</span>
              </div>
              {group.items.map((it, idx) => (
                <div key={idx} style={{ display: 'flex', justifyContent: 'space-between', gap: 8, fontSize: 12.5 }}>
                  <span style={{ color: 'var(--wl-ink-muted)' }}>
                    <strong style={{ color: 'var(--wl-ink)' }}>{it.title}:</strong> {it.detail}
                  </span>
                  <span className="wl-pill wl-num" style={{ flexShrink: 0, height: 'fit-content' }}>
                    {it.supportingValue}
                  </span>
                </div>
              ))}
            </div>
          ))
        )}
      </div>
    </article>
  )
}
