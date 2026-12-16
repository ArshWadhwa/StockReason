import { useMemo, useState } from 'react'
import { WatchlistHeading } from '../WatchlistHeading'
import type { WatchlistEntry } from '../useWatchlistData'

type Props = {
  entries: WatchlistEntry[]
  selectedSymbol: string | null
  onSelectSymbol: (symbol: string) => void
}

export function RankMovementCard({ entries, selectedSymbol, onSelectSymbol }: Props) {
  const [filter, setRankFilter] = useState<'all' | 'gainers' | 'decliners' | 'selected'>('all')
  const rankFilter = filter === 'selected' && !selectedSymbol ? 'all' : filter

  const rankTrajectories = useMemo(() => {
    const list = entries
      .map((e) => {
        const hist = (e.analytics?.rank_history ?? []).slice(-12)
        if (hist.length < 2 || e.row?.volatility_warning || e.analytics?.volatility_warning) return null
        const first = hist[0]
        const last = hist[hist.length - 1]
        const delta = first.rank - last.rank
        return { symbol: e.holding.symbol, hist, first, last, delta }
      })
      .filter((x): x is NonNullable<typeof x> => Boolean(x))

    if (rankFilter === 'selected' && selectedSymbol) return list.filter((x) => x.symbol === selectedSymbol)
    if (rankFilter === 'gainers') return [...list].filter((x) => x.delta > 0).sort((a, b) => b.delta - a.delta).slice(0, 6)
    if (rankFilter === 'decliners') return [...list].filter((x) => x.delta < 0).sort((a, b) => a.delta - b.delta).slice(0, 6)
    return list.slice(0, 10)
  }, [entries, rankFilter, selectedSymbol])

  if (!entries.some(({ row, analytics }) =>
    !row?.volatility_warning && !analytics?.volatility_warning && (analytics?.rank_history.length ?? 0) >= 2
  )) return null

  return (
    <article className="wl-card wl-card--mint wl-col-6" aria-label="Rank Movement">
      <WatchlistHeading
        line1="RANK"
        line2="MOVEMENT"
        right={
          <div className="wl-seg" role="tablist" aria-label="Rank trajectory filter">
            {(['all', 'gainers', 'decliners', 'selected'] as const).map((f) => (
              <button key={f} type="button" role="tab" aria-selected={rankFilter === f} disabled={f === 'selected' && !selectedSymbol} onClick={() => setRankFilter(f)}>
                {f === 'all' ? 'All' : f === 'gainers' ? 'Gainers' : f === 'decliners' ? 'Decliners' : 'Selected'}
              </button>
            ))}
          </div>
        }
      />
      {rankTrajectories.length === 0 ? (
        <p className="wl-meta-note">No rank movements match this filter.</p>
      ) : (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          {rankTrajectories.map((item) => {
            const isSel = selectedSymbol === item.symbol
            const w = 160
            const h = 28
            const d = item.hist
              .map((pt, i) => {
                const x = (i / Math.max(1, item.hist.length - 1)) * w
                const y = h - 4 - (pt.percentile / 100) * (h - 8)
                return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`
              })
              .join(' ')
            return (
              <button
                key={item.symbol}
                type="button"
                onClick={() => onSelectSymbol(item.symbol)}
                style={{
                  display: 'grid',
                  gridTemplateColumns: '84px 1fr auto',
                  alignItems: 'center',
                  gap: 10,
                  padding: '6px 10px',
                  borderRadius: 10,
                  background: 'var(--wl-surface)',
                  border: isSel ? '1.5px solid var(--wl-ink)' : '1px solid var(--wl-border)',
                  cursor: 'pointer',
                  color: 'var(--wl-ink)',
                  textAlign: 'left',
                }}
              >
                <strong style={{ fontSize: 12.5 }}>{item.symbol}</strong>
                <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 28 }} aria-hidden="true">
                  <path d={d} fill="none" stroke={item.delta >= 0 ? 'var(--wl-pos)' : 'var(--wl-neg)'} strokeWidth={2} strokeDasharray="3 2" />
                  {item.hist.map((pt, idx) => (
                    <circle
                      key={idx}
                      cx={(idx / Math.max(1, item.hist.length - 1)) * w}
                      cy={h - 4 - (pt.percentile / 100) * (h - 8)}
                      r={2.2}
                      fill="var(--wl-ink)"
                    />
                  ))}
                </svg>
                <span className="wl-num" style={{ fontSize: 12, fontWeight: 600 }}>
                  #{item.first.rank} → #{item.last.rank}{' '}
                  <span style={{ color: item.delta >= 0 ? 'var(--wl-pos)' : 'var(--wl-neg)' }}>
                    ({item.delta >= 0 ? `+${item.delta}` : item.delta})
                  </span>
                </span>
              </button>
            )
          })}
          <span className="wl-meta-note">
            Saved rank observations plotted by cohort percentile (higher = better relative rank). Discrete points are never interpolated.
          </span>
        </div>
      )}
    </article>
  )
}
