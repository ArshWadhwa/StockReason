import { useMemo, useState } from 'react'
import { WatchlistHeading } from '../WatchlistHeading'
import type { WatchlistEntry } from '../useWatchlistData'
import { computeTreemapTiles, getPeriodReturn, type PeriodSessions } from '../watchlistMetrics'
import type { RiskFilter } from '../OverviewWorkspace'
import type { PortfolioExposure } from '../../portfolioExposure'
import { cleanName, signed } from '../../format'

function tileBackground(ret: number | null): { bg: string; fg: string } {
  if (ret === null) return { bg: 'var(--wl-surface-subtle)', fg: 'var(--wl-ink-muted)' }
  if (ret >= 0.08) return { bg: '#116944', fg: '#ffffff' }
  if (ret >= 0.02) return { bg: '#2c8c62', fg: '#ffffff' }
  if (ret > 0) return { bg: '#bfe3d0', fg: '#0d3b26' }
  if (ret === 0) return { bg: 'var(--wl-surface-subtle)', fg: 'var(--wl-ink)' }
  if (ret <= -0.08) return { bg: '#a6261c', fg: '#ffffff' }
  if (ret <= -0.02) return { bg: '#d04b3e', fg: '#ffffff' }
  return { bg: '#f4c7c2', fg: '#5a1610' }
}

type Props = {
  entries: WatchlistEntry[]
  exposure: PortfolioExposure
  posValueBySymbol: Map<string, PortfolioExposure['positions'][number]>
  asOf: string | null
  selectedSymbol: string | null
  onSelectSymbol: (symbol: string) => void
  period: PeriodSessions
  onChangePeriod: (p: PeriodSessions) => void
  riskFilter?: RiskFilter
}

export function PerformanceTreemapCard({
  entries,
  exposure,
  posValueBySymbol,
  asOf,
  selectedSymbol,
  onSelectSymbol,
  period,
  onChangePeriod,
  riskFilter = 'all',
}: Props) {
  const [treemapMode, setTreemapMode] = useState<'equal' | 'capital'>('equal')
  const [hoveredTile, setHoveredTile] = useState<string | null>(null)

  const treemapTiles = useMemo(() => {
    const items = entries.map((e) => {
      const pos = posValueBySymbol.get(e.holding.symbol)
      const weight = treemapMode === 'capital' && exposure.sizedCount > 0 ? pos?.value ?? 0 : 1
      return { symbol: e.holding.symbol, weight }
    })
    return computeTreemapTiles(items)
  }, [entries, treemapMode, exposure.sizedCount, posValueBySymbol])

  return (
    <article className="wl-card wl-col-6" aria-label="Watchlist Performance">
      <WatchlistHeading
        line1="WATCHLIST"
        line2="PERFORMANCE"
        right={
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
            <div className="wl-seg" role="tablist" aria-label="Trailing sessions">
              {([1, 5, 21, 63, 126] as PeriodSessions[]).map((p) => (
                <button
                  key={p}
                  type="button"
                  role="tab"
                  aria-selected={period === p}
                  onClick={() => onChangePeriod(p)}
                >
                  {p}D
                </button>
              ))}
            </div>
            {exposure.sizedCount > 0 && (
              <div className="wl-seg" role="tablist" aria-label="Tile weighting">
                <button
                  type="button"
                  role="tab"
                  aria-selected={treemapMode === 'equal'}
                  onClick={() => setTreemapMode('equal')}
                >
                  Equal
                </button>
                <button
                  type="button"
                  role="tab"
                  aria-selected={treemapMode === 'capital'}
                  onClick={() => setTreemapMode('capital')}
                >
                  Capital
                </button>
              </div>
            )}
          </div>
        }
      />
      <div className="wl-treemap" role="group" aria-label="Historical return treemap">
        {treemapTiles.map((tile) => {
          const entry = entries.find((e) => e.holding.symbol === tile.symbol)
          const ret = getPeriodReturn(entry?.row, entry?.analytics, period)
          const { bg, fg } = tileBackground(ret)
          const showName = tile.w > 0.24 && tile.h > 0.28
          const isSel = selectedSymbol === tile.symbol
          return (
            <button
              key={tile.symbol}
              type="button"
              className={`wl-treemap-tile ${isSel ? 'is-selected' : ''}`}
              style={{
                left: `${tile.x * 100}%`,
                top: `${tile.y * 100}%`,
                width: `${tile.w * 100}%`,
                height: `${tile.h * 100}%`,
                background: bg,
                color: fg,
              }}
              onMouseEnter={() => setHoveredTile(tile.symbol)}
              onMouseLeave={() => setHoveredTile((h) => (h === tile.symbol ? null : h))}
              onClick={() => onSelectSymbol(tile.symbol)}
              aria-label={`${tile.symbol}: ${ret !== null ? signed(ret) : 'Unavailable'} over ${period} trading sessions`}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'baseline', gap: 6, width: '100%' }}>
                <strong style={{ fontSize: tile.w < 0.16 ? 11.5 : 13.5 }}>{tile.symbol}</strong>
                {showName && (
                  <span style={{ fontSize: 11, opacity: 0.85, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                    {cleanName(entry?.row?.name ?? '')}
                  </span>
                )}
              </div>
              <span className="wl-num" style={{ fontSize: tile.w < 0.16 ? 13 : 18, fontWeight: 700 }}>
                {ret !== null ? signed(ret) : '—'}
              </span>
            </button>
          )
        })}
      </div>
      <div className="wl-meta-note" style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8 }}>
        <span>
          {riskFilter !== 'all' && (
            <span className="wl-pill" style={{ marginRight: 8 }}>
              Filtered: {riskFilter} ({entries.length})
            </span>
          )}
          Trailing {period} trading {period === 1 ? 'session' : 'sessions'} ·{' '}
          {treemapMode === 'capital' && exposure.sizedCount > 0 ? 'Area weighted by configured capital' : 'Equal tile area'}
        </span>
        {hoveredTile && (
          <strong className="wl-num">
            {hoveredTile}:{' '}
            {(() => {
              const e = entries.find((x) => x.holding.symbol === hoveredTile)
              const r = getPeriodReturn(e?.row, e?.analytics, period)
              return `${r !== null ? signed(r) : 'Unavailable'} (as of ${e?.row?.close_date ?? asOf ?? '—'})`
            })()}
          </strong>
        )}
      </div>
    </article>
  )
}
