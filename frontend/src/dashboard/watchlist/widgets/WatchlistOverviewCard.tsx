import { WatchlistHeading } from '../WatchlistHeading'
import type { WatchlistEntry } from '../useWatchlistData'
import type { PortfolioExposure } from '../../portfolioExposure'
import { cleanName, dateText } from '../../format'

type Props = {
  entries: WatchlistEntry[]
  asOf: string | null
  availableAnalyticsCount: number
  exposure: PortfolioExposure
  selectedSymbol: string | null
  onSelectSymbol: (symbol: string) => void
  onGoToPositions: () => void
}

export function WatchlistOverviewCard({
  entries,
  asOf,
  availableAnalyticsCount,
  exposure,
  selectedSymbol,
  onSelectSymbol,
  onGoToPositions,
}: Props) {
  return (
    <article className="wl-card wl-card--warm wl-col-6" aria-label="Watchlist Overview">
      <WatchlistHeading
        line1="WATCHLIST"
        line2="OVERVIEW"
        right={asOf && <time className="wl-meta-note" dateTime={asOf}>{dateText(asOf)}</time>}
      />
      <div style={{ display: 'flex', alignItems: 'baseline', gap: 14 }}>
        <span className="wl-hero-num wl-num">{entries.length}</span>
        <span className="wl-meta-note">
          watched stocks · {availableAnalyticsCount}/{entries.length} with risk estimates
        </span>
      </div>
      <div className="wl-monograms" aria-label="Watched stock identities">
        {entries.slice(0, 18).map((e) => (
          <button
            key={e.holding.symbol}
            type="button"
            className={`wl-monogram ${selectedSymbol === e.holding.symbol ? 'is-selected' : ''}`}
            aria-pressed={selectedSymbol === e.holding.symbol}
            onClick={() => onSelectSymbol(e.holding.symbol)}
            title={cleanName(e.row?.name ?? e.analytics?.name ?? e.holding.symbol)}
          >
            {e.holding.symbol}
          </button>
        ))}
        {entries.length > 18 && <span className="wl-pill">+{entries.length - 18} more</span>}
      </div>
      <div className="wl-meta-note" style={{ marginTop: 'auto', display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
        <span>
          {exposure.sizedCount === 0
            ? 'No position sizes configured yet.'
            : `${exposure.sizedCount} of ${entries.length} positions sized.`}
        </span>
        <button type="button" className="wl-btn-secondary" onClick={onGoToPositions} style={{ padding: '5px 10px', fontSize: 12 }}>
          {exposure.sizedCount === 0 ? 'Size positions →' : 'Manage positions →'}
        </button>
      </div>
    </article>
  )
}
