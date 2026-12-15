import { Plus } from 'lucide-react'
import { WatchlistHeading } from '../WatchlistHeading'
import type { WatchlistEntry } from '../useWatchlistData'
import type { PortfolioExposure } from '../../portfolioExposure'
import { cleanName, wholeInr } from '../../format'

type Props = {
  entries: WatchlistEntry[]
  availableAnalyticsCount: number
  exposure: PortfolioExposure
  selectedSymbol: string | null
  onSelectSymbol: (symbol: string) => void
  onOpenAddModal: () => void
  onGoToPositions: () => void
}

export function WatchlistOverviewCard({
  entries,
  availableAnalyticsCount,
  exposure,
  selectedSymbol,
  onSelectSymbol,
  onOpenAddModal,
  onGoToPositions,
}: Props) {
  return (
    <article className="wl-card wl-card--warm wl-col-6" aria-label="Watchlist Overview">
      <WatchlistHeading
        line1="WATCHLIST"
        line2="OVERVIEW"
        right={
          <button type="button" className="wl-btn-secondary" onClick={onOpenAddModal}>
            <Plus size={14} /> Add
          </button>
        }
      />
      <div style={{ display: 'flex', alignItems: 'baseline', gap: 14 }}>
        <span className="wl-hero-num wl-num">{entries.length}</span>
        <span className="wl-meta-note">
          watched stocks · {availableAnalyticsCount}/{entries.length} with active risk models
        </span>
      </div>
      <div className="wl-monograms" aria-label="Watched stock identities">
        {entries.slice(0, 18).map((e) => (
          <button
            key={e.holding.symbol}
            type="button"
            className={`wl-monogram ${selectedSymbol === e.holding.symbol ? 'is-selected' : ''}`}
            onClick={() => onSelectSymbol(e.holding.symbol)}
            title={cleanName(e.row?.name ?? e.holding.symbol)}
          >
            {e.holding.symbol}
          </button>
        ))}
        {entries.length > 18 && <span className="wl-pill">+{entries.length - 18} more</span>}
      </div>
      {exposure.sizedCount === 0 ? (
        <div className="wl-meta-note" style={{ marginTop: 'auto', display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
          <span>No position sizes configured yet.</span>
          <button type="button" className="wl-btn-secondary" onClick={onGoToPositions} style={{ padding: '5px 10px', fontSize: 12 }}>
            Size positions →
          </button>
        </div>
      ) : (
        <div className="wl-meta-note wl-num" style={{ marginTop: 'auto' }}>
          {exposure.sizedCount} sized positions · {wholeInr(exposure.totalValue)} tracked
        </div>
      )}
    </article>
  )
}
