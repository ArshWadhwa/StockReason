import { RotateCcw } from 'lucide-react'
import { WatchlistHeading } from '../WatchlistHeading'
import type { RiskFilter } from '../OverviewWorkspace'

type Dist = {
  calm: number
  normal: number
  turbulent: number
  unavailable: number
  total: number
}

type Props = {
  dist: Dist
  riskFilter: RiskFilter
  onChangeRiskFilter: (next: RiskFilter) => void
}

export function RiskDistributionCard({ dist, riskFilter, onChangeRiskFilter }: Props) {
  return (
    <article className="wl-card wl-card--lemon wl-col-6" aria-label="Watchlist Risk Distribution">
      <WatchlistHeading
        line1="WATCHLIST"
        line2="RISK DISTRIBUTION"
        right={
          riskFilter !== 'all' ? (
            <button type="button" className="wl-btn-secondary" onClick={() => onChangeRiskFilter('all')}>
              <RotateCcw size={13} /> Reset ({riskFilter})
            </button>
          ) : (
            <span className="wl-meta-note">Click a bar to filter watchlist</span>
          )
        }
      />
      <div className="wl-dist-cols" role="group" aria-label="Filter watchlist by volatility regime">
        {(
          [
            { id: 'calm', label: 'Calm', count: dist.calm, color: '#0f764a' },
            { id: 'normal', label: 'Normal', count: dist.normal, color: '#3b5bdb' },
            { id: 'turbulent', label: 'Turbulent', count: dist.turbulent, color: '#b42318' },
            { id: 'unavailable', label: 'Unavailable', count: dist.unavailable, color: '#6b7280' },
          ] as const
        ).map((col) => {
          const share = dist.total > 0 ? (col.count / dist.total) * 100 : 0
          const barH = dist.total > 0 ? Math.max(8, Math.round((col.count / dist.total) * 76)) : 8
          const active = riskFilter === col.id
          return (
            <button
              key={col.id}
              type="button"
              className={`wl-dist-col ${active ? 'is-active' : ''}`}
              aria-pressed={active}
              onClick={() => onChangeRiskFilter(active ? 'all' : col.id)}
            >
              <span className="wl-sub-num wl-num">{col.count}</span>
              <div className="wl-dist-bar-wrap">
                <div className="wl-dist-bar" style={{ height: `${barH}px`, background: col.color }} />
              </div>
              <span style={{ fontSize: 13, fontWeight: 700 }}>{col.label}</span>
              <span className="wl-meta-note wl-num">{share.toFixed(0)}%</span>
            </button>
          )
        })}
      </div>
    </article>
  )
}
