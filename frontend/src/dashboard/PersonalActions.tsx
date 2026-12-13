import { GitCompareArrows, Star } from 'lucide-react'
import { useState } from 'react'
import { setCompare, usePersonal, toggleWatch, toggleCompare } from './personalStore'
import { Link } from './ui'
export function StockActions({
  symbol,
  compact = false,
  comparison = true,
}: {
  symbol: string
  compact?: boolean
  comparison?: boolean
}) {
  const state = usePersonal(),
    watched = state.watch.some((x) => x.symbol === symbol),
    pinned = state.compare.includes(symbol)
  return (
    <span className="stock-actions">
      <button
        type="button"
        className={compact ? 'icon' : ''}
        aria-pressed={watched}
        aria-label={(watched ? 'Remove from My Stocks: ' : 'Watch: ') + symbol}
        title={watched ? 'Remove from My Stocks' : 'Watch stock'}
        onClick={() => toggleWatch(symbol)}
      >
        <Star size={17} fill={watched ? 'currentColor' : 'none'} />
        {!compact && (watched ? 'Watching' : 'Watch')}
      </button>
      {comparison && (
        <button
          type="button"
          className={compact ? 'icon' : ''}
          title={pinned ? 'Remove comparison' : 'Pin for comparison'}
          aria-label={(pinned ? 'Remove comparison: ' : 'Compare: ') + symbol}
          aria-pressed={pinned}
          disabled={!pinned && state.compare.length === 4}
          onClick={() => toggleCompare(symbol)}
        >
          <GitCompareArrows size={17} />
          {!compact && (pinned ? 'In Compare' : 'Compare')}
        </button>
      )}
    </span>
  )
}
export function CompareTray() {
  const { compare } = usePersonal()
  const [mini, minimize] = useState(false)
  if (!compare.length) return null
  return (
    <aside className="compare-tray" aria-label="Comparison tray">
      <Link href="/compare">Compare {compare.length}/4 ↗</Link>
      {!mini && (
        <button aria-label="Clear comparisons" onClick={() => setCompare([])}>
          Clear ×
        </button>
      )}
      <button
        aria-label={mini ? 'Expand comparisons' : 'Minimize comparisons'}
        onClick={() => minimize(!mini)}
      >
        {mini ? '＋' : '−'}
      </button>
    </aside>
  )
}
