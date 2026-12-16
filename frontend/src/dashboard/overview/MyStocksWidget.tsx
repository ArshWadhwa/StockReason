import { useEffect, useRef, useState } from 'react'
import { ArrowRight, ArrowUpRight, Bookmark, GitCompareArrows, Undo2 } from 'lucide-react'
import { Link } from '../ui'
import { useData } from '../client'
import { stockPath } from '../context'
import { toggleCompare, toggleWatch, usePersonal } from '../personalStore'
import { usePortfolioExposure } from '../portfolioExposure'
import { Sparkline, useSparklines } from '../Sparkline'
import { change, cleanName, count, priceInr, rank, valid } from '../format'
import type { Row } from '../selectors'
import type { Cohort } from '../types'
import { WidgetHeading } from './WidgetHeading'

export function MyStocksWidget({
  cohort,
  rows,
  fullRows,
  selectedSymbol,
  onSelectStock,
  onHoverStock,
}: {
  cohort: Cohort
  rows: Row[]
  fullRows: Row[] | undefined
  selectedSymbol: string | null
  onSelectStock: (symbol: string) => void
  onHoverStock: (symbol: string | null) => void
}) {
  const { watch, compare } = usePersonal()
  const exposure = usePortfolioExposure()
  const [undoSymbol, setUndoSymbol] = useState<string | null>(null)
  const undoTimerRef = useRef<number | null>(null)

  useEffect(() => {
    return () => {
      if (undoTimerRef.current !== null) window.clearTimeout(undoTimerRef.current)
    }
  }, [])

  const handleToggleWatch = (symbol: string, wasWatched: boolean) => {
    toggleWatch(symbol)
    if (undoTimerRef.current !== null) {
      window.clearTimeout(undoTimerRef.current)
      undoTimerRef.current = null
    }
    if (wasWatched) {
      setUndoSymbol(symbol)
      undoTimerRef.current = window.setTimeout(() => {
        setUndoSymbol(null)
        undoTimerRef.current = null
      }, 5000)
    } else if (undoSymbol === symbol) {
      setUndoSymbol(null)
    }
  }

  const handleUndo = () => {
    if (!undoSymbol) return
    toggleWatch(undoSymbol)
    setUndoSymbol(null)
    if (undoTimerRef.current !== null) {
      window.clearTimeout(undoTimerRef.current)
      undoTimerRef.current = null
    }
  }

  const fullMap = new Map((fullRows ?? rows).map((r) => [r.symbol, r]))
  const needsQuotes = watch.some((h) => !fullMap.has(h.symbol))
  const quotes = useData<Pick<Row, 'symbol' | 'name' | 'close'>[]>(needsQuotes ? '/search-index' : '')
  const bySymbol = new Map(quotes.value?.data.map((row) => [row.symbol, row]))
  const watchRows = watch.map(({ symbol }) =>
    fullMap.get(symbol) ?? bySymbol.get(symbol) ?? { symbol, name: null, close: null },
  )
  const calmPreview = rows
    .filter((r) => !r.volatility_warning && r.quintile === 5)
    .sort((a, b) => a.rank - b.rank)
    .slice(0, 5)

  const displayRows: (Partial<Row> & Pick<Row, 'symbol' | 'name' | 'close'>)[] =
    (watchRows.length > 0 ? watchRows : calmPreview).slice(0, 5)
  const watchSet = new Set(watch.map((w) => w.symbol))
  const sparklines = useSparklines(displayRows.map((r) => r.symbol), 21)
  const isTruncated = watchRows.length > 5

  return (
    <article className="sr-card sr-card-neutral" aria-label="My Stocks">
      <WidgetHeading
        line1="MY"
        line2="STOCKS"
        right={
          <div style={{ display: 'inline-flex', alignItems: 'center', gap: 8 }}>
            <span className="sr-ed-subline">
              {watchRows.length > 0 ? `${count(watchRows.length)} watched` : 'Top-ranked preview'}
            </span>
            <Link href="/watchlist" className="sr-icon-btn" aria-label="Open My Stocks workspace">
              <ArrowUpRight size={15} />
            </Link>
          </div>
        }
      />

      <div className="sr-mystocks-table" role="table" aria-label="Watched stocks summary">
        <div className="sr-mystocks-thead" role="row">
          <span role="columnheader">Stock</span>
          <span role="columnheader">21D</span>
          <span role="columnheader" style={{ textAlign: 'right' }}>Close</span>
          <span role="columnheader" style={{ textAlign: 'right' }}>Rank</span>
          <span role="columnheader" style={{ textAlign: 'right' }}>Daily RMS</span>
          <span role="columnheader" style={{ textAlign: 'right' }}>Downside</span>
          <span role="columnheader" style={{ textAlign: 'right' }}>Actions</span>
        </div>

        {displayRows.map((r) => {
          const isSelected = selectedSymbol === r.symbol
          const pinned = compare.includes(r.symbol)
          const watched = watchSet.has(r.symbol)
          return (
            <div
              key={r.symbol}
              role="row"
              className={`sr-mystocks-trow${isSelected ? ' selected' : ''}`}
              onMouseEnter={() => onHoverStock(r.symbol)}
              onMouseLeave={() => onHoverStock(null)}
            >
              <Link
                href={stockPath(r.symbol)}
                className="sr-mystocks-sym-btn"
                title={`Open ${r.symbol}`}
                onClick={() => onSelectStock(r.symbol)}
              >
                <strong>{r.symbol}</strong>
                {r.name && <small>{cleanName(r.name)}</small>}
              </Link>

              <div style={{ width: 56 }}>
                <Sparkline
                  series={sparklines[r.symbol]}
                  width={56}
                  height={22}
                  positive={valid(r.ret_21d) ? r.ret_21d >= 0 : undefined}
                />
              </div>

              <span className="sr-watch-cell sr-tabular" style={{ textAlign: 'right' }}>{priceInr(r.close)}</span>
              <span className="sr-watch-cell sr-tabular" style={{ textAlign: 'right' }}>{rank(r.rank)}</span>
              <span className="sr-watch-cell sr-tabular sr-col-rms" style={{ textAlign: 'right' }}>
                {r.volatility_warning
                  ? 'Review'
                  : valid(r.daily_rms_return)
                    ? `±${(r.daily_rms_return * 100).toFixed(2)}%`
                    : '—'}
              </span>
              <span
                className="sr-watch-cell sr-tabular"
                style={{ textAlign: 'right', color: r.volatility_warning ? 'var(--warning)' : 'var(--danger)' }}
              >
                {r.volatility_warning ? 'Withheld' : change(r.raw_return_floor) ?? '—'}
              </span>

              <div className="sr-watch-actions">
                <button
                  type="button"
                  className={`sr-mini-btn${watched ? ' active' : ''}`}
                  aria-label={watched ? `Remove ${r.symbol} from My Stocks` : `Add ${r.symbol} to My Stocks`}
                  aria-pressed={watched}
                  onClick={() => handleToggleWatch(r.symbol, watched)}
                  title={watched ? 'Remove from My Stocks' : 'Add to My Stocks'}
                >
                  <Bookmark size={12} />
                </button>
                <button
                  type="button"
                  className={`sr-mini-btn${pinned ? ' active' : ''}`}
                  aria-label={
                    pinned
                      ? `Remove ${r.symbol} from compare`
                      : compare.length >= 4
                        ? `Compare limit reached (4 of 4)`
                        : `Add ${r.symbol} to compare`
                  }
                  aria-pressed={pinned}
                  disabled={!pinned && compare.length >= 4}
                  onClick={() => toggleCompare(r.symbol)}
                  title={
                    !pinned && compare.length >= 4
                      ? 'Compare limit reached (4/4) — remove one to add'
                      : pinned
                        ? 'In Compare (click to remove)'
                        : 'Add to Compare'
                  }
                >
                  <GitCompareArrows size={12} />
                </button>
                <Link
                  href={stockPath(r.symbol) + '?universe=' + cohort}
                  className="sr-mini-btn"
                  aria-label={`Open ${r.symbol} detail`}
                  title="Open stock detail"
                >
                  <ArrowUpRight size={12} />
                </Link>
              </div>
            </div>
          )
        })}
      </div>

      {undoSymbol && (
        <div
          role="status"
          aria-live="polite"
          style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 10,
            padding: '6px 10px',
            marginTop: 8,
            borderRadius: 8,
            background: 'rgba(14, 159, 110, 0.1)',
            fontSize: 12,
          }}
        >
          <span>
            Removed <strong>{undoSymbol}</strong> from My Stocks
          </span>
          <button type="button" className="sr-foot-link" onClick={handleUndo}>
            <Undo2 size={12} /> Undo
          </button>
        </div>
      )}

      <div className="sr-foot-action">
        <span className="sr-foot-meta">
          {exposure.sizedCount > 0
            ? `${count(exposure.sizedCount)} sized positions`
            : 'Position sizing optional · configure in My Stocks'}
        </span>
        {isTruncated ? (
          <Link href="/watchlist" className="sr-foot-link">
            +{count(watchRows.length - 5)} more in My Stocks <ArrowRight size={12} />
          </Link>
        ) : (
          <Link href="/watchlist" className="sr-foot-link">
            My Stocks <ArrowRight size={12} />
          </Link>
        )}
      </div>
    </article>
  )
}
