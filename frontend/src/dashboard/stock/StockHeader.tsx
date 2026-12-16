import { Bookmark, GitCompareArrows, Search } from 'lucide-react'
import { copy, missing, universe } from '../copy'
import { change, cleanName, dateText, priceInr, tickerStyle, valid } from '../format'
import { toggleCompare, toggleWatch } from '../personalStore'
import type { Row } from '../selectors'

type Props = {
  symbol: string
  row: Pick<Row, 'name' | 'liquid' | 'is_fund' | 'close' | 'close_date' | 'ret_21d'>
  outside: boolean
  quarantined: boolean
  isWatched: boolean
  isCompared: boolean
  extras: Record<string, number | null>
  onSearch: () => void
}

export function StockHeader({
  symbol,
  row,
  outside,
  quarantined,
  isWatched,
  isCompared,
  extras,
  onSearch,
}: Props) {
  return (
    <header className="st-header-canvas">
      <div className="st-identity-cluster">
        <span className="st-monogram" style={tickerStyle(symbol)}>
          {symbol.slice(0, 2)}
        </span>
        <div style={{ minWidth: 0 }}>
          <h1 className="st-company-title" title={row.name ?? undefined}>
            {row.name ? cleanName(row.name) : symbol}
          </h1>
          <div className="st-identity-meta">
            <span className="st-ticker-code">{symbol}</span>
            <span>· {row.liquid ? universe.liquid : universe.full}</span>
            {outside && (
              <span className="tag" title={copy.notInTheTop400RankedAgainst}>
                Not in the Top 400
              </span>
            )}
            {row.is_fund && <span>· {copy.fund}</span>}
            {extras.is_prolonged_suspension === 1 && (
              <span className="bento-pill warn">Prolonged suspension</span>
            )}
            {extras.is_trading_resumption === 1 && (
              <span className="bento-pill warn">Trading resumption</span>
            )}
          </div>
        </div>
      </div>

      <div className="st-price-cluster">
        <div className="st-price-block">
          <div className="st-price-row">
            <strong className="st-hero-price">{priceInr(row.close)}</strong>
            {quarantined ? (
              <span className="bento-pill warn">Split review</span>
            ) : (
              valid(row.ret_21d) && (
                <span className={`bento-pill ${row.ret_21d >= 0 ? 'pos' : 'neg'}`}>
                  {change(row.ret_21d)} (1M)
                </span>
              )
            )}
          </div>
          <div className="st-price-caption">
            Verified {copy.close.toLowerCase()} · {dateText(row.close_date) ?? missing}
          </div>
        </div>

        <div className="st-action-group" role="group" aria-label="Stock actions">
          <button
            type="button"
            className={`st-action-btn${isWatched ? ' active' : ''}`}
            aria-pressed={isWatched}
            onClick={() => toggleWatch(symbol)}
          >
            <Bookmark size={14} />
            {isWatched ? 'Watching' : 'Watch'}
          </button>
          <button
            type="button"
            className={`st-action-btn${isCompared ? ' active' : ''}`}
            aria-pressed={isCompared}
            onClick={() => toggleCompare(symbol)}
          >
            <GitCompareArrows size={14} />
            {isCompared ? 'In Compare' : 'Compare'}
          </button>
          <button type="button" className="st-action-btn" onClick={onSearch}>
            <Search size={14} />
            Search stocks
          </button>
        </div>
      </div>
    </header>
  )
}
