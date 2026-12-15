import { useEffect, useRef, useState } from 'react'
import { Download, Info, MoreHorizontal, RotateCcw, Search, SlidersHorizontal, X } from 'lucide-react'
import { count, dateText } from '../format'
import { DevOnly } from '../mode'
import { universe } from '../copy'
import type { ScreenerFilterState } from './screenerFilters'

interface ScreenerHeaderProps {
  cohort: 'liquid' | 'full'
  asOf?: string | null
  matchingCount: number
  basePoolCount: number
  totalListingsCount: number
  withRiskCount: number
  allEstimatesCount: number
  hiddenFundsCount: number
  missingFlaggedCount: number
  activeFilterCount: number
  state: ScreenerFilterState
  onSearchChange: (q: string) => void
  onOpenFilters: () => void
  onToggleFunds: () => void
  onExportCsv: () => void
  onExportResearchCsv: () => void
  onResetDefault: () => void
}

export function ScreenerHeader({
  cohort,
  asOf,
  matchingCount,
  basePoolCount,
  totalListingsCount,
  withRiskCount,
  allEstimatesCount,
  hiddenFundsCount,
  missingFlaggedCount,
  activeFilterCount,
  state,
  onSearchChange,
  onOpenFilters,
  onToggleFunds,
  onExportCsv,
  onExportResearchCsv,
  onResetDefault,
}: ScreenerHeaderProps) {
  const [infoOpen, setInfoOpen] = useState(false)
  const [menuOpen, setMenuOpen] = useState(false)
  const menuRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    if (!menuOpen) return
    const onDoc = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false)
      }
    }
    document.addEventListener('mousedown', onDoc)
    return () => document.removeEventListener('mousedown', onDoc)
  }, [menuOpen])

  return (
    <header className="sc-header">
      <div className="sc-header-top">
        <div className="sc-title-block">
          <h1>Stock Discovery</h1>
          <p className="sc-subtitle">
            Explore NSE stocks through ranking, risk and trading intelligence.
          </p>
        </div>

        <div className="sc-scope-strip">
          <span className="sc-scope-pill" data-testid="screener-match-count">
            {count(matchingCount)} matching
          </span>
          <span>
            of {count(basePoolCount)} {state.includeFunds ? 'listings' : 'equities'}
          </span>
          <span>·</span>
          <span>{cohort === 'liquid' ? universe.liquid : universe.full}</span>
          {asOf && (
            <>
              <span>·</span>
              <span>Session {dateText(asOf)}</span>
            </>
          )}
          <button
            type="button"
            className="sc-info-trigger"
            aria-expanded={infoOpen}
            onClick={() => setInfoOpen((v) => !v)}
          >
            <Info size={13} />
            Scope &amp; eligibility
          </button>
        </div>
      </div>

      {infoOpen && (
        <div className="sc-info-popover" role="region" aria-label="Universe scope and eligibility">
          <span>
            <strong>{count(totalListingsCount)}</strong> joined listings in universe
          </span>
          <span>·</span>
          <span>
            <strong>{count(withRiskCount)}</strong> with liquidity &amp; delivery estimates
          </span>
          <span>·</span>
          <span>
            <strong>{count(allEstimatesCount)}</strong> with complete lookback &amp; volatility
          </span>
          <span>·</span>
          <span>
            <strong>{count(hiddenFundsCount)}</strong> funds &amp; ETFs{' '}
            {state.includeFunds ? '(currently included)' : '(hidden by default)'}
          </span>
          <span>·</span>
          <span>
            <strong>{count(missingFlaggedCount)}</strong> missing lookback or quarantined
          </span>
        </div>
      )}

      <div className="sc-header-controls">
        <div className="sc-search-wrap">
          <Search size={15} />
          <input
            type="search"
            className="sc-search-input"
            aria-label="Filter current results by ticker or company"
            placeholder="Filter matching results (ticker or name)..."
            value={state.q}
            onChange={(e) => onSearchChange(e.target.value)}
          />
          {state.q && (
            <button
              type="button"
              className="sc-search-clear"
              aria-label="Clear local search"
              onClick={() => onSearchChange('')}
            >
              <X size={14} />
            </button>
          )}
        </div>

        <button
          type="button"
          className="sc-btn"
          onClick={onOpenFilters}
          aria-label="Open Advanced Filters"
        >
          <SlidersHorizontal size={15} />
          <span>Advanced Filters</span>
          {activeFilterCount > 0 && (
            <span className="sc-badge-count">{activeFilterCount}</span>
          )}
        </button>

        <div className="sc-menu-wrap" ref={menuRef}>
          <button
            type="button"
            className="sc-btn"
            aria-haspopup="menu"
            aria-expanded={menuOpen}
            aria-label="Secondary actions"
            onClick={() => setMenuOpen((v) => !v)}
          >
            <MoreHorizontal size={16} />
            <span>Actions</span>
          </button>

          {menuOpen && (
            <div className="sc-dropdown" role="menu">
              <button
                type="button"
                role="menuitem"
                className="sc-dropdown-item"
                onClick={() => {
                  onExportCsv()
                  setMenuOpen(false)
                }}
              >
                <span>Export {count(matchingCount)} rows (CSV)</span>
                <Download size={14} />
              </button>
              <DevOnly>
                <button
                  type="button"
                  role="menuitem"
                  className="sc-dropdown-item"
                  onClick={() => {
                    onExportResearchCsv()
                    setMenuOpen(false)
                  }}
                >
                  <span>Export research CSV</span>
                  <Download size={14} />
                </button>
              </DevOnly>
              <button
                type="button"
                role="menuitem"
                className="sc-dropdown-item"
                onClick={() => {
                  onToggleFunds()
                  setMenuOpen(false)
                }}
              >
                <span>
                  {state.includeFunds
                    ? `Hide funds & ETFs (${hiddenFundsCount})`
                    : `Include funds & ETFs (${hiddenFundsCount})`}
                </span>
              </button>
              <button
                type="button"
                role="menuitem"
                className="sc-dropdown-item"
                onClick={() => {
                  onResetDefault()
                  setMenuOpen(false)
                }}
              >
                <span>Restore default screener</span>
                <RotateCcw size={14} />
              </button>
            </div>
          )}
        </div>
      </div>
    </header>
  )
}
