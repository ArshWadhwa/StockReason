import { useEffect, useMemo, useRef, useState } from 'react'
import {
  ArrowUpRight,
  Download,
  GitCompareArrows,
  MoreHorizontal,
  Plus,
  RotateCcw,
  Upload,
  X,
} from 'lucide-react'
import { clearWatch, importPersonalWatchlist, usePersonal, seedWatch, setHolding, toggleCompare, toggleWatch, type Holding } from './personalStore'
import { useRows } from './useRows'
import { useData } from './client'
import { saved, save } from './preferences'
import { cleanName, dailyMove, priceInr, signed, valid } from './format'
import { Link } from './ui'
import { stockPath, useDashboard } from './context'
import { Modal, State } from './shared'
import { useWatchlistData } from './watchlist/useWatchlistData'
import { OverviewWorkspace, type RiskFilter } from './watchlist/OverviewWorkspace'
import { RiskAnalysisWorkspace } from './watchlist/RiskAnalysisWorkspace'
import { PositionsWorkspace } from './watchlist/PositionsWorkspace'
import { watchedRisk, watchlistRegime, type PeriodSessions } from './watchlist/watchlistMetrics'
import './watchlist/watchlist.css'

export const ONBOARD_KEY = 'stockreason.onboarded.v1'

type WorkspaceTab = 'overview' | 'risk' | 'positions'

function readTabFromUrl(): WorkspaceTab {
  const tab = new URLSearchParams(location.search).get('tab')
  return tab === 'risk' || tab === 'positions' ? tab : 'overview'
}

export function OnboardingCard({ onDone }: { onDone: () => void }) {
  const [query, setQuery] = useState('')
  const { watch } = usePersonal()
  const index = useData<{ symbol: string; name: string | null; liquid: boolean }[]>('/search-index')
  const rows = index.value?.data
  const watched = new Set(watch.map((x) => x.symbol))
  const term = query.trim().toLowerCase()
  const matches = term
    ? (rows ?? [])
        .filter((r) => [r.symbol, r.name].some((v) => v?.toLowerCase().includes(term)))
        .sort((a, b) => Number(b.symbol.toLowerCase() === term) - Number(a.symbol.toLowerCase() === term))
        .slice(0, 8)
    : []

  const starters = (rows ?? []).filter((r) => r.liquid).slice(0, 6).map((r) => r.symbol)
  const fallbackStarters = starters.length ? starters : (rows ?? []).slice(0, 6).map((r) => r.symbol)
  const finish = () => {
    save(ONBOARD_KEY, '1')
    onDone()
  }

  return (
    <div className="wl-root">
      <section className="wl-card wl-card--warm" aria-label="Choose stocks to follow">
        <h1 className="wl-title">My Stocks</h1>
        <p className="wl-subtitle">
          Pick NSE stocks you follow or own to unlock personal risk analysis, correlations, benchmark comparisons, and position stress testing.
        </p>
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, alignItems: 'center' }}>
          <input
            type="search"
            aria-label="Add ticker or company"
            placeholder="+ Add ticker or company"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && matches.length && !watched.has(matches[0].symbol)) {
                seedWatch([matches[0].symbol])
                setQuery('')
              }
            }}
            style={{
              width: 'min(360px, 100%)',
              padding: '9px 12px',
              borderRadius: 10,
              border: '1px solid var(--wl-border-strong)',
              background: 'var(--wl-surface)',
              color: 'var(--wl-ink)',
              fontSize: 13.5,
            }}
          />
          <button
            type="button"
            className="wl-btn-primary"
            disabled={fallbackStarters.length === 0}
            onClick={() => {
              seedWatch(fallbackStarters)
              finish()
            }}
          >
            Load 6 large-cap starters
          </button>
          <button type="button" className="wl-btn-secondary" onClick={finish}>
            Continue to My Stocks
          </button>
        </div>
        {matches.length > 0 && (
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8 }}>
            {matches.map((r) => (
              <button
                key={r.symbol}
                type="button"
                className="wl-monogram"
                onClick={() => {
                  if (!watched.has(r.symbol)) seedWatch([r.symbol])
                  setQuery('')
                }}
              >
                {watched.has(r.symbol) ? '✓' : '+'} {r.symbol}
              </button>
            ))}
          </div>
        )}
      </section>
    </div>
  )
}

function AddStockModal({
  watchSymbols,
  onClose,
}: {
  watchSymbols: Set<string>
  onClose: () => void
}) {
  const [query, setQuery] = useState('')
  const index = useData<{ symbol: string; name: string | null }[]>('/search-index')
  const { rows } = useRows()
  const term = query.trim().toLowerCase()
  const hits = useMemo(() => {
    const all = index.value?.data ?? []
    if (!term) {
      const liquidSymbols = new Set((rows ?? []).filter((r) => r.liquid).map((r) => r.symbol))
      const preferred = all.filter((r) => liquidSymbols.has(r.symbol) && !watchSymbols.has(r.symbol))
      return (preferred.length ? preferred : all.filter((r) => !watchSymbols.has(r.symbol))).slice(0, 8)
    }
    return all
      .filter((r) => !watchSymbols.has(r.symbol) && [r.symbol, r.name].some((v) => v?.toLowerCase().includes(term)))
      .sort((a, b) => Number(b.symbol.toLowerCase() === term) - Number(a.symbol.toLowerCase() === term))
      .slice(0, 12)
  }, [index.value, rows, term, watchSymbols])

  return (
    <div className="wl-modal-backdrop" role="presentation" onClick={onClose}>
      <div className="wl-modal" role="dialog" aria-label="Add stocks to watchlist" onClick={(e) => e.stopPropagation()}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <h2 style={{ margin: 0, fontSize: 18 }}>Add Stock to My Stocks</h2>
          <button type="button" className="wl-icon-btn" aria-label="Close" onClick={onClose}>
            <X size={16} />
          </button>
        </div>
        <input
          type="search"
          autoFocus
          aria-label="Search NSE ticker or company"
          placeholder="Search ticker or company name..."
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && hits.length) {
              seedWatch([hits[0].symbol])
              setQuery('')
            }
            if (e.key === 'Escape') onClose()
          }}
          style={{
            width: '100%',
            padding: '10px 12px',
            borderRadius: 10,
            border: '1px solid var(--wl-border-strong)',
            background: 'var(--wl-surface-subtle)',
            color: 'var(--wl-ink)',
            fontSize: 14,
          }}
        />
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6, maxHeight: 300, overflowY: 'auto' }}>
          {!index.value ? <State request={index} /> : hits.length === 0 ? (
            <span className="wl-meta-note">No matching stocks available to add.</span>
          ) : (
            hits.map((h) => (
              <button
                key={h.symbol}
                type="button"
                className="wl-btn-secondary"
                style={{ justifyContent: 'space-between', width: '100%' }}
                onClick={() => seedWatch([h.symbol])}
              >
                <span>
                  <strong>{h.symbol}</strong>{' '}
                  <span className="wl-meta-note">{cleanName(h.name ?? '')}</span>
                </span>
                <span>+ Add</span>
              </button>
            ))
          )}
        </div>
      </div>
    </div>
  )
}

export default function Watchlist({ preview = false }: { preview?: boolean }) {
  const { navigate } = useDashboard()
  const { rows } = useRows()
  const starterSymbols = useMemo(() => {
    const liquid = (rows ?? []).filter((r) => r.liquid).slice(0, 6).map((r) => r.symbol)
    return liquid.length ? liquid : (rows ?? []).slice(0, 6).map((r) => r.symbol)
  }, [rows])
  const {
    cohort,
    asOf,
    watch,
    compare,
    entries,
    exposure,
    niftySeries,
    loading,
    error,
    retry,
  } = useWatchlistData()

  const [onboarding, setOnboarding] = useState(() => !preview && watch.length === 0 && saved(ONBOARD_KEY) !== '1')
  const [tab, setTab] = useState<WorkspaceTab>(readTabFromUrl)
  const [selectedSymbol, setSelectedSymbol] = useState<string | null>(null)
  const [riskFilter, setRiskFilter] = useState<RiskFilter>('all')
  const [period, setPeriod] = useState<PeriodSessions>(21)
  const [showAddModal, setShowAddModal] = useState(false)
  const [confirmClear, setConfirmClear] = useState(false)
  const [showMenu, setShowMenu] = useState(false)
  const [showHelpNote, setShowHelpNote] = useState(false)
  const [undoItem, setUndoItem] = useState<Holding | null>(null)
  const [undoPaused, setUndoPaused] = useState(false)
  const [importError, setImportError] = useState<string | null>(null)
  const [pendingImport, setPendingImport] = useState<{ watch: Holding[]; compare: string[] } | null>(null)
  const menuWrapRef = useRef<HTMLDivElement>(null)
  const menuBtnRef = useRef<HTMLButtonElement>(null)
  const fileInputRef = useRef<HTMLInputElement>(null)

  useEffect(() => {
    const onPop = () => setTab(readTabFromUrl())
    window.addEventListener('popstate', onPop)
    return () => window.removeEventListener('popstate', onPop)
  }, [])

  useEffect(() => {
    if (!showMenu) return
    const onPointerDown = (e: MouseEvent | FocusEvent) => {
      if (menuWrapRef.current && !menuWrapRef.current.contains(e.target as Node)) {
        setShowMenu(false)
      }
    }
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        setShowMenu(false)
        menuBtnRef.current?.focus()
      }
    }
    document.addEventListener('mousedown', onPointerDown)
    document.addEventListener('focusin', onPointerDown)
    document.addEventListener('keydown', onKeyDown)
    return () => {
      document.removeEventListener('mousedown', onPointerDown)
      document.removeEventListener('focusin', onPointerDown)
      document.removeEventListener('keydown', onKeyDown)
    }
  }, [showMenu])

  useEffect(() => {
    if (!undoItem || undoPaused) return
    const timer = window.setTimeout(() => setUndoItem(null), 8000)
    return () => window.clearTimeout(timer)
  }, [undoItem, undoPaused])

  const switchTab = (next: WorkspaceTab) => {
    setShowMenu(false)
    setTab(next)
    const url = new URL(location.href)
    if (next === 'overview') url.searchParams.delete('tab')
    else url.searchParams.set('tab', next)
    navigate(url.pathname + url.search)
  }

  const selectedEntry = entries.find((e) => e.holding.symbol === selectedSymbol)
  const activeSelected = selectedEntry?.holding.symbol ?? null
  const selectedRisk = watchedRisk(selectedEntry?.row, selectedEntry?.analytics)
  const selectStock = (symbol: string) => {
    const entry = entries.find((item) => item.holding.symbol === symbol)
    if (entry && riskFilter !== 'all' && watchlistRegime(entry.row, entry.analytics) !== riskFilter) {
      setRiskFilter('all')
    }
    setSelectedSymbol((current) => current === symbol ? null : symbol)
  }

  const handleRemove = (symbol: string) => {
    const existing = watch.find((w) => w.symbol === symbol) ?? null
    toggleWatch(symbol)
    if (activeSelected === symbol) setSelectedSymbol(null)
    if (watch.length === 1) save(ONBOARD_KEY, '1')
    setUndoItem(existing)
  }

  const handleUndo = () => {
    if (!undoItem) return
    seedWatch([undoItem.symbol])
    if (undoItem.quantity !== null) {
      setHolding(undoItem.symbol, undoItem.mode, undoItem.quantity)
    }
    setUndoItem(null)
  }

  const exportJson = () => {
    const payload = {
      exported_at: new Date().toISOString(),
      as_of: asOf,
      cohort,
      watch,
      compare,
    }
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' })
    const url = URL.createObjectURL(blob)
    const a = document.createElement('a')
    a.href = url
    a.download = `stockreason-my-stocks-${asOf ?? 'latest'}.json`
    a.click()
    URL.revokeObjectURL(url)
    setShowMenu(false)
  }

  const handleImportFile = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0]
    e.target.value = ''
    setShowMenu(false)
    setImportError(null)
    if (!file) return
    try {
      const text = await file.text()
      const parsed = JSON.parse(text)
      if (!parsed || typeof parsed !== 'object' || !Array.isArray(parsed.watch)) {
        setImportError('Invalid watchlist JSON: expected a "watch" array.')
        return
      }
      const validWatch: Holding[] = parsed.watch.filter(
        (x: Holding) =>
          x &&
          typeof x.symbol === 'string' &&
          /^[A-Z0-9&._-]{1,32}$/.test(x.symbol) &&
          (x.mode === 'amount' || x.mode === 'shares') &&
          (x.quantity === null || (Number.isFinite(x.quantity) && x.quantity > 0)),
      )
      if (validWatch.length === 0) {
        setImportError('No valid NSE holdings found in the selected JSON file.')
        return
      }
      const validCompare = Array.isArray(parsed.compare)
        ? parsed.compare.filter((s: unknown): s is string => typeof s === 'string' && /^[A-Z0-9&._-]{1,32}$/.test(s))
        : []
      setPendingImport({ watch: validWatch, compare: validCompare })
    } catch {
      setImportError('Could not parse JSON file. Please select a valid StockReason export.')
    }
  }

  if (onboarding) return <OnboardingCard onDone={() => setOnboarding(false)} />


  return (
    <div className="wl-root">
      {/* Page Header (Section 8) */}
      <header className="wl-header">
        <div className="wl-header-left">
          <div className="wl-title-row">
            <h1 className="wl-title">My Stocks</h1>
            {watch.length > 0 && <span className="wl-count-pill wl-num">{watch.length} watched</span>}
          </div>
          <p className="wl-subtitle">Personal watchlist and risk intelligence.</p>
        </div>

        <div className="wl-header-actions">
          {watch.length > 0 && <nav className="wl-workspace-nav" role="tablist" aria-label="My Stocks workspaces">
            {(
              [
                ['overview', 'Overview'],
                ['risk', 'Risk Analysis'],
                ['positions', 'Positions'],
              ] as const
            ).map(([id, label]) => (
              <button
                key={id}
                type="button"
                role="tab"
                className="wl-workspace-tab"
                aria-selected={tab === id}
                onClick={() => switchTab(id)}
              >
                {label}
              </button>
            ))}
          </nav>}

          <div className="wl-primary-actions">
            <button type="button" className="wl-btn-primary" onClick={() => setShowAddModal(true)}>
              <Plus size={15} /> Add Stock
            </button>

            <div className="wl-popover-wrap" ref={menuWrapRef}>
              <button
                ref={menuBtnRef}
                type="button"
                className="wl-icon-btn"
                aria-label="Secondary actions"
                aria-expanded={showMenu}
                aria-haspopup="menu"
                onClick={() => setShowMenu((v) => !v)}
              >
                <MoreHorizontal size={16} />
              </button>
              {showMenu && (
                <div className="wl-popover" role="menu">
                  <button
                    type="button"
                    role="menuitem"
                    className="wl-btn-secondary"
                    style={{ width: '100%', justifyContent: 'flex-start' }}
                    onClick={exportJson}
                  >
                    <Download size={14} /> Export JSON
                  </button>
                  <button
                    type="button"
                    role="menuitem"
                    className="wl-btn-secondary"
                    style={{ width: '100%', justifyContent: 'flex-start' }}
                    onClick={() => fileInputRef.current?.click()}
                  >
                    <Upload size={14} /> Import JSON
                  </button>
                  <button
                    type="button"
                    role="menuitem"
                    className="wl-btn-secondary"
                    style={{ width: '100%', justifyContent: 'flex-start' }}
                    onClick={() => {
                      setShowHelpNote((v) => !v)
                      setShowMenu(false)
                    }}
                  >
                    Storage &amp; methodology note
                  </button>
                  {watch.length > 0 && (
                    <button
                      type="button"
                      role="menuitem"
                      className="wl-btn-secondary"
                      onClick={() => {
                        setShowMenu(false)
                        setConfirmClear(true)
                      }}
                    >
                      Clear watchlist
                    </button>
                  )}
                </div>
              )}
              <input
                ref={fileInputRef}
                type="file"
                accept=".json,application/json"
                onChange={handleImportFile}
                style={{ display: 'none' }}
                aria-hidden="true"
              />
            </div>
          </div>
        </div>
      </header>

      {showHelpNote && (
        <div className="wl-card wl-card--warm" style={{ padding: '14px 18px' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
            <strong style={{ fontSize: 13 }}>Local browser storage &amp; ranking context</strong>
            <button type="button" className="wl-icon-btn" onClick={() => setShowHelpNote(false)} aria-label="Dismiss note">
              <X size={14} />
            </button>
          </div>
          <p className="wl-meta-note" style={{ margin: 0 }}>
            Watchlist membership and hypothetical position sizes are stored locally in your browser. All risk metrics, ranks, and historical series are evaluated against the accepted snapshot ({asOf ?? 'latest'}) across the full NSE universe.
          </p>
        </div>
      )}

      {importError && (
        <div className="wl-card wl-card--peach" role="alert" style={{ padding: '12px 16px', flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' }}>
          <span style={{ fontSize: 13 }}>{importError}</span>
          <button type="button" className="wl-icon-btn" onClick={() => setImportError(null)} aria-label="Dismiss import error">
            <X size={14} />
          </button>
        </div>
      )}

      {undoItem && (
        <div
          className="wl-undo-bar"
          role="status"
          aria-live="polite"
          onMouseEnter={() => setUndoPaused(true)}
          onMouseLeave={() => setUndoPaused(false)}
          onFocus={() => setUndoPaused(true)}
          onBlur={() => setUndoPaused(false)}
        >
          <span>Removed <strong>{undoItem.symbol}</strong> from My Stocks.</span>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <button type="button" className="wl-btn-secondary" onClick={handleUndo} style={{ padding: '5px 12px', fontSize: 12 }}>
              <RotateCcw size={12} /> Undo
            </button>
            <button type="button" className="wl-icon-btn" onClick={() => setUndoItem(null)} aria-label="Dismiss undo">
              <X size={14} />
            </button>
          </div>
        </div>
      )}

      {error && <State request={{ error, retry }} />}

      {selectedEntry && (
        <div className="wl-selected-strip" aria-label="Selected stock context">
          <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', gap: 14 }}>
            <div>
              <strong style={{ fontSize: 15 }}>{selectedEntry.holding.symbol}</strong>{' '}
              <span className="wl-meta-note">{cleanName(selectedEntry.row?.name ?? selectedEntry.analytics?.name ?? '')}</span>
            </div>
            {valid(selectedEntry.row?.close ?? selectedEntry.analytics?.close) && (
              <span className="wl-pill wl-num">Close {priceInr(selectedEntry.row?.close ?? selectedEntry.analytics?.close)}</span>
            )}
            {!selectedRisk.volatility_warning && (
              <>
                {valid(selectedRisk.daily_rms_return) && (
                  <span className="wl-pill wl-num">Expected daily move {dailyMove(selectedRisk.daily_rms_return)}</span>
                )}
                {valid(selectedRisk.raw_return_floor) && (
                  <span className="wl-pill wl-num">21D downside {signed(selectedRisk.raw_return_floor)}</span>
                )}
              </>
            )}
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <button
              type="button"
              className="wl-btn-secondary"
              onClick={() => toggleCompare(selectedEntry.holding.symbol)}
              disabled={compare.length >= 4 && !compare.includes(selectedEntry.holding.symbol)}
            >
              <GitCompareArrows size={14} />
              {compare.includes(selectedEntry.holding.symbol)
                ? 'In Compare'
                : compare.length >= 4
                  ? 'Compare Full (4/4)'
                  : 'Add to Compare'}
            </button>
            <Link href={stockPath(selectedEntry.holding.symbol)} className="wl-btn-primary">
              Open stock <ArrowUpRight size={14} />
            </Link>
            <button type="button" className="wl-icon-btn" aria-label="Clear selected stock" onClick={() => setSelectedSymbol(null)}>
              <X size={16} />
            </button>
          </div>
        </div>
      )}

      {loading && watch.length > 0 && <p className="wl-meta-note" role="status">Loading watchlist data…</p>}

      {watch.length === 0 ? (
        <section className="wl-card wl-card--warm">
          <p className="wl-meta-note">Your watchlist is empty. Add a stock or import a saved watchlist from Secondary actions.</p>
          <button type="button" className="wl-btn-secondary" disabled={!starterSymbols.length}
            onClick={() => seedWatch(starterSymbols)}>
            Load 6 large-cap starters
          </button>
        </section>
      ) : tab === 'overview' ? (
        <OverviewWorkspace
          entries={entries}
          niftySeries={niftySeries}
          exposure={exposure}
          asOf={asOf}
          selectedSymbol={activeSelected}
          onSelectSymbol={selectStock}
          riskFilter={riskFilter}
          onChangeRiskFilter={setRiskFilter}
          period={period}
          onChangePeriod={setPeriod}
          compare={compare}
          onRemoveStock={handleRemove}
          onGoToPositions={() => switchTab('positions')}
        />
      ) : tab === 'risk' ? (
        <RiskAnalysisWorkspace
          entries={entries}
          exposure={exposure}
          onSelectSymbol={selectStock}
        />
      ) : (
        <PositionsWorkspace
          entries={entries}
          exposure={exposure}
          selectedSymbol={activeSelected}
          onSelectSymbol={selectStock}
          onGoToRiskAnalysis={() => switchTab('risk')}
        />
      )}

      {showAddModal && (
        <AddStockModal
          watchSymbols={new Set(watch.map((w) => w.symbol))}
          onClose={() => setShowAddModal(false)}
        />
      )}

      {confirmClear && (
        <Modal title="Clear watchlist?" close={() => setConfirmClear(false)}>
          <p>Remove all {watch.length} watched stocks and their saved position sizes?</p>
          <button
            type="button"
            className="wl-btn-primary"
            onClick={() => {
              save(ONBOARD_KEY, '1')
              clearWatch()
              setSelectedSymbol(null)
              setUndoItem(null)
              setRiskFilter('all')
              setConfirmClear(false)
            }}
          >
            Clear watchlist
          </button>
        </Modal>
      )}

      {pendingImport && (
        <div className="wl-modal-backdrop" role="presentation" onClick={() => setPendingImport(null)}>
          <div className="wl-modal" role="dialog" aria-label="Import watchlist JSON" onClick={(e) => e.stopPropagation()}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
              <h2 style={{ margin: 0, fontSize: 18 }}>Import Watchlist JSON</h2>
              <button type="button" className="wl-icon-btn" aria-label="Close" onClick={() => setPendingImport(null)}>
                <X size={16} />
              </button>
            </div>
            <p className="wl-meta-note" style={{ margin: 0 }}>
              Found <strong>{pendingImport.watch.length}</strong> valid {pendingImport.watch.length === 1 ? 'stock' : 'stocks'}
              {pendingImport.compare.length > 0 ? ` and ${pendingImport.compare.length} compare pins` : ''}. Choose whether to merge with or replace your current watchlist:
            </p>
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 10, justifyContent: 'flex-end' }}>
              <button
                type="button"
                className="wl-btn-secondary"
                onClick={() => {
                  importPersonalWatchlist(pendingImport.watch, pendingImport.compare, 'merge')
                  setPendingImport(null)
                }}
              >
                Merge with existing
              </button>
              <button
                type="button"
                className="wl-btn-primary"
                onClick={() => {
                  importPersonalWatchlist(pendingImport.watch, pendingImport.compare, 'replace')
                  setPendingImport(null)
                }}
              >
                Replace watchlist
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}
