import { useCallback, useEffect, useMemo, useState } from 'react'
import { useDashboard } from './context'
import { copy, labels, type Field } from './copy'
import { display } from './display'
import { valid } from './format'
import { estimatorLabels, primary } from './predictionTypes'
import { hideFund, missingRisk, sortRows, type Row } from './selectors'
import { State } from './shared'
import { useRows } from './useRows'
import './screener/screener.css'
import { ActiveFilterBar } from './screener/ActiveFilterBar'
import { AdvancedFilterDrawer } from './screener/AdvancedFilterDrawer'
import { DiscoveryPresets } from './screener/DiscoveryPresets'
import { FilterImpactStrip } from './screener/FilterImpactStrip'
import {
  deleteSavedPreset,
  loadSavedPresets,
  saveNewPreset,
  type SavedPreset,
} from './screener/presetStorage'
import { RiskReturnExplorer } from './screener/RiskReturnExplorer'
import { ScreenerHeader } from './screener/ScreenerHeader'
import { ScreenerTable, type SortOrder } from './screener/ScreenerTable'
import { StockInspectionDrawer } from './screener/StockInspectionDrawer'
import { VisualFilterStudio } from './screener/VisualFilterStudio'
import {
  computeDiscoveryCounts,
  computeStageFunnel,
  DEFAULT_FILTER_STATE,
  evaluateRowMatch,
  filterScreenerRows,
  getActiveFilterChips,
  hasMeaningfulFilters,
  needsResearchFetch,
  parseUrlFilters,
  parseViewParam,
  serializeUrlFilters,
  type ResearchMap,
  type ScreenerFilterState,
  type ScreenerPreset,
  type ScreenerView,
  type ShadowKey,
} from './screener/screenerFilters'

function csvCell(value: unknown) {
  if (value === null || value === undefined) return ''
  const raw = String(value)
  const safe = typeof value === 'string' && /^[=+\-@\t\r]/.test(raw) ? "'" + raw : raw
  return '"' + safe.replaceAll('"', '""') + '"'
}

function downloadShadow(rows: Row[], research: ResearchMap | undefined, date: string) {
  const csv = [
    ['Data date', 'Symbol', ...primary.map((key) => estimatorLabels[key])],
    ...rows.map((r) => [date, r.symbol, ...primary.map((key) => research?.[r.symbol]?.[key] ?? null)]),
  ]
    .map((line) => line.map(csvCell).join(','))
    .join('\r\n')
  const link = document.createElement('a')
  link.href = URL.createObjectURL(new Blob(['\uFEFF', csv], { type: 'text/csv;charset=utf-8' }))
  link.download = 'stockreason-research-' + date + '.csv'
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}

function downloadCsv(rows: Row[], keys: Field[], date: string, prior?: string, raw = false) {
  const fields = Array.from(new Set(rows.flatMap((r) => Object.keys(r)))) as (keyof Row)[]
  const header = raw
    ? fields
    : [copy.dataDate, copy.symbol, copy.company, ...keys.map((k) => labels[k]), copy.dataIssue]
  const csv = [
    header,
    ...rows.map((r) =>
      raw
        ? fields.map((k) => (typeof r[k] === 'object' && r[k] ? JSON.stringify(r[k]) : r[k]))
        : [
            date,
            r.symbol,
            r.name,
            ...keys.map((k) => (r[k === 'company' ? 'name' : k] == null ? null : display(r, k, prior))),
            r.volatility_warning ? copy.rankAndSwingsUnderReview : '',
          ],
    ),
  ]
    .map((line) => line.map(csvCell).join(','))
    .join('\r\n')
  const link = document.createElement('a')
  link.href = URL.createObjectURL(new Blob(['\uFEFF', csv], { type: 'text/csv;charset=utf-8' }))
  link.download = 'stockreason-' + date + (raw ? '-raw' : '') + '.csv'
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}

const VIEW_TABS: Array<{ id: ScreenerView; label: string }> = [
  { id: 'overview', label: 'Overview' },
  { id: 'risk', label: 'Risk Intelligence' },
  { id: 'price', label: 'Price & Rank' },
  { id: 'activity', label: 'Trading Activity' },
  { id: 'map', label: 'Visual Map' },
  { id: 'research', label: 'Research Models' },
]

const EXPORT_FIELDS_BY_VIEW: Record<ScreenerView, Field[]> = {
  overview: ['rank', 'company', 'close', 'ret_21d', 'daily_rms_return', 'raw_return_floor', 'liquidity_probability'],
  risk: ['company', 'volatility_percentile', 'daily_rms_return', 'vol_20d', 'raw_return_floor', 'liquidity_probability', 'settlement_delivery_probability'],
  price: ['rank', 'company', 'close', 'ret_21d', 'ret_63d', 'rank_change', 'percentile'],
  activity: ['company', 'turnover_value', 'volume_ratio', 'delivery_pct', 'settlement_delivery_probability', 'breakout_watch'],
  map: ['rank', 'company', 'close', 'volatility_percentile', 'percentile', 'raw_return_floor', 'liquidity_probability'],
  research: ['rank', 'company', 'close', 'daily_rms_return', 'liquidity_probability'],
}

export default function Stocks() {
  const { asOf, cohort, navigate } = useDashboard()

  const [initialSearch] = useState(() => new URLSearchParams(window.location.search))
  const [filterState, setFilterState] = useState<ScreenerFilterState>(() => parseUrlFilters(initialSearch))
  const [view, setView] = useState<ScreenerView>(() => parseViewParam(initialSearch))
  const [sort, setSort] = useState<string>(() => initialSearch.get('sort') || 'rank')
  const [order, setOrder] = useState<SortOrder>(() => (initialSearch.get('order') === 'desc' ? 'desc' : 'asc'))
  const [page, setPage] = useState(1)
  const [drawerOpen, setDrawerOpen] = useState(false)
  const [inspectSymbol, setInspectSymbol] = useState<string | null>(null)
  const [savedPresets, setSavedPresets] = useState<SavedPreset[]>(() => loadSavedPresets())

  // Keep local state in sync on browser back/forward
  useEffect(() => {
    const onPop = () => {
      const p = new URLSearchParams(window.location.search)
      setFilterState(parseUrlFilters(p))
      setView(parseViewParam(p))
      setSort(p.get('sort') || 'rank')
      setOrder(p.get('order') === 'desc' ? 'desc' : 'asc')
      setPage(1)
    }
    window.addEventListener('popstate', onPop)
    return () => window.removeEventListener('popstate', onPop)
  }, [])

  const fetchResearch = needsResearchFetch(filterState, view)
  const data = useRows(undefined, fetchResearch)

  const syncUrl = useCallback(
    (nextState: ScreenerFilterState, nextView: ScreenerView, nextSort: string, nextOrder: SortOrder) => {
      const params = serializeUrlFilters(nextState, {
        universe: cohort,
        view: nextView,
        sort: nextSort,
        order: nextOrder,
      })
      const qs = params.toString()
      navigate('/stocks' + (qs ? '?' + qs : ''))
    },
    [cohort, navigate],
  )

  const updateFilters = useCallback(
    (updater: (prev: ScreenerFilterState) => ScreenerFilterState) => {
      const next = updater(filterState)
      setFilterState(next)
      setPage(1)
      syncUrl(next, view, sort, order)
    },
    [filterState, view, sort, order, syncUrl],
  )

  const handleSelectPreset = useCallback(
    (preset: ScreenerPreset) => {
      let nextView = view
      if (preset === 'volume' && view === 'overview') nextView = 'activity'
      else if (preset === 'missing' && view === 'overview') nextView = 'risk'
      if (nextView !== view) setView(nextView)
      const next: ScreenerFilterState = {
        ...DEFAULT_FILTER_STATE,
        includeFunds: filterState.includeFunds,
        q: filterState.q,
        preset,
      }
      setFilterState(next)
      setPage(1)
      syncUrl(next, nextView, sort, order)
    },
    [filterState.includeFunds, filterState.q, view, sort, order, syncUrl],
  )

  const handleSelectSwingBand = useCallback(
    (band: 0 | 1 | 2) => {
      updateFilters((prev) => {
        const exists = prev.swingBands.includes(band)
        return {
          ...prev,
          preset: 'all',
          swingBands: exists ? prev.swingBands.filter((x) => x !== band) : [band],
        }
      })
    },
    [updateFilters],
  )

  const handleViewChange = useCallback(
    (nextView: ScreenerView) => {
      setView(nextView)
      let nextSort = sort
      let nextOrder = order
      if (nextView === 'activity' && sort === 'rank') {
        nextSort = 'volume_ratio'
        nextOrder = 'desc'
      } else if (nextView === 'risk' && sort === 'rank') {
        nextSort = 'volatility_percentile'
        nextOrder = 'asc'
      }
      setSort(nextSort)
      setOrder(nextOrder)
      setPage(1)
      syncUrl(filterState, nextView, nextSort, nextOrder)
    },
    [filterState, sort, order, syncUrl],
  )

  const handleSort = useCallback(
    (key: string) => {
      const nextOrder: SortOrder =
        sort === key ? (order === 'asc' ? 'desc' : 'asc') : key === 'rank' || key === 'company' ? 'asc' : 'desc'
      setSort(key)
      setOrder(nextOrder)
      setPage(1)
      syncUrl(filterState, view, key, nextOrder)
    },
    [sort, order, filterState, view, syncUrl],
  )

  const handleResetAll = useCallback(() => {
    const next = { ...DEFAULT_FILTER_STATE }
    setFilterState(next)
    setPage(1)
    syncUrl(next, view, 'rank', 'asc')
    setSort('rank')
    setOrder('asc')
  }, [view, syncUrl])

  const pool = useMemo(() => data.rows ?? [], [data.rows])
  const researchMap = data.research as ResearchMap | undefined

  const discoveryCounts = useMemo(
    () => computeDiscoveryCounts(pool, filterState.includeFunds),
    [pool, filterState.includeFunds],
  )

  const filteredRows = useMemo(
    () => filterScreenerRows(pool, filterState, researchMap),
    [pool, filterState, researchMap],
  )

  const sortedRows = useMemo(() => {
    const desc = order === 'desc'
    if (primary.includes(sort as ShadowKey)) {
      const k = sort as ShadowKey
      return [...filteredRows].sort((a, b) => {
        const x = researchMap?.[a.symbol]?.[k]
        const y = researchMap?.[b.symbol]?.[k]
        if (x == null || y == null) return x == y ? a.rank - b.rank : x == null ? 1 : -1
        return (desc ? -1 : 1) * (x - y) || a.rank - b.rank
      })
    }
    return sortRows(filteredRows, sort as Field, desc)
  }, [filteredRows, sort, order, researchMap])

  const activeChips = useMemo(() => getActiveFilterChips(filterState), [filterState])
  const funnelStages = useMemo(
    () => computeStageFunnel(pool, filterState, researchMap),
    [pool, filterState, researchMap],
  )

  const inspectedRow = useMemo(
    () => (inspectSymbol ? pool.find((r) => r.symbol === inspectSymbol) ?? null : null),
    [pool, inspectSymbol],
  )

  const inspectedReasons = useMemo(() => {
    if (!inspectedRow) return []
    return evaluateRowMatch(inspectedRow, filterState, researchMap?.[inspectedRow.symbol]).reasons
  }, [inspectedRow, filterState, researchMap])

  const withRiskCount = useMemo(
    () => pool.filter((r) => (filterState.includeFunds || !hideFund(r)) && valid(r.liquidity_probability)).length,
    [pool, filterState.includeFunds],
  )
  const allEstimatesCount = useMemo(
    () => pool.filter((r) => (filterState.includeFunds || !hideFund(r)) && !missingRisk(r) && !r.volatility_warning).length,
    [pool, filterState.includeFunds],
  )

  if (!data.rows?.length) {
    return <State request={data.state} />
  }

  return (
    <div className="sc-page">
        <ScreenerHeader
          cohort={cohort}
          asOf={asOf}
          matchingCount={sortedRows.length}
          basePoolCount={discoveryCounts.basePoolCount}
          totalListingsCount={pool.length}
          withRiskCount={withRiskCount}
          allEstimatesCount={allEstimatesCount}
          hiddenFundsCount={discoveryCounts.hiddenFundsCount}
          missingFlaggedCount={discoveryCounts.missingFlaggedCount}
          activeFilterCount={activeChips.length}
          state={filterState}
          onSearchChange={(q) => updateFilters((p) => ({ ...p, q }))}
          onOpenFilters={() => setDrawerOpen(true)}
          onToggleFunds={() => updateFilters((p) => ({ ...p, includeFunds: !p.includeFunds }))}
          onExportCsv={() =>
            downloadCsv(sortedRows, EXPORT_FIELDS_BY_VIEW[view], asOf || 'latest', data.prior)
          }
          onExportResearchCsv={() =>
            view === 'research'
              ? downloadShadow(sortedRows, researchMap, asOf || 'latest')
              : downloadCsv(sortedRows, EXPORT_FIELDS_BY_VIEW[view], asOf || 'latest', data.prior, true)
          }
          onResetDefault={handleResetAll}
        />

        {/* Stage 1: Discover */}
        <DiscoveryPresets
          pool={pool}
          counts={discoveryCounts}
          state={filterState}
          savedPresets={savedPresets}
          onSelectPreset={handleSelectPreset}
          onSelectSwingBand={handleSelectSwingBand}
          onApplySavedPreset={(sp) => {
            setFilterState(sp.state)
            setPage(1)
            syncUrl(sp.state, view, sort, order)
          }}
          onDeleteSavedPreset={(id) => setSavedPresets(deleteSavedPreset(id))}
        />

        {/* Stage 2: Refine */}
        <VisualFilterStudio
          pool={pool}
          state={filterState}
          onUpdateState={updateFilters}
        />

        <FilterImpactStrip
          stages={funnelStages}
          visible={hasMeaningfulFilters(filterState)}
        />

        <ActiveFilterBar
          chips={activeChips}
          matchingCount={sortedRows.length}
          onUpdateState={updateFilters}
          onClearAll={handleResetAll}
          onSavePreset={(name) => setSavedPresets(saveNewPreset(name, filterState))}
        />

        {/* Stage 3: Investigate */}
        <section className="sc-workspace" aria-label="Stock Discovery Results">
          <div className="sc-workspace-top">
            <div className="sc-view-tabs" role="tablist" aria-label="Results views">
              {VIEW_TABS.map((t) => (
                <button
                  key={t.id}
                  type="button"
                  role="tab"
                  aria-selected={view === t.id}
                  className={`sc-view-tab${view === t.id ? ' active' : ''}`}
                  onClick={() => handleViewChange(t.id)}
                >
                  {t.label}
                </button>
              ))}
            </div>
          </div>

          {view === 'map' ? (
            <RiskReturnExplorer
              matchingRows={sortedRows}
              poolRows={filterState.includeFunds ? pool : pool.filter((r) => !hideFund(r))}
              selectedSymbol={inspectSymbol}
              onSelectStock={(sym) => setInspectSymbol(sym)}
              onApplyRegionFilter={updateFilters}
            />
          ) : (
            <ScreenerTable
              rows={sortedRows}
              view={view}
              cohort={cohort}
              sort={sort}
              order={order}
              page={page}
              selectedSymbol={inspectSymbol}
              researchMap={researchMap}
              onSort={handleSort}
              onPageChange={setPage}
              onInspect={(sym) => setInspectSymbol(sym)}
            />
          )}
        </section>

        <AdvancedFilterDrawer
          open={drawerOpen}
          state={filterState}
          matchingCount={sortedRows.length}
          hiddenFundsCount={discoveryCounts.hiddenFundsCount}
          onClose={() => setDrawerOpen(false)}
          onUpdateState={updateFilters}
          onResetAll={handleResetAll}
        />

        <StockInspectionDrawer
          row={inspectedRow}
          cohort={cohort}
          reasons={inspectedReasons}
          onClose={() => setInspectSymbol(null)}
        />
      </div>
  )
}
