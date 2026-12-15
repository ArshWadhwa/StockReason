import { useMemo, useState } from 'react'
import { ArrowUpRight, Plus, RotateCcw, Search, SlidersHorizontal, Trash2, GitCompareArrows } from 'lucide-react'
import { WatchlistHeading } from './WatchlistHeading'
import type { WatchlistEntry } from './useWatchlistData'
import {
  buildPersonalObservations,
  buildRelativePerformanceSeries,
  computeTreemapTiles,
  getPeriodReturn,
  getRiskDistribution,
  type PeriodSessions,
  type PricePoint,
} from './watchlistMetrics'
import type { PortfolioExposure } from '../portfolioExposure'
import { swing, sortRows } from '../selectors'
import { cleanName, dailyMove, fixed, pct, priceInr, rank as fmtRank, signed, valid, wholeInr } from '../format'
import { Link } from '../ui'
import { stockPath } from '../context'
import { toggleCompare } from '../personalStore'
import type { Field } from '../copy'

export type RiskFilter = 'all' | 'calm' | 'normal' | 'turbulent' | 'unavailable'

type Props = {
  entries: WatchlistEntry[]
  niftySeries: PricePoint[]
  exposure: PortfolioExposure
  asOf: string | null
  selectedSymbol: string | null
  onSelectSymbol: (symbol: string) => void
  riskFilter: RiskFilter
  onChangeRiskFilter: (next: RiskFilter) => void
  period: PeriodSessions
  onChangePeriod: (p: PeriodSessions) => void
  compare: string[]
  onRemoveStock: (symbol: string) => void
  onOpenAddModal: () => void
  onGoToPositions: () => void
}

function MiniSpark({ prices, positive }: { prices: PricePoint[]; positive: boolean | null }) {
  const pts = prices.slice(-21)
  if (pts.length < 2) return <span className="wl-meta-note">—</span>
  const vals = pts.map((p) => p.close)
  const min = Math.min(...vals)
  const max = Math.max(...vals)
  const span = max - min || 1
  const w = 74
  const h = 22
  const d = vals
    .map((v, i) => {
      const x = (i / (vals.length - 1)) * w
      const y = h - 2 - ((v - min) / span) * (h - 4)
      return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`
    })
    .join(' ')
  const color = positive === null ? 'var(--wl-ink-muted)' : positive ? 'var(--wl-pos)' : 'var(--wl-neg)'
  return (
    <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} aria-hidden="true" style={{ display: 'block' }}>
      <path d={d} fill="none" stroke={color} strokeWidth={1.75} strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  )
}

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

export function OverviewWorkspace({
  entries,
  niftySeries,
  exposure,
  asOf,
  selectedSymbol,
  onSelectSymbol,
  riskFilter,
  onChangeRiskFilter,
  period,
  onChangePeriod,
  compare,
  onRemoveStock,
  onOpenAddModal,
  onGoToPositions,
}: Props) {
  const [treemapMode, setTreemapMode] = useState<'equal' | 'capital'>('equal')
  const [hoveredTile, setHoveredTile] = useState<string | null>(null)
  const [obsFilter, setObsFilter] = useState<'all' | 'risk' | 'movers'>('all')
  const [search, setSearch] = useState('')
  const [sortKey, setSortKey] = useState<Field>('rank')
  const [sortDesc, setSortDesc] = useState(false)
  const [obsOnlyFilter, setObsOnlyFilter] = useState(false)
  const [showColPicker, setShowColPicker] = useState(false)
  const [extraCols, setExtraCols] = useState<Record<string, boolean>>({
    liquidity: false,
    delivery: false,
    beta: false,
    position: exposure.sizedCount > 0,
  })
  const [selectedMulti, setSelectedMulti] = useState<string[]>([])
  const [page, setPage] = useState(1)
  const [relMode, setRelMode] = useState<'watchlist' | 'stock' | 'drawdown'>('watchlist')
  const [relWeightMode, setRelWeightMode] = useState<'equal' | 'position'>('equal')
  const [relLookback, setRelLookback] = useState<21 | 63 | 126 | 252>(63)
  const [rankFilter, setRankFilter] = useState<'all' | 'gainers' | 'decliners' | 'selected'>('all')

  const analyticsBySymbol = useMemo(
    () => new Map(entries.filter((e) => e.analytics).map((e) => [e.holding.symbol, e.analytics!])),
    [entries],
  )
  const posValueBySymbol = useMemo(
    () => new Map(exposure.positions.map((p) => [p.symbol, p])),
    [exposure.positions],
  )

  const dist = useMemo(() => getRiskDistribution(entries.map((e) => e.row), entries.length), [entries])
  const availableAnalyticsCount = useMemo(
    () => entries.filter((e) => e.analytics && !e.row?.volatility_warning).length,
    [entries],
  )

  // Widget 03 Treemap
  const treemapTiles = useMemo(() => {
    const items = entries.map((e) => {
      const pos = posValueBySymbol.get(e.holding.symbol)
      const weight = treemapMode === 'capital' && exposure.sizedCount > 0 ? pos?.value ?? 0 : 1
      return { symbol: e.holding.symbol, weight }
    })
    return computeTreemapTiles(items)
  }, [entries, treemapMode, exposure.sizedCount, posValueBySymbol])

  // Widget 05 Observations
  const observations = useMemo(
    () =>
      buildPersonalObservations(
        entries.map((e) => e.row).filter((r): r is NonNullable<typeof r> => Boolean(r)),
        analyticsBySymbol,
        asOf,
      ),
    [entries, analyticsBySymbol, asOf],
  )
  const obsSymbols = useMemo(() => new Set(observations.map((o) => o.symbol)), [observations])
  const filteredObservations = useMemo(() => {
    if (obsFilter === 'all') return observations
    return observations
      .map((g) => ({
        ...g,
        items: g.items.filter((it) =>
          obsFilter === 'risk'
            ? ['data_quality', 'liquidity', 'model_disagreement'].includes(it.kind)
            : ['rank_move', 'volume_delivery', 'ownership_shift'].includes(it.kind),
        ),
      }))
      .filter((g) => g.items.length > 0)
  }, [observations, obsFilter])

  // Widget 04 Table filtering + sorting + pagination
  const filteredEntries = useMemo(() => {
    const q = search.trim().toLowerCase()
    const base = entries.filter((e) => {
      if (q) {
        const name = e.row?.name ?? e.analytics?.name ?? ''
        if (!e.holding.symbol.toLowerCase().includes(q) && !name.toLowerCase().includes(q)) return false
      }
      if (riskFilter !== 'all') {
        const t = e.row ? swing(e.row) : null
        if (riskFilter === 'calm' && t !== 0) return false
        if (riskFilter === 'normal' && t !== 1) return false
        if (riskFilter === 'turbulent' && t !== 2) return false
        if (riskFilter === 'unavailable' && t !== null) return false
      }
      if (obsOnlyFilter && !obsSymbols.has(e.holding.symbol)) return false
      return true
    })
    const withRow = base.filter((e) => e.row)
    const withoutRow = base.filter((e) => !e.row)
    const sortedRows = sortRows(
      withRow.map((e) => e.row!),
      sortKey,
      sortDesc,
    )
    const entryMap = new Map(withRow.map((e) => [e.holding.symbol, e]))
    return [...sortedRows.map((r) => entryMap.get(r.symbol)!), ...withoutRow]
  }, [entries, search, riskFilter, obsOnlyFilter, obsSymbols, sortKey, sortDesc])

  const pageSize = 15
  const totalPages = Math.max(1, Math.ceil(filteredEntries.length / pageSize))
  const safePage = Math.min(page, totalPages)
  const pagedEntries = filteredEntries.slice((safePage - 1) * pageSize, safePage * pageSize)

  // Widget 06 Relative Performance
  const relPerf = useMemo(() => {
    const items = entries.map((e) => e.analytics).filter((a): a is NonNullable<typeof a> => Boolean(a))
    if (relMode === 'stock' && selectedSymbol) {
      const one = items.filter((i) => i.symbol === selectedSymbol)
      return buildRelativePerformanceSeries(one, niftySeries, relLookback)
    }
    const weights =
      relWeightMode === 'position' && exposure.sizedCount > 0
        ? Object.fromEntries(exposure.positions.map((p) => [p.symbol, p.value]))
        : undefined
    return buildRelativePerformanceSeries(items, niftySeries, relLookback, weights)
  }, [entries, niftySeries, relMode, selectedSymbol, relWeightMode, exposure, relLookback])

  // Widget 07 Rank Movement
  const rankTrajectories = useMemo(() => {
    const list = entries
      .map((e) => {
        const hist = (e.analytics?.rank_history ?? []).slice(-12)
        if (hist.length < 2 || e.row?.volatility_warning) return null
        const first = hist[0]
        const last = hist[hist.length - 1]
        const delta = first.rank - last.rank
        return { symbol: e.holding.symbol, hist, first, last, delta }
      })
      .filter((x): x is NonNullable<typeof x> => Boolean(x))

    if (rankFilter === 'selected' && selectedSymbol) return list.filter((x) => x.symbol === selectedSymbol)
    if (rankFilter === 'gainers') return [...list].filter((x) => x.delta > 0).sort((a, b) => b.delta - a.delta).slice(0, 6)
    if (rankFilter === 'decliners') return [...list].filter((x) => x.delta < 0).sort((a, b) => a.delta - b.delta).slice(0, 6)
    return list.slice(0, 10)
  }, [entries, rankFilter, selectedSymbol])

  const toggleSort = (field: Field) => {
    if (sortKey === field) setSortDesc((d) => !d)
    else {
      setSortKey(field)
      setSortDesc(field !== 'rank' && field !== 'company')
    }
  }

  return (
    <div className="wl-bento">
      {/* Widget 01 — Watchlist Overview (4 cols) */}
      <article className="wl-card wl-card--warm wl-col-4" aria-label="Watchlist Overview">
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

      {/* Widget 02 — Watchlist Risk Distribution (8 cols) */}
      <article className="wl-card wl-card--lemon wl-col-8" aria-label="Watchlist Risk Distribution">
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

      {/* Widget 03 — Watchlist Performance Treemap (7 cols) */}
      <article className="wl-card wl-col-7" aria-label="Watchlist Performance">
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

      {/* Widget 05 — Personal Observations (5 cols) */}
      <article className="wl-card wl-card--peach wl-col-5" aria-label="Personal Observations">
        <WatchlistHeading
          line1="PERSONAL"
          line2="OBSERVATIONS"
          right={
            <div className="wl-seg" role="tablist" aria-label="Filter observations">
              {(['all', 'risk', 'movers'] as const).map((f) => (
                <button
                  key={f}
                  type="button"
                  role="tab"
                  aria-selected={obsFilter === f}
                  onClick={() => setObsFilter(f)}
                >
                  {f === 'all' ? 'All' : f === 'risk' ? 'Risk & Data' : 'Movers'}
                </button>
              ))}
            </div>
          }
        />
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10, maxHeight: 300, overflowY: 'auto' }}>
          {filteredObservations.length === 0 ? (
            <div className="wl-meta-note">No noteworthy anomalies or shifts detected for the current filter.</div>
          ) : (
            filteredObservations.map((group) => (
              <div
                key={group.symbol}
                style={{
                  background: 'var(--wl-surface)',
                  borderRadius: 12,
                  padding: '10px 12px',
                  border: selectedSymbol === group.symbol ? '1.5px solid var(--wl-ink)' : '1px solid var(--wl-border)',
                  display: 'flex',
                  flexDirection: 'column',
                  gap: 6,
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <button
                    type="button"
                    onClick={() => onSelectSymbol(group.symbol)}
                    style={{
                      background: 'none',
                      border: 'none',
                      padding: 0,
                      fontWeight: 700,
                      fontSize: 13.5,
                      color: 'var(--wl-ink)',
                      cursor: 'pointer',
                    }}
                  >
                    {group.symbol}
                  </button>
                  <span className="wl-meta-note">{group.asOf ?? 'Latest'}</span>
                </div>
                {group.items.map((it, idx) => (
                  <div key={idx} style={{ display: 'flex', justifyContent: 'space-between', gap: 8, fontSize: 12.5 }}>
                    <span style={{ color: 'var(--wl-ink-muted)' }}>
                      <strong style={{ color: 'var(--wl-ink)' }}>{it.title}:</strong> {it.detail}
                    </span>
                    <span className="wl-pill wl-num" style={{ flexShrink: 0, height: 'fit-content' }}>
                      {it.supportingValue}
                    </span>
                  </div>
                ))}
              </div>
            ))
          )}
        </div>
      </article>

      {/* Widget 04 — Interactive Watchlist Workspace (12 cols) */}
      <article className="wl-card wl-col-12" aria-label="My Stocks Workspace">
        <WatchlistHeading
          line1="MY STOCKS"
          line2="WORKSPACE"
          right={
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
              <div style={{ position: 'relative' }}>
                <Search size={14} style={{ position: 'absolute', left: 10, top: '50%', transform: 'translateY(-50%)', color: 'var(--wl-ink-muted)' }} />
                <input
                  type="search"
                  aria-label="Filter watched stocks"
                  placeholder="Filter ticker or company"
                  value={search}
                  onChange={(e) => {
                    setSearch(e.target.value)
                    setPage(1)
                  }}
                  style={{
                    padding: '7px 10px 7px 30px',
                    borderRadius: 10,
                    border: '1px solid var(--wl-border-strong)',
                    background: 'var(--wl-surface-subtle)',
                    color: 'var(--wl-ink)',
                    fontSize: 13,
                    width: 200,
                  }}
                />
              </div>
              <button
                type="button"
                className="wl-btn-secondary"
                onClick={() => setObsOnlyFilter((v) => !v)}
                aria-pressed={obsOnlyFilter}
              >
                Observations ({obsSymbols.size})
              </button>
              <div className="wl-popover-wrap">
                <button
                  type="button"
                  className="wl-btn-secondary"
                  onClick={() => setShowColPicker((v) => !v)}
                  aria-expanded={showColPicker}
                >
                  <SlidersHorizontal size={14} /> Columns
                </button>
                {showColPicker && (
                  <div className="wl-popover" role="dialog" aria-label="Choose optional columns">
                    <strong style={{ fontSize: 12.5 }}>Optional columns</strong>
                    {(
                      [
                        ['liquidity', 'Trading-impact probability'],
                        ['delivery', 'High-delivery probability'],
                        ['beta', 'Historical 60d beta'],
                        ['position', 'Position value & weight'],
                      ] as const
                    ).map(([key, label]) => (
                      <label key={key} style={{ display: 'flex', alignItems: 'center', gap: 8, fontSize: 13, cursor: 'pointer' }}>
                        <input
                          type="checkbox"
                          checked={extraCols[key]}
                          onChange={(e) => setExtraCols((prev) => ({ ...prev, [key]: e.target.checked }))}
                        />
                        {label}
                      </label>
                    ))}
                  </div>
                )}
              </div>
              {selectedMulti.length > 0 && (
                <button
                  type="button"
                  className="wl-btn-primary"
                  onClick={() => {
                    for (const sym of selectedMulti) {
                      if (!compare.includes(sym)) toggleCompare(sym)
                    }
                    setSelectedMulti([])
                  }}
                >
                  <GitCompareArrows size={14} /> Add {selectedMulti.length} to Compare ({compare.length}/4)
                </button>
              )}
            </div>
          }
        />

        <div className="wl-table-wrap">
          <table className="wl-table">
            <thead>
              <tr>
                <th style={{ width: 28 }}>
                  <input
                    type="checkbox"
                    aria-label="Select visible stocks"
                    checked={pagedEntries.length > 0 && pagedEntries.every((e) => selectedMulti.includes(e.holding.symbol))}
                    onChange={(e) => {
                      if (e.target.checked) setSelectedMulti(pagedEntries.map((x) => x.holding.symbol))
                      else setSelectedMulti([])
                    }}
                  />
                </th>
                <th onClick={() => toggleSort('company')} style={{ cursor: 'pointer' }}>Company</th>
                <th>21D Trend</th>
                <th className="wl-num-col" onClick={() => toggleSort('close')} style={{ cursor: 'pointer' }}>Close</th>
                <th className="wl-num-col">{period}D Return</th>
                <th className="wl-num-col" onClick={() => toggleSort('rank')} style={{ cursor: 'pointer' }}>Rank</th>
                <th className="wl-num-col" onClick={() => toggleSort('rank_change')} style={{ cursor: 'pointer' }}>Move</th>
                <th className="wl-num-col" onClick={() => toggleSort('daily_rms_return')} style={{ cursor: 'pointer' }}>Daily RMS</th>
                <th className="wl-num-col" onClick={() => toggleSort('raw_return_floor')} style={{ cursor: 'pointer' }}>21D Downside</th>
                {extraCols.liquidity && <th className="wl-num-col">Impact Prob.</th>}
                {extraCols.delivery && <th className="wl-num-col">Delivery Prob.</th>}
                {extraCols.beta && <th className="wl-num-col">Beta 60D</th>}
                {extraCols.position && <th className="wl-num-col">Position</th>}
                <th className="wl-num-col">Actions</th>
              </tr>
            </thead>
            <tbody>
              {pagedEntries.map((e) => {
                const sym = e.holding.symbol
                const r = e.row
                const a = e.analytics
                const ret = getPeriodReturn(r, a, period)
                const pos = posValueBySymbol.get(sym)
                const isSel = selectedSymbol === sym
                const inCompare = compare.includes(sym)
                return (
                  <tr
                    key={sym}
                    className={isSel ? 'is-selected' : ''}
                    onClick={() => onSelectSymbol(sym)}
                  >
                    <td onClick={(ev) => ev.stopPropagation()}>
                      <input
                        type="checkbox"
                        aria-label={`Select ${sym}`}
                        checked={selectedMulti.includes(sym)}
                        onChange={(ev) => {
                          setSelectedMulti((prev) =>
                            ev.target.checked ? [...prev, sym] : prev.filter((s) => s !== sym),
                          )
                        }}
                      />
                    </td>
                    <td>
                      <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                          <strong>{sym}</strong>
                          {r?.volatility_warning && <span className="wl-pill wl-pill--warn">Quarantined</span>}
                        </div>
                        <span className="wl-meta-note" style={{ fontSize: 11.5 }}>
                          {cleanName(r?.name ?? a?.name ?? sym)}
                        </span>
                      </div>
                    </td>
                    <td>
                      <MiniSpark prices={a?.prices ?? []} positive={ret === null ? null : ret >= 0} />
                    </td>
                    <td className="wl-num-col wl-num">{priceInr(r?.close ?? a?.close)}</td>
                    <td className="wl-num-col wl-num" style={{ color: ret === null ? 'var(--wl-ink-muted)' : ret >= 0 ? 'var(--wl-pos)' : 'var(--wl-neg)', fontWeight: 600 }}>
                      {ret !== null ? signed(ret) : '—'}
                    </td>
                    <td className="wl-num-col wl-num">
                      {r && !r.volatility_warning && valid(r.rank) ? `${fmtRank(r.rank)} / ${r.size}` : '—'}
                    </td>
                    <td className="wl-num-col wl-num">
                      {r && !r.volatility_warning && valid(r.rank_change) ? (
                        <span className={`wl-pill ${r.rank_change > 0 ? 'wl-pill--pos' : r.rank_change < 0 ? 'wl-pill--neg' : ''}`}>
                          {r.rank_change > 0 ? `+${r.rank_change}` : r.rank_change}
                        </span>
                      ) : (
                        '—'
                      )}
                    </td>
                    <td className="wl-num-col wl-num">
                      {r && !r.volatility_warning ? dailyMove(r.daily_rms_return) ?? '—' : '—'}
                    </td>
                    <td className="wl-num-col wl-num">
                      {r && !r.volatility_warning && valid(r.raw_return_floor) ? signed(r.raw_return_floor) : '—'}
                    </td>
                    {extraCols.liquidity && (
                      <td className="wl-num-col wl-num">
                        {r && !r.volatility_warning && valid(r.liquidity_probability) ? pct(r.liquidity_probability) : '—'}
                      </td>
                    )}
                    {extraCols.delivery && (
                      <td className="wl-num-col wl-num">
                        {r && !r.volatility_warning && valid(r.settlement_delivery_probability)
                          ? pct(r.settlement_delivery_probability)
                          : '—'}
                      </td>
                    )}
                    {extraCols.beta && (
                      <td className="wl-num-col wl-num">{a && valid(a.beta_60) ? `${fixed(a.beta_60, 2)}×` : '—'}</td>
                    )}
                    {extraCols.position && (
                      <td className="wl-num-col wl-num">
                        {pos ? `${wholeInr(pos.value)} (${(pos.weight * 100).toFixed(1)}%)` : '—'}
                      </td>
                    )}
                    <td className="wl-num-col" onClick={(ev) => ev.stopPropagation()}>
                      <div style={{ display: 'inline-flex', gap: 6 }}>
                        <button
                          type="button"
                          className="wl-icon-btn"
                          title={inCompare ? 'In Compare basket' : compare.length >= 4 ? 'Compare basket full (4/4)' : 'Add to Compare'}
                          onClick={() => toggleCompare(sym)}
                          style={inCompare ? { borderColor: 'var(--wl-ink)', background: 'var(--wl-blue)' } : undefined}
                        >
                          <GitCompareArrows size={14} />
                        </button>
                        <Link href={stockPath(sym)} className="wl-icon-btn" title={`Open ${sym} dossier`} aria-label={`Open ${sym} dossier`}>
                          <ArrowUpRight size={14} />
                        </Link>
                        <button
                          type="button"
                          className="wl-icon-btn"
                          title={`Remove ${sym}`}
                          aria-label={`Remove ${sym}`}
                          onClick={() => onRemoveStock(sym)}
                        >
                          <Trash2 size={14} />
                        </button>
                      </div>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>

        {totalPages > 1 && (
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 12.5 }}>
            <span className="wl-meta-note wl-num">
              Showing {(safePage - 1) * pageSize + 1}–{Math.min(safePage * pageSize, filteredEntries.length)} of {filteredEntries.length}
            </span>
            <div style={{ display: 'flex', gap: 6 }}>
              <button type="button" className="wl-btn-secondary" disabled={safePage <= 1} onClick={() => setPage((p) => p - 1)}>
                Prev
              </button>
              <button type="button" className="wl-btn-secondary" disabled={safePage >= totalPages} onClick={() => setPage((p) => p + 1)}>
                Next
              </button>
            </div>
          </div>
        )}
      </article>

      {/* Widget 06 — Relative Historical Performance (7 cols) */}
      <article className="wl-card wl-card--blue wl-col-7" aria-label="Relative Historical Performance">
        <WatchlistHeading
          line1="RELATIVE"
          line2="PERFORMANCE"
          right={
            <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
              <div className="wl-seg" role="tablist" aria-label="Chart mode">
                <button type="button" role="tab" aria-selected={relMode === 'watchlist'} onClick={() => setRelMode('watchlist')}>
                  vs NIFTY
                </button>
                <button type="button" role="tab" aria-selected={relMode === 'stock'} onClick={() => setRelMode('stock')}>
                  {selectedSymbol ?? 'Stock'}
                </button>
                <button type="button" role="tab" aria-selected={relMode === 'drawdown'} onClick={() => setRelMode('drawdown')}>
                  Drawdown
                </button>
              </div>
              {exposure.sizedCount > 0 && relMode !== 'stock' && (
                <div className="wl-seg" role="tablist" aria-label="Weighting mode">
                  <button type="button" role="tab" aria-selected={relWeightMode === 'equal'} onClick={() => setRelWeightMode('equal')}>
                    Equal
                  </button>
                  <button type="button" role="tab" aria-selected={relWeightMode === 'position'} onClick={() => setRelWeightMode('position')}>
                    Sized
                  </button>
                </div>
              )}
              <div className="wl-seg" role="tablist" aria-label="Lookback sessions">
                {([21, 63, 126, 252] as const).map((lb) => (
                  <button key={lb} type="button" role="tab" aria-selected={relLookback === lb} onClick={() => setRelLookback(lb)}>
                    {lb}D
                  </button>
                ))}
              </div>
            </div>
          }
        />
        {relPerf.points.length < 2 ? (
          <div className="wl-meta-note">Insufficient aligned trading history across watched stocks and NIFTY 50.</div>
        ) : (
          <>
            {(() => {
              const last = relPerf.points[relPerf.points.length - 1]
              const vals =
                relMode === 'drawdown'
                  ? relPerf.points.flatMap((p) => [p.drawdownPct, p.niftyDrawdownPct])
                  : relPerf.points.flatMap((p) => [p.watchlistIndex, p.niftyIndex])
              const min = Math.min(...vals)
              const max = Math.max(...vals)
              const span = max - min || 1
              const w = 620
              const h = 190
              const pad = 14
              const pathFor = (fn: (p: (typeof relPerf.points)[0]) => number) =>
                relPerf.points
                  .map((p, i) => {
                    const x = pad + (i / (relPerf.points.length - 1)) * (w - pad * 2)
                    const y = h - pad - ((fn(p) - min) / span) * (h - pad * 2)
                    return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`
                  })
                  .join(' ')
              const dWatch = pathFor((p) => (relMode === 'drawdown' ? p.drawdownPct : p.watchlistIndex))
              const dNifty = pathFor((p) => (relMode === 'drawdown' ? p.niftyDrawdownPct : p.niftyIndex))
              return (
                <>
                  <div style={{ display: 'flex', flexWrap: 'wrap', gap: 18, alignItems: 'baseline' }}>
                    <div>
                      <span className="wl-meta-note">{relMode === 'stock' ? selectedSymbol : 'Basket'}</span>
                      <div className="wl-sub-num wl-num">
                        {relMode === 'drawdown'
                          ? `${last.drawdownPct.toFixed(2)}%`
                          : `${last.watchlistIndex >= 100 ? '+' : ''}${(last.watchlistIndex - 100).toFixed(2)}%`}
                      </div>
                    </div>
                    <div>
                      <span className="wl-meta-note">NIFTY 50</span>
                      <div className="wl-sub-num wl-num" style={{ color: 'var(--wl-ink-muted)' }}>
                        {relMode === 'drawdown'
                          ? `${last.niftyDrawdownPct.toFixed(2)}%`
                          : `${last.niftyIndex >= 100 ? '+' : ''}${(last.niftyIndex - 100).toFixed(2)}%`}
                      </div>
                    </div>
                    {relMode !== 'drawdown' && (
                      <div>
                        <span className="wl-meta-note">Spread vs NIFTY</span>
                        <div
                          className="wl-sub-num wl-num"
                          style={{ color: last.spreadPct >= 0 ? 'var(--wl-pos)' : 'var(--wl-neg)' }}
                        >
                          {last.spreadPct >= 0 ? '+' : ''}
                          {last.spreadPct.toFixed(2)} pp
                        </div>
                      </div>
                    )}
                  </div>
                  <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 190, display: 'block' }} role="img" aria-label="Relative performance chart">
                    <path d={dNifty} fill="none" stroke="var(--wl-ink-muted)" strokeWidth={1.75} strokeDasharray="4 4" />
                    <path d={dWatch} fill="none" stroke="var(--wl-ink)" strokeWidth={2.5} strokeLinecap="round" />
                  </svg>
                </>
              )
            })()}
            <div className="wl-meta-note">
              {relPerf.weightingLabel} rebased to 100 on {relPerf.startDate} → {relPerf.endDate} · {relPerf.includedSymbols.length} included
              {relPerf.excludedSymbols.length > 0 ? ` (${relPerf.excludedSymbols.length} excluded due to missing/quarantined history)` : ''}. Hypothetical retrospective simulation, not realised profit.
            </div>
          </>
        )}
      </article>

      {/* Widget 07 — Rank Movement (5 cols) */}
      <article className="wl-card wl-card--mint wl-col-5" aria-label="Rank Movement">
        <WatchlistHeading
          line1="RANK"
          line2="MOVEMENT"
          right={
            <div className="wl-seg" role="tablist" aria-label="Rank trajectory filter">
              {(['all', 'gainers', 'decliners', 'selected'] as const).map((f) => (
                <button key={f} type="button" role="tab" aria-selected={rankFilter === f} onClick={() => setRankFilter(f)}>
                  {f === 'all' ? 'All' : f === 'gainers' ? 'Gainers' : f === 'decliners' ? 'Decliners' : 'Selected'}
                </button>
              ))}
            </div>
          }
        />
        {rankTrajectories.length === 0 ? (
          <div className="wl-meta-note">No eligible saved rank trajectories for the current selection.</div>
        ) : (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            {rankTrajectories.map((item) => {
              const isSel = selectedSymbol === item.symbol
              const w = 160
              const h = 28
              const d = item.hist
                .map((pt, i) => {
                  const x = (i / Math.max(1, item.hist.length - 1)) * w
                  const y = h - 4 - (pt.percentile / 100) * (h - 8)
                  return `${i === 0 ? 'M' : 'L'}${x.toFixed(1)},${y.toFixed(1)}`
                })
                .join(' ')
              return (
                <button
                  key={item.symbol}
                  type="button"
                  onClick={() => onSelectSymbol(item.symbol)}
                  style={{
                    display: 'grid',
                    gridTemplateColumns: '84px 1fr auto',
                    alignItems: 'center',
                    gap: 10,
                    padding: '6px 10px',
                    borderRadius: 10,
                    background: 'var(--wl-surface)',
                    border: isSel ? '1.5px solid var(--wl-ink)' : '1px solid var(--wl-border)',
                    cursor: 'pointer',
                    color: 'var(--wl-ink)',
                    textAlign: 'left',
                  }}
                >
                  <strong style={{ fontSize: 12.5 }}>{item.symbol}</strong>
                  <svg viewBox={`0 0 ${w} ${h}`} style={{ width: '100%', height: 28 }} aria-hidden="true">
                    <path d={d} fill="none" stroke={item.delta >= 0 ? 'var(--wl-pos)' : 'var(--wl-neg)'} strokeWidth={2} strokeDasharray="3 2" />
                    {item.hist.map((pt, idx) => (
                      <circle
                        key={idx}
                        cx={(idx / Math.max(1, item.hist.length - 1)) * w}
                        cy={h - 4 - (pt.percentile / 100) * (h - 8)}
                        r={2.2}
                        fill="var(--wl-ink)"
                      />
                    ))}
                  </svg>
                  <span className="wl-num" style={{ fontSize: 12, fontWeight: 600 }}>
                    #{item.first.rank} → #{item.last.rank}{' '}
                    <span style={{ color: item.delta >= 0 ? 'var(--wl-pos)' : 'var(--wl-neg)' }}>
                      ({item.delta >= 0 ? `+${item.delta}` : item.delta})
                    </span>
                  </span>
                </button>
              )
            })}
            <span className="wl-meta-note">
              Saved rank observations plotted by cohort percentile (higher = better relative rank). Discrete points are never interpolated.
            </span>
          </div>
        )}
      </article>
    </div>
  )
}
