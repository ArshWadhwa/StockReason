import { useMemo, useState } from 'react'
import { ArrowUpRight, GitCompareArrows, RotateCcw, Search, SlidersHorizontal, Trash2 } from 'lucide-react'
import { WatchlistHeading } from '../WatchlistHeading'
import type { WatchlistEntry } from '../useWatchlistData'
import { getPeriodReturn, watchedRisk, type PeriodSessions, type PricePoint } from '../watchlistMetrics'
import type { RiskFilter } from '../OverviewWorkspace'
import type { PortfolioExposure } from '../../portfolioExposure'
import { swing } from '../../selectors'
import { cleanName, dailyMove, fixed, pct, priceInr, rank as fmtRank, signed, valid, wholeInr } from '../../format'
import { Link } from '../../ui'
import { stockPath } from '../../context'
import { setCompare, toggleCompare } from '../../personalStore'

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

const sortLabels = {
  company: 'Company',
  close: 'Close',
  return: 'Return',
  rank: 'Rank',
  rank_change: 'Move',
  daily_rms_return: 'Expected daily move',
  raw_return_floor: '21D downside',
}

type SortKey = keyof typeof sortLabels

function sortValue(entry: WatchlistEntry, field: SortKey, period: PeriodSessions) {
  const { holding, row, analytics } = entry
  const risk = watchedRisk(row, analytics)
  switch (field) {
    case 'company': return row?.name ?? analytics?.name ?? holding.symbol
    case 'close': return row?.close ?? analytics?.close
    case 'return': return getPeriodReturn(row, analytics, period)
    case 'rank': return !risk.volatility_warning ? row?.rank : null
    case 'rank_change': return !risk.volatility_warning ? row?.rank_change : null
    case 'daily_rms_return': return !risk.volatility_warning ? risk.daily_rms_return : null
    case 'raw_return_floor': return !risk.volatility_warning ? risk.raw_return_floor : null
  }
}

type Props = {
  entries: WatchlistEntry[]
  watch: WatchlistEntry[]
  posValueBySymbol: Map<string, PortfolioExposure['positions'][number]>
  exposureSizedCount: number
  riskFilter: RiskFilter
  onChangeRiskFilter: (next: RiskFilter) => void
  period: PeriodSessions
  selectedSymbol: string | null
  onSelectSymbol: (symbol: string) => void
  compare: string[]
  onRemoveStock: (symbol: string) => void
}

export function WatchlistTableCard({
  entries,
  watch,
  posValueBySymbol,
  exposureSizedCount,
  riskFilter,
  onChangeRiskFilter,
  period,
  selectedSymbol,
  onSelectSymbol,
  compare,
  onRemoveStock,
}: Props) {
  const [search, setSearch] = useState('')
  const [sortKey, setSortKey] = useState<SortKey>('company')
  const [sortDesc, setSortDesc] = useState(false)
  const [showColPicker, setShowColPicker] = useState(false)
  const [extraCols, setExtraCols] = useState<Record<string, boolean>>({
    liquidity: false,
    delivery: false,
    beta: false,
    position: exposureSizedCount > 0,
  })
  const [checkedSymbols, setSelectedMulti] = useState<string[]>([])
  const selectedMulti = checkedSymbols.filter((symbol) => watch.some((e) => e.holding.symbol === symbol))
  const addable = selectedMulti.filter((symbol) => !compare.includes(symbol))
  const canAdd = Math.min(addable.length, 4 - compare.length)
  const [page, setPage] = useState({ index: 1, filter: riskFilter })
  const goToPage = (index: number) => setPage({ index, filter: riskFilter })

  const filteredEntries = useMemo(() => {
    const q = search.trim().toLowerCase()
    return entries
      .filter(({ holding, row, analytics }) =>
        holding.symbol.toLowerCase().includes(q) || (row?.name ?? analytics?.name ?? '').toLowerCase().includes(q),
      )
      .map((entry) => ({ entry, value: sortValue(entry, sortKey, period) }))
      .sort((a, b) => {
        if (a.value == null) return b.value == null ? 0 : 1
        if (b.value == null) return -1
        const difference = typeof a.value === 'number' && typeof b.value === 'number'
          ? a.value - b.value
          : String(a.value).localeCompare(String(b.value))
        return (sortDesc ? -difference : difference) || a.entry.holding.symbol.localeCompare(b.entry.holding.symbol)
      })
      .map(({ entry }) => entry)
  }, [entries, search, period, sortKey, sortDesc])

  const pageSize = 15
  const totalPages = Math.max(1, Math.ceil(filteredEntries.length / pageSize))
  const safePage = page.filter === riskFilter ? Math.min(page.index, totalPages) : 1
  const pagedEntries = filteredEntries.slice((safePage - 1) * pageSize, safePage * pageSize)

  const toggleSort = (field: SortKey) => {
    if (sortKey === field) setSortDesc((d) => !d)
    else {
      setSortKey(field)
      setSortDesc(!['rank', 'company', 'raw_return_floor'].includes(field))
    }
    goToPage(1)
  }

  const setChecked = (symbol: string, checked: boolean) =>
    setSelectedMulti(checked ? [...new Set([...selectedMulti, symbol])] : selectedMulti.filter((s) => s !== symbol))
  const showRank = filteredEntries.some(({ row }) => row && !row.volatility_warning && valid(row.rank))
  const showMove = filteredEntries.some(({ row }) => row && !row.volatility_warning && valid(row.rank_change))
  const mobileSortKeys = (Object.keys(sortLabels) as SortKey[]).filter((key) =>
    key === sortKey || ((key !== 'rank' || showRank) && (key !== 'rank_change' || showMove)),
  )

  const sortHeading = (field: SortKey, label = sortLabels[field]) => (
    <th className={field === 'company' ? undefined : 'wl-num-col'}
      aria-sort={sortKey === field ? (sortDesc ? 'descending' : 'ascending') : undefined}>
      <button type="button" className="wl-table-sort" onClick={() => toggleSort(field)}>
        {label}{sortKey === field && <span aria-hidden="true">{sortDesc ? ' ↓' : ' ↑'}</span>}
      </button>
    </th>
  )

  return (
    <article className="wl-card wl-col-12" aria-label="My Stocks Workspace">
      <WatchlistHeading
        line1="WATCHED"
        line2="STOCKS"
        right={
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, alignItems: 'center' }}>
            {riskFilter !== 'all' && (
              <button
                type="button"
                className="wl-btn-secondary"
                onClick={() => onChangeRiskFilter('all')}
                title="Clear regime filter"
              >
                <RotateCcw size={13} /> Regime: {riskFilter} ×
              </button>
            )}
            <div style={{ position: 'relative' }}>
              <Search size={14} style={{ position: 'absolute', left: 10, top: '50%', transform: 'translateY(-50%)', color: 'var(--wl-ink-muted)' }} />
              <input
                type="search"
                aria-label="Filter watched stocks"
                placeholder="Filter ticker or company"
                value={search}
                onChange={(e) => {
                  setSearch(e.target.value)
                  goToPage(1)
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
                      ['liquidity', 'Trading cost risk'],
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
              <>
                <button type="button" className="wl-btn-secondary" onClick={() => setSelectedMulti([])}>
                  Clear checked stocks
                </button>
                <button
                  type="button"
                  className="wl-btn-primary"
                  disabled={canAdd === 0}
                  onClick={() => {
                    setCompare([...compare, ...addable.slice(0, canAdd)])
                    setSelectedMulti(addable.slice(canAdd))
                  }}
                >
                  <GitCompareArrows size={14} /> {canAdd ? `Add ${canAdd} to Compare` : addable.length ? 'Compare is full' : 'Checked stocks already in Compare'}
                </button>
              </>
            )}
          </div>
        }
      />

      {!filteredEntries.length ? (
        <div className="wl-empty-results">
          <span>No watched stocks match the current filters.</span>
          <button type="button" className="wl-btn-secondary" onClick={() => {
            setSearch('')
            onChangeRiskFilter('all')
            goToPage(1)
          }}>Clear filters</button>
        </div>
      ) : (
        <>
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
                    const visible = pagedEntries.map((x) => x.holding.symbol)
                    setSelectedMulti(e.target.checked
                      ? [...new Set([...selectedMulti, ...visible])]
                      : selectedMulti.filter((symbol) => !visible.includes(symbol)))
                  }}
                />
              </th>
              {sortHeading('company')}
              <th>21D Trend</th>
              {sortHeading('close')}
              {sortHeading('return', `${period}D Return`)}
              {showRank && sortHeading('rank')}
              {showMove && sortHeading('rank_change')}
              {sortHeading('daily_rms_return')}
              {sortHeading('raw_return_floor')}
              {extraCols.liquidity && <th className="wl-num-col">Cost risk</th>}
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
              const risk = watchedRisk(r, a)
              const ret = getPeriodReturn(r, a, period)
              const pos = posValueBySymbol.get(sym)
              const isSel = selectedSymbol === sym
              const inCompare = compare.includes(sym)
              return (
                <tr
                  key={sym}
                  className={isSel ? 'is-selected' : ''}
                  style={{ cursor: 'pointer' }}
                  onClick={() => onSelectSymbol(sym)}
                  tabIndex={0}
                  aria-selected={isSel}
                  onKeyDown={(event) => {
                    if (event.target === event.currentTarget && ['Enter', ' '].includes(event.key)) {
                      event.preventDefault()
                      onSelectSymbol(sym)
                    }
                  }}
                >
                  <td onClick={(ev) => ev.stopPropagation()}>
                    <input
                      type="checkbox"
                      aria-label={`Select ${sym}`}
                      checked={selectedMulti.includes(sym)}
                      onChange={(ev) => setChecked(sym, ev.target.checked)}
                    />
                  </td>
                  <td>
                    <div style={{ display: 'flex', flexDirection: 'column', gap: 2 }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
                        <Link href={stockPath(sym)} onClick={(event) => event.stopPropagation()}>
                          <strong>{sym}</strong>
                        </Link>
                        {risk.volatility_warning && <span className="wl-pill wl-pill--warn">Quarantined</span>}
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
                  {showRank && <td className="wl-num-col wl-num">
                    {r && !r.volatility_warning && valid(r.rank) ? `${fmtRank(r.rank)} / ${r.size}` : null}
                  </td>}
                  {showMove && <td className="wl-num-col wl-num">
                    {r && !r.volatility_warning && valid(r.rank_change) ? (
                      <span className={`wl-pill ${r.rank_change > 0 ? 'wl-pill--pos' : r.rank_change < 0 ? 'wl-pill--neg' : ''}`}>
                        {r.rank_change > 0 ? `+${r.rank_change}` : r.rank_change}
                      </span>
                    ) : null}
                  </td>}
                  <td className="wl-num-col wl-num">
                    {!risk.volatility_warning ? dailyMove(risk.daily_rms_return) ?? '—' : '—'}
                  </td>
                  <td className="wl-num-col wl-num">
                    {!risk.volatility_warning && valid(risk.raw_return_floor) ? signed(risk.raw_return_floor) : '—'}
                  </td>
                  {extraCols.liquidity && (
                    <td className="wl-num-col wl-num">
                      {!risk.volatility_warning && valid(risk.liquidity_probability) ? pct(risk.liquidity_probability) : '—'}
                    </td>
                  )}
                  {extraCols.delivery && (
                    <td className="wl-num-col wl-num">
                      {!risk.volatility_warning && valid(risk.settlement_delivery_probability)
                        ? pct(risk.settlement_delivery_probability)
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
                        disabled={compare.length >= 4 && !inCompare}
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

      <div className="wl-mobile-cards" aria-label="Watched stocks list">
        <div className="wl-mobile-card-actions">
          <label>
            Sort by{' '}
            <select className="wl-btn-secondary" value={sortKey} onChange={(event) => toggleSort(event.target.value as SortKey)}>
              {mobileSortKeys.map((key) => (
                <option key={key} value={key}>{sortLabels[key]}</option>
              ))}
            </select>
          </label>
          <button type="button" className="wl-btn-secondary" onClick={() => toggleSort(sortKey)}>
            {sortDesc ? 'Descending' : 'Ascending'}
          </button>
        </div>
        {pagedEntries.map((e) => {
          const sym = e.holding.symbol
          const r = e.row
          const a = e.analytics
          const risk = watchedRisk(r, a)
          const ret = getPeriodReturn(r, a, period)
          const pos = posValueBySymbol.get(sym)
          const isSel = selectedSymbol === sym
          const inCompare = compare.includes(sym)
          const regimeIdx = swing(risk)
          const regimeLabel = regimeIdx === 0 ? 'Calm' : regimeIdx === 1 ? 'Normal' : regimeIdx === 2 ? 'Turbulent' : 'Unavailable'
          return (
            <div
              key={sym}
              className={`wl-mobile-card ${isSel ? 'is-selected' : ''}`}
              onClick={() => onSelectSymbol(sym)}
            >
              <div className="wl-mobile-card-head">
                <div style={{ minWidth: 0 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                    <Link href={stockPath(sym)} onClick={(event) => event.stopPropagation()}>
                      <strong style={{ fontSize: 15 }}>{sym}</strong>
                    </Link>
                    <span className={`wl-pill ${regimeIdx === 2 ? 'wl-pill--neg' : regimeIdx === 0 ? 'wl-pill--pos' : ''}`}>
                      {regimeLabel}
                    </span>
                    {risk.volatility_warning && <span className="wl-pill wl-pill--warn">Quarantined</span>}
                  </div>
                  <div className="wl-meta-note" style={{ fontSize: 12, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                    {cleanName(r?.name ?? a?.name ?? sym)}
                  </div>
                </div>
                <div style={{ textAlign: 'right', flexShrink: 0 }}>
                  <div className="wl-num" style={{ fontWeight: 700, fontSize: 15 }}>{priceInr(r?.close ?? a?.close)}</div>
                  <div className="wl-num" style={{ fontSize: 12.5, fontWeight: 600, color: ret === null ? 'var(--wl-ink-muted)' : ret >= 0 ? 'var(--wl-pos)' : 'var(--wl-neg)' }}>
                    {period}D: {ret !== null ? signed(ret) : '—'}
                  </div>
                </div>
              </div>
              <div className="wl-mobile-card-metrics wl-num">
                <div>
                  <span className="wl-meta-note">Expected daily move</span>
                  <strong>{!risk.volatility_warning ? dailyMove(risk.daily_rms_return) ?? '—' : '—'}</strong>
                </div>
                <div>
                  <span className="wl-meta-note">21D Downside</span>
                  <strong>{!risk.volatility_warning && valid(risk.raw_return_floor) ? signed(risk.raw_return_floor) : '—'}</strong>
                </div>
                {pos && (
                  <div>
                    <span className="wl-meta-note">Position</span>
                    <strong>{wholeInr(pos.value)} ({(pos.weight * 100).toFixed(1)}%)</strong>
                  </div>
                )}
              </div>
              <div className="wl-mobile-card-actions" onClick={(ev) => ev.stopPropagation()}>
                <input type="checkbox" aria-label={`Select ${sym}`}
                  checked={selectedMulti.includes(sym)} onChange={(ev) => setChecked(sym, ev.target.checked)} />
                <button
                  type="button"
                  className="wl-btn-secondary"
                  style={inCompare ? { borderColor: 'var(--wl-ink)', background: 'var(--wl-blue)' } : undefined}
                  disabled={compare.length >= 4 && !inCompare}
                  onClick={() => toggleCompare(sym)}
                >
                  <GitCompareArrows size={14} /> {inCompare ? 'In Compare' : 'Compare'}
                </button>
                <div style={{ display: 'inline-flex', gap: 6 }}>
                  <Link href={stockPath(sym)} className="wl-icon-btn" title={`Open ${sym} dossier`} aria-label={`Open ${sym} dossier`}>
                    <ArrowUpRight size={15} />
                  </Link>
                  <button
                    type="button"
                    className="wl-icon-btn"
                    title={`Remove ${sym}`}
                    aria-label={`Remove ${sym}`}
                    onClick={() => onRemoveStock(sym)}
                  >
                    <Trash2 size={15} />
                  </button>
                </div>
              </div>
            </div>
          )
        })}
      </div>

        </>
      )}

      {totalPages > 1 && (
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 12.5 }}>
          <span className="wl-meta-note wl-num">
            Showing {(safePage - 1) * pageSize + 1}–{Math.min(safePage * pageSize, filteredEntries.length)} of {filteredEntries.length}
          </span>
          <div style={{ display: 'flex', gap: 6 }}>
            <button type="button" className="wl-btn-secondary" disabled={safePage <= 1} onClick={() => goToPage(safePage - 1)}>
              Prev
            </button>
            <button type="button" className="wl-btn-secondary" disabled={safePage >= totalPages} onClick={() => goToPage(safePage + 1)}>
              Next
            </button>
          </div>
        </div>
      )}
    </article>
  )
}
