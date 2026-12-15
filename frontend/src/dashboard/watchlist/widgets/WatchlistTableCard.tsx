import { useMemo, useState } from 'react'
import { ArrowUpRight, GitCompareArrows, RotateCcw, Search, SlidersHorizontal, Trash2 } from 'lucide-react'
import { WatchlistHeading } from '../WatchlistHeading'
import type { WatchlistEntry } from '../useWatchlistData'
import { getPeriodReturn, type PeriodSessions, type PricePoint } from '../watchlistMetrics'
import type { RiskFilter } from '../OverviewWorkspace'
import type { PortfolioExposure } from '../../portfolioExposure'
import { sortRows, swing } from '../../selectors'
import { cleanName, dailyMove, fixed, pct, priceInr, rank as fmtRank, signed, valid, wholeInr } from '../../format'
import { Link } from '../../ui'
import { stockPath } from '../../context'
import { toggleCompare } from '../../personalStore'
import type { Field } from '../../copy'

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

type Props = {
  entries: WatchlistEntry[]
  obsSymbols: Set<string>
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
  obsSymbols,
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
  const [sortKey, setSortKey] = useState<Field>('rank')
  const [sortDesc, setSortDesc] = useState(false)
  const [obsOnlyFilter, setObsOnlyFilter] = useState(false)
  const [showColPicker, setShowColPicker] = useState(false)
  const [extraCols, setExtraCols] = useState<Record<string, boolean>>({
    liquidity: false,
    delivery: false,
    beta: false,
    position: exposureSizedCount > 0,
  })
  const [selectedMulti, setSelectedMulti] = useState<string[]>([])
  const [page, setPage] = useState(1)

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

  const toggleSort = (field: Field) => {
    if (sortKey === field) setSortDesc((d) => !d)
    else {
      setSortKey(field)
      setSortDesc(field !== 'rank' && field !== 'company')
    }
  }

  return (
    <article className="wl-card wl-col-12" aria-label="My Stocks Workspace">
      <WatchlistHeading
        line1="MY STOCKS"
        line2="WORKSPACE"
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
              <th className="wl-num-col" onClick={() => toggleSort('daily_rms_return')} style={{ cursor: 'pointer' }}>Expected daily move</th>
              <th className="wl-num-col" onClick={() => toggleSort('raw_return_floor')} style={{ cursor: 'pointer' }}>21D Downside</th>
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

      <div className="wl-mobile-cards" aria-label="Watched stocks list">
        {pagedEntries.map((e) => {
          const sym = e.holding.symbol
          const r = e.row
          const a = e.analytics
          const ret = getPeriodReturn(r, a, period)
          const pos = posValueBySymbol.get(sym)
          const isSel = selectedSymbol === sym
          const inCompare = compare.includes(sym)
          const regimeIdx = r ? swing(r) : null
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
                    <strong style={{ fontSize: 15 }}>{sym}</strong>
                    <span className={`wl-pill ${regimeIdx === 2 ? 'wl-pill--neg' : regimeIdx === 0 ? 'wl-pill--pos' : ''}`}>
                      {regimeLabel}
                    </span>
                    {r?.volatility_warning && <span className="wl-pill wl-pill--warn">Quarantined</span>}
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
                  <strong>{r && !r.volatility_warning ? dailyMove(r.daily_rms_return) ?? '—' : '—'}</strong>
                </div>
                <div>
                  <span className="wl-meta-note">21D Downside</span>
                  <strong>{r && !r.volatility_warning && valid(r.raw_return_floor) ? signed(r.raw_return_floor) : '—'}</strong>
                </div>
                {pos && (
                  <div>
                    <span className="wl-meta-note">Position</span>
                    <strong>{wholeInr(pos.value)} ({(pos.weight * 100).toFixed(1)}%)</strong>
                  </div>
                )}
              </div>
              <div className="wl-mobile-card-actions" onClick={(ev) => ev.stopPropagation()}>
                <button
                  type="button"
                  className="wl-btn-secondary"
                  style={inCompare ? { borderColor: 'var(--wl-ink)', background: 'var(--wl-blue)' } : undefined}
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
  )
}
