import {
  ArrowDown,
  ArrowUp,
  ArrowUpDown,
  Columns3,
  Eye,
  GitCompare,
  Rows3,
  Star,
} from 'lucide-react'
import { useEffect, useMemo, useState } from 'react'
import { pageSize } from '../constants'
import {
  cleanName,
  compactInr,
  count,
  dailyMove,
  money,
  probability,
  share,
  signed,
  tickerStyle,
  valid,
} from '../format'
import { setCompare, toggleCompare, toggleWatch, usePersonal } from '../personalStore'
import { cost, swing, type Row } from '../selectors'
import { Link } from '../ui'
import type { ResearchMap, ScreenerView } from './screenerFilters'

export type SortOrder = 'asc' | 'desc'
export type TableDensity = 'standard' | 'compact'

interface ColumnDef {
  id: string
  label: string
  sortKey?: string
  align?: 'left' | 'right' | 'center'
  optional?: boolean
}

const VIEW_COLUMNS: Record<Exclude<ScreenerView, 'map'>, ColumnDef[]> = {
  overview: [
    { id: 'rank', label: 'Rank', sortKey: 'rank', align: 'left' },
    { id: 'company', label: 'Stock', sortKey: 'company', align: 'left' },
    { id: 'close', label: 'Close', sortKey: 'close', align: 'right' },
    { id: 'trend_1m', label: '1M Trend & Return', sortKey: 'ret_21d', align: 'right' },
    { id: 'daily_rms', label: 'Daily Variability', sortKey: 'daily_rms_return', align: 'right' },
    { id: 'downside', label: '21d Downside', sortKey: 'raw_return_floor', align: 'right' },
    { id: 'impact', label: 'Trading Impact', sortKey: 'liquidity_probability', align: 'right' },
    { id: 'delivery_prob', label: 'Delivery Prob', sortKey: 'settlement_delivery_probability', align: 'right', optional: true },
    { id: 'ret_63d', label: '3M Return', sortKey: 'ret_63d', align: 'right', optional: true },
  ],
  risk: [
    { id: 'company', label: 'Stock', sortKey: 'company', align: 'left' },
    { id: 'vol_pct', label: 'Volatility Regime', sortKey: 'volatility_percentile', align: 'left' },
    { id: 'daily_rms', label: 'Expected RMS', sortKey: 'daily_rms_return', align: 'right' },
    { id: 'vol_20d', label: 'Observed 20d', sortKey: 'vol_20d', align: 'right' },
    { id: 'downside', label: '21d Downside', sortKey: 'raw_return_floor', align: 'right' },
    { id: 'impact', label: 'Trading Impact', sortKey: 'liquidity_probability', align: 'right' },
    { id: 'delivery_prob', label: 'Delivery Prob', sortKey: 'settlement_delivery_probability', align: 'right' },
  ],
  price: [
    { id: 'rank', label: 'Rank', sortKey: 'rank', align: 'left' },
    { id: 'company', label: 'Stock', sortKey: 'company', align: 'left' },
    { id: 'close', label: 'Close', sortKey: 'close', align: 'right' },
    { id: 'trend_1m', label: '1M Return', sortKey: 'ret_21d', align: 'right' },
    { id: 'ret_63d', label: '3M Return', sortKey: 'ret_63d', align: 'right' },
    { id: 'percentile', label: 'Rank Pct', sortKey: 'percentile', align: 'right' },
    { id: 'turnover', label: 'Traded Value', sortKey: 'turnover_value', align: 'right' },
  ],
  activity: [
    { id: 'company', label: 'Stock', sortKey: 'company', align: 'left' },
    { id: 'turnover', label: 'Traded Value', sortKey: 'turnover_value', align: 'right' },
    { id: 'vol_ratio', label: 'Volume Ratio', sortKey: 'volume_ratio', align: 'right' },
    { id: 'delivery_pct', label: 'Obs. Delivery %', sortKey: 'delivery_pct', align: 'right' },
    { id: 'delivery_prob', label: 'Pred. Delivery Prob', sortKey: 'settlement_delivery_probability', align: 'right' },
    { id: 'breakout', label: 'Unusual Activity', sortKey: 'breakout_watch', align: 'center' },
  ],
  research: [
    { id: 'rank', label: 'Rank', sortKey: 'rank', align: 'left' },
    { id: 'company', label: 'Stock', sortKey: 'company', align: 'left' },
    { id: 'huber', label: 'Huber + Range', sortKey: 'volatility_huber_range', align: 'right' },
    { id: 'yz', label: 'Yang–Zhang Vol', sortKey: 'volatility_yz', align: 'right' },
    { id: 'liq_ch', label: 'Liq. Challenger', sortKey: 'liquidity_challenger', align: 'right' },
    { id: 'gap_1d', label: '1d Gap Prob', sortKey: 'gap_1d', align: 'right' },
    { id: 'gap_21d', label: '21d Gap Regime', sortKey: 'gap_21d', align: 'right' },
  ],
}

function MiniSparkline({ points, positive }: { points?: number[]; positive: boolean }) {
  if (!points || points.length < 2) {
    return <span style={{ display: 'inline-block', width: 54, height: 18, opacity: 0.25 }}>—</span>
  }
  const min = Math.min(...points)
  const max = Math.max(...points)
  const span = max - min || 1
  const coords = points
    .map((v, i) => {
      const x = (i / (points.length - 1)) * 52 + 1
      const y = 16 - ((v - min) / span) * 14 + 1
      return `${x.toFixed(1)},${y.toFixed(1)}`
    })
    .join(' ')
  return (
    <svg width="54" height="18" viewBox="0 0 54 18" aria-hidden="true">
      <polyline
        fill="none"
        stroke={positive ? 'var(--sc-pos)' : 'var(--sc-neg)'}
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
        points={coords}
      />
    </svg>
  )
}

function useVisibleSparklines(symbols: string[], enabled: boolean) {
  const [cache, setCache] = useState<Map<string, number[]>>(() => new Map())
  const key = symbols.join(',')

  useEffect(() => {
    if (!enabled || !key) return
    const list = key.split(',').filter(Boolean)
    const missing = list.filter((s) => !cache.has(s))
    if (missing.length === 0) return

    let cancelled = false
    const chunks: string[][] = []
    for (let i = 0; i < missing.length; i += 24) {
      chunks.push(missing.slice(i, i + 24))
    }

    Promise.all(
      chunks.map((chunk) =>
        fetch(`/api/v2/sparklines?symbols=${encodeURIComponent(chunk.join(','))}&points=21`)
          .then((r) => (r.ok ? r.json() : null))
          .catch(() => null),
      ),
    ).then((results) => {
      if (cancelled) return
      const additions: Array<[string, number[]]> = []
      for (const res of results) {
        const series = res?.data?.sparklines || res?.data?.series || res?.series
        if (series && typeof series === 'object') {
          for (const [sym, pts] of Object.entries(series)) {
            const arr = Array.isArray(pts) ? pts : (pts as { closes?: unknown[] })?.closes
            if (Array.isArray(arr)) {
              const nums = arr
                .map((p) => (typeof p === 'number' ? p : (p as { close?: number })?.close))
                .filter((n): n is number => typeof n === 'number' && Number.isFinite(n))
              if (nums.length >= 2) {
                additions.push([sym, nums])
              }
            }
          }
        }
      }
      if (additions.length > 0) {
        setCache((prev) => {
          const next = new Map(prev)
          for (const [s, nums] of additions) next.set(s, nums)
          return next
        })
      }
    })

    return () => {
      cancelled = true
    }
  }, [key, enabled, cache])

  return cache
}

interface ScreenerTableProps {
  rows: Row[]
  view: Exclude<ScreenerView, 'map'>
  cohort: 'liquid' | 'full'
  sort: string
  order: SortOrder
  page: number
  selectedSymbol: string | null
  researchMap?: ResearchMap
  onSort: (key: string) => void
  onPageChange: (p: number) => void
  onInspect: (symbol: string) => void
}

export function ScreenerTable({
  rows,
  view,
  cohort,
  sort,
  order,
  page,
  selectedSymbol,
  researchMap,
  onSort,
  onPageChange,
  onInspect,
}: ScreenerTableProps) {
  const { watch, compare } = usePersonal()
  const [density, setDensity] = useState<TableDensity>('standard')
  const [colMenuOpen, setColMenuOpen] = useState(false)
  const [enabledOptional, setEnabledOptional] = useState<string[]>([])
  const [replaceTarget, setReplaceTarget] = useState<string | null>(null)
  const [focusIdx, setFocusIdx] = useState<number>(-1)

  const totalPages = Math.max(1, Math.ceil(rows.length / pageSize))
  const safePage = Math.min(page, totalPages)
  const pageRows = useMemo(
    () => rows.slice((safePage - 1) * pageSize, safePage * pageSize),
    [rows, safePage],
  )

  const visibleSymbols = useMemo(() => pageRows.map((r) => r.symbol), [pageRows])
  const sparkMap = useVisibleSparklines(
    visibleSymbols,
    view === 'overview' || view === 'price',
  )

  const columns = useMemo(() => {
    const base = VIEW_COLUMNS[view]
    return base.filter((c) => !c.optional || enabledOptional.includes(c.id))
  }, [view, enabledOptional])

  const optionalCols = VIEW_COLUMNS[view].filter((c) => c.optional)

  const handleCompareClick = (sym: string) => {
    if (compare.includes(sym) || compare.length < 4) {
      toggleCompare(sym)
      setReplaceTarget(null)
    } else {
      setReplaceTarget((prev) => (prev === sym ? null : sym))
    }
  }

  if (rows.length === 0) {
    return (
      <div style={{ padding: '40px 20px', textAlign: 'center', color: 'var(--sc-muted-white)' }}>
        <p style={{ margin: 0, fontSize: 15, fontWeight: 600, color: 'var(--sc-ink-white)' }}>
          No stocks match the active criteria
        </p>
        <p style={{ margin: '6px 0 0', fontSize: 13 }}>
          Try relaxing a threshold in the Visual Filter Studio or clearing one of the active filters above.
        </p>
      </div>
    )
  }

  return (
    <div>
      {/* Sub-toolbar: Density, Optional Columns, Experimental Banner */}
      <div
        style={{
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'space-between',
          gap: 10,
          padding: '8px 16px',
          borderBottom: '1px solid var(--sc-line-white)',
          flexWrap: 'wrap',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 10, fontSize: 12.5, color: 'var(--sc-muted-white)' }}>
          <span>
            Showing <strong>{(safePage - 1) * pageSize + 1}–{Math.min(safePage * pageSize, rows.length)}</strong> of{' '}
            <strong>{count(rows.length)}</strong>
          </span>
          {view === 'research' && (
            <span className="sc-warn" style={{ fontWeight: 600 }}>
              Experimental &amp; challenger engines — not used for primary ranking
            </span>
          )}
        </div>

        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <button
            type="button"
            className="sc-btn sc-btn-sm"
            onClick={() => setDensity((d) => (d === 'standard' ? 'compact' : 'standard'))}
            title="Toggle row density"
          >
            <Rows3 size={13} />
            <span>{density === 'standard' ? 'Standard rows' : 'Compact rows'}</span>
          </button>

          {optionalCols.length > 0 && (
            <div className="sc-menu-wrap">
              <button
                type="button"
                className="sc-btn sc-btn-sm"
                aria-expanded={colMenuOpen}
                onClick={() => setColMenuOpen((v) => !v)}
              >
                <Columns3 size={13} />
                <span>Columns</span>
              </button>
              {colMenuOpen && (
                <div className="sc-dropdown" style={{ minWidth: 190 }}>
                  {optionalCols.map((oc) => {
                    const checked = enabledOptional.includes(oc.id)
                    return (
                      <label
                        key={oc.id}
                        className="sc-dropdown-item"
                        style={{ cursor: 'pointer', justifyContent: 'flex-start' }}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() =>
                            setEnabledOptional((prev) =>
                              checked ? prev.filter((x) => x !== oc.id) : [...prev, oc.id],
                            )
                          }
                        />
                        <span>{oc.label}</span>
                      </label>
                    )
                  })}
                </div>
              )}
            </div>
          )}
        </div>
      </div>

      {/* Compare 4/4 Replacement Banner */}
      {replaceTarget && (
        <div
          role="region"
          aria-label="Replace comparison slot"
          style={{
            padding: '10px 16px',
            background: 'var(--sc-surf-sand)',
            color: 'var(--sc-ink-sand)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            gap: 10,
            flexWrap: 'wrap',
            fontSize: 12.5,
          }}
        >
          <span>
            Compare basket is full (4/4). Choose which stock to replace with <strong>{replaceTarget}</strong>:
          </span>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexWrap: 'wrap' }}>
            {compare.map((existing) => (
              <button
                key={existing}
                type="button"
                className="sc-btn sc-btn-sm"
                onClick={() => {
                  setCompare(compare.map((x) => (x === existing ? replaceTarget : x)))
                  setReplaceTarget(null)
                }}
              >
                Replace {existing}
              </button>
            ))}
            <button
              type="button"
              className="sc-btn sc-btn-sm"
              onClick={() => setReplaceTarget(null)}
            >
              Cancel
            </button>
          </div>
        </div>
      )}

      {/* Table */}
      <div
        className="sc-table-scroll"
        tabIndex={0}
        aria-label="Stock results table"
        onKeyDown={(e) => {
          if (e.key === 'ArrowDown') {
            e.preventDefault()
            setFocusIdx((i) => Math.min(pageRows.length - 1, i + 1))
          } else if (e.key === 'ArrowUp') {
            e.preventDefault()
            setFocusIdx((i) => Math.max(0, i - 1))
          } else if (e.key === 'Enter' && focusIdx >= 0 && pageRows[focusIdx]) {
            e.preventDefault()
            onInspect(pageRows[focusIdx].symbol)
          }
        }}
      >
        <table className={`sc-table ${density}`}>
          <thead>
            <tr>
              {columns.map((col) => {
                const isSorted = col.sortKey === sort
                return (
                  <th
                    key={col.id}
                    className={col.align === 'right' ? 'num' : col.align === 'center' ? 'center' : ''}
                  >
                    {col.sortKey ? (
                      <button
                        type="button"
                        className="sc-th-btn"
                        onClick={() => onSort(col.sortKey!)}
                      >
                        <span>{col.label}</span>
                        {isSorted ? (
                          order === 'asc' ? <ArrowUp size={12} /> : <ArrowDown size={12} />
                        ) : (
                          <ArrowUpDown size={11} style={{ opacity: 0.4 }} />
                        )}
                      </button>
                    ) : (
                      col.label
                    )}
                  </th>
                )
              })}
              <th className="num">Actions</th>
            </tr>
          </thead>

          <tbody>
            {pageRows.map((r, idx) => {
              const warn = !!r.volatility_warning
              const isSelected = selectedSymbol === r.symbol || focusIdx === idx
              const inWatch = watch.some((h) => h.symbol === r.symbol)
              const inCompare = compare.includes(r.symbol)
              const sBand = swing(r)
              const cBand = cost(r)
              const swLabels = ['Calm', 'Normal', 'Turbulent']
              const costLabels = ['Low', 'Watch', 'High']
              const res = researchMap?.[r.symbol]

              return (
                <tr
                  key={r.symbol}
                  className={isSelected ? 'selected' : ''}
                  onClick={() => onInspect(r.symbol)}
                >
                  {columns.map((col) => {
                    switch (col.id) {
                      case 'rank':
                        return (
                          <td key={col.id}>
                            {warn ? (
                              <span className="sc-warn" style={{ fontSize: 12, fontWeight: 600 }}>
                                Quarantined
                              </span>
                            ) : (
                              <div className="sc-rank-cell">
                                <span className="sc-rank-num">#{count(r.rank)}</span>
                                {valid(r.rank_change) && r.rank_change !== 0 && (
                                  <span
                                    className={`sc-rank-move ${
                                      r.rank_change > 0 ? 'sc-pos' : 'sc-neg'
                                    }`}
                                  >
                                    {r.rank_change > 0 ? '↑' : '↓'}
                                    {count(Math.abs(r.rank_change))}
                                  </span>
                                )}
                              </div>
                            )}
                          </td>
                        )

                      case 'company':
                        return (
                          <td key={col.id}>
                            <div className="sc-id-cell">
                              <span
                                className="bento-monogram"
                                style={{
                                  ...tickerStyle(r.symbol),
                                  width: density === 'compact' ? 28 : 32,
                                  height: density === 'compact' ? 28 : 32,
                                  fontSize: 10.5,
                                }}
                                aria-hidden="true"
                              >
                                {r.symbol.slice(0, 3)}
                              </span>
                              <div className="sc-id-meta">
                                <div style={{ display: 'flex', alignItems: 'center', gap: 5 }}>
                                  <Link
                                    href={`/stocks/${r.symbol}?universe=${cohort}`}
                                    className="sc-ticker-link"
                                    onClick={(e) => e.stopPropagation()}
                                  >
                                    {r.symbol}
                                  </Link>
                                  {r.instrument && (
                                    <span style={{ fontSize: 10, opacity: 0.65 }}>
                                      {r.instrument === 'liquid_debt' ? 'Debt ETF' : 'Fund'}
                                    </span>
                                  )}
                                </div>
                                <span className="sc-company-name">
                                  {cleanName(r.name || r.symbol)}
                                </span>
                              </div>
                            </div>
                          </td>
                        )

                      case 'close':
                        return (
                          <td key={col.id} className="num" style={{ fontWeight: 600 }}>
                            {valid(r.close) ? money(r.close) : '—'}
                          </td>
                        )

                      case 'trend_1m': {
                        const positive = (r.ret_21d ?? 0) >= 0
                        return (
                          <td key={col.id} className="num">
                            {warn ? (
                              <span className="sc-muted">Withheld</span>
                            ) : (
                              <div
                                style={{
                                  display: 'inline-flex',
                                  alignItems: 'center',
                                  justifyContent: 'flex-end',
                                  gap: 8,
                                }}
                              >
                                <MiniSparkline points={sparkMap.get(r.symbol)} positive={positive} />
                                <span
                                  className={positive ? 'sc-pos' : 'sc-neg'}
                                  style={{ fontWeight: 600, minWidth: 50, textAlign: 'right' }}
                                >
                                  {valid(r.ret_21d) ? `${r.ret_21d >= 0 ? '+' : ''}${(r.ret_21d * 100).toFixed(1)}%` : '—'}
                                </span>
                              </div>
                            )}
                          </td>
                        )
                      }

                      case 'daily_rms':
                        return (
                          <td key={col.id} className="num">
                            {warn ? (
                              <span className="sc-muted">Withheld</span>
                            ) : valid(r.daily_rms_return) ? (
                              <div style={{ display: 'flex', flexDirection: 'column', alignItems: 'flex-end' }}>
                                <span style={{ fontWeight: 600 }}>{dailyMove(r.daily_rms_return)}</span>
                                {sBand !== null && (
                                  <span style={{ fontSize: 11 }} className="sc-muted">
                                    {swLabels[sBand]}
                                  </span>
                                )}
                              </div>
                            ) : (
                              <span className="sc-muted">Missing</span>
                            )}
                          </td>
                        )

                      case 'vol_pct':
                        return (
                          <td key={col.id}>
                            {warn ? (
                              <span className="sc-muted">Withheld</span>
                            ) : sBand !== null ? (
                              <span>
                                <strong>{swLabels[sBand]}</strong> · {Math.round(r.volatility_percentile!)}/100
                              </span>
                            ) : (
                              <span className="sc-muted">Missing</span>
                            )}
                          </td>
                        )

                      case 'vol_20d':
                        return (
                          <td key={col.id} className="num">
                            {warn || !valid(r.vol_20d)
                              ? '—'
                              : dailyMove(r.vol_20d / Math.sqrt(252))}
                          </td>
                        )

                      case 'downside':
                        return (
                          <td key={col.id} className="num">
                            {warn ? (
                              <span className="sc-muted">Withheld</span>
                            ) : valid(r.raw_return_floor) ? (
                              <span className={r.raw_return_floor < -0.15 ? 'sc-neg' : ''} style={{ fontWeight: 600 }}>
                                {signed(r.raw_return_floor)}
                              </span>
                            ) : (
                              <span className="sc-muted">Missing</span>
                            )}
                          </td>
                        )

                      case 'impact':
                        return (
                          <td key={col.id} className="num">
                            {warn ? (
                              <span className="sc-muted">Withheld</span>
                            ) : valid(r.liquidity_probability) ? (
                              <span
                                className={
                                  cBand === 2 ? 'sc-neg' : cBand === 1 ? 'sc-warn' : 'sc-pos'
                                }
                                style={{ fontWeight: 600 }}
                              >
                                {probability(r.liquidity_probability)}{' '}
                                <span style={{ fontWeight: 400, opacity: 0.78 }}>
                                  {cBand !== null ? costLabels[cBand] : ''}
                                </span>
                              </span>
                            ) : (
                              <span className="sc-muted">—</span>
                            )}
                          </td>
                        )

                      case 'delivery_prob':
                        return (
                          <td key={col.id} className="num">
                            {valid(r.settlement_delivery_probability)
                              ? probability(r.settlement_delivery_probability)
                              : '—'}
                          </td>
                        )

                      case 'ret_63d':
                        return (
                          <td key={col.id} className="num">
                            {warn || !valid(r.ret_63d) ? (
                              '—'
                            ) : (
                              <span className={r.ret_63d >= 0 ? 'sc-pos' : 'sc-neg'}>
                                {r.ret_63d >= 0 ? '+' : ''}
                                {(r.ret_63d * 100).toFixed(1)}%
                              </span>
                            )}
                          </td>
                        )

                      case 'percentile':
                        return (
                          <td key={col.id} className="num">
                            {warn || !valid(r.percentile) ? '—' : share(r.percentile)}
                          </td>
                        )

                      case 'turnover':
                        return (
                          <td key={col.id} className="num">
                            {valid(r.turnover_value) ? compactInr(r.turnover_value) : '—'}
                          </td>
                        )

                      case 'vol_ratio':
                        return (
                          <td key={col.id} className="num">
                            {valid(r.volume_ratio) ? `${r.volume_ratio.toFixed(2)}×` : '—'}
                          </td>
                        )

                      case 'delivery_pct':
                        return (
                          <td key={col.id} className="num">
                            {valid(r.delivery_pct) ? share(r.delivery_pct) : '—'}
                          </td>
                        )

                      case 'breakout':
                        return (
                          <td key={col.id} className="center">
                            {r.breakout_watch ? (
                              <span className="sc-warn" style={{ fontWeight: 700, fontSize: 12 }}>
                                Flagged
                              </span>
                            ) : (
                              <span className="sc-muted">—</span>
                            )}
                          </td>
                        )

                      case 'huber':
                        return (
                          <td key={col.id} className="num">
                            {valid(res?.volatility_huber_range)
                              ? dailyMove(res!.volatility_huber_range!)
                              : '—'}
                          </td>
                        )

                      case 'yz':
                        return (
                          <td key={col.id} className="num">
                            {valid(res?.volatility_yz) ? dailyMove(res!.volatility_yz!) : '—'}
                          </td>
                        )

                      case 'liq_ch':
                        return (
                          <td key={col.id} className="num">
                            {valid(res?.liquidity_challenger)
                              ? probability(res!.liquidity_challenger!)
                              : '—'}
                          </td>
                        )

                      case 'gap_1d':
                        return (
                          <td key={col.id} className="num">
                            {valid(res?.gap_1d) ? probability(res!.gap_1d!) : '—'}
                          </td>
                        )

                      case 'gap_21d':
                        return (
                          <td key={col.id} className="num">
                            {valid(res?.gap_21d) ? probability(res!.gap_21d!) : '—'}
                          </td>
                        )

                      default:
                        return <td key={col.id}>—</td>
                    }
                  })}

                  <td className="num" onClick={(e) => e.stopPropagation()}>
                    <div className="sc-row-actions">
                      <button
                        type="button"
                        className={`sc-icon-btn${inWatch ? ' active' : ''}`}
                        aria-label={inWatch ? `Remove ${r.symbol} from watchlist` : `Add ${r.symbol} to watchlist`}
                        title={inWatch ? 'Remove from Watchlist' : 'Add to Watchlist'}
                        onClick={() => toggleWatch(r.symbol)}
                      >
                        <Star size={14} fill={inWatch ? 'currentColor' : 'none'} />
                      </button>
                      <button
                        type="button"
                        className={`sc-icon-btn${inCompare ? ' active' : ''}`}
                        aria-label={inCompare ? `Remove ${r.symbol} from compare` : `Add ${r.symbol} to compare`}
                        title={inCompare ? 'Remove from Compare' : 'Add to Compare'}
                        onClick={() => handleCompareClick(r.symbol)}
                      >
                        <GitCompare size={14} />
                      </button>
                      <button
                        type="button"
                        className="sc-icon-btn"
                        aria-label={`Inspect ${r.symbol}`}
                        title="Inspect stock locally"
                        onClick={() => onInspect(r.symbol)}
                      >
                        <Eye size={14} />
                      </button>
                    </div>
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>

      {/* Pagination */}
      {totalPages > 1 && (
        <div className="sc-pagination">
          <span className="sc-muted">
            Page <strong>{safePage}</strong> of <strong>{totalPages}</strong>
          </span>
          <div style={{ display: 'flex', gap: 6 }}>
            <button
              type="button"
              className="sc-btn sc-btn-sm"
              disabled={safePage <= 1}
              onClick={() => onPageChange(1)}
            >
              First
            </button>
            <button
              type="button"
              className="sc-btn sc-btn-sm"
              disabled={safePage <= 1}
              onClick={() => onPageChange(safePage - 1)}
            >
              Prev
            </button>
            <button
              type="button"
              className="sc-btn sc-btn-sm"
              disabled={safePage >= totalPages}
              onClick={() => onPageChange(safePage + 1)}
            >
              Next
            </button>
            <button
              type="button"
              className="sc-btn sc-btn-sm"
              disabled={safePage >= totalPages}
              onClick={() => onPageChange(totalPages)}
            >
              Last
            </button>
          </div>
        </div>
      )}
    </div>
  )
}
