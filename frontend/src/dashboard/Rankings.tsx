import { estimateText } from './predictionMetrics'
import { estimatorLabels, shadow } from './predictionTypes'
import { MarketMap } from './QuantCharts'
import { swing, cost } from './selectors'
import { useEffect, useRef, useState } from 'react'
import { Download, PanelRightOpen, SlidersHorizontal, Search } from 'lucide-react'
import { display } from './display'
import { useDashboard, stockPath } from './context'
import { Table } from './list'
import { useRows } from './useRows'
import { filterRows, sortRows, missingRisk, hideFund, type Row } from './selectors'
import { pageSize } from './constants'
import { copy, groups, costs, swings, views, presets, labels, type Field, compare } from './copy'
import { StockActions } from './PersonalActions'
import { cleanName, count, dateText, valid } from './format'
import { QuickPeekDrawer } from './QuickPeekDrawer'
import { Modal, State } from './shared'
import { Link } from './ui'
import { DevOnly } from './mode'
function csvCell(value: unknown) {
  if (value === null || value === undefined) return ''
  const raw = String(value)
  const safe = typeof value === 'string' && /^[=+\-@\t\r]/.test(raw) ? "'" + raw : raw
  return '"' + safe.replaceAll('"', '""') + '"'
}
function downloadShadow(rows: Row[], research: ReturnType<typeof useRows>['research'], date: string) {
  const csv = [
    ['Data date', 'Symbol', ...shadow.map((key) => estimatorLabels[key])],
    ...rows.map((r) => [date, r.symbol, ...shadow.map((key) => research?.[r.symbol]?.[key] ?? null)]),
  ]
    .map((line) => line.map(csvCell).join(','))
    .join('\r\n')
  const link = document.createElement('a')
  link.href = URL.createObjectURL(new Blob(['\uFEFF', csv], { type: 'text/csv;charset=utf-8' }))
  link.download = 'stockreason-research-' + date + '.csv'
  link.click()
  setTimeout(() => URL.revokeObjectURL(link.href), 1000)
}
function download(rows: Row[], keys: Field[], date: string, prior?: string, raw = false) {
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
const choices: Record<string, [string, Record<string, string>]> = {
  group: [copy.modelGroup, Object.fromEntries(groups.map((v, i) => [i + 1, v]))],
  swing: [copy.expectedSwings, Object.fromEntries(swings.entries())],
  cost: [copy.tradingCostRisk, Object.fromEntries(costs.entries())],
  bad: [copy.badCase, { '-0.1': copy.milderThan10, '-0.15': copy.milderThan15 }],
}
export default function Stocks() {
  const { asOf, cohort, navigate } = useDashboard()

  const [panel, show] = useState(false)
  const [peek, setPeek] = useState<string | null>(null)
  const tableRef = useRef<HTMLDivElement>(null)
  const q = new URLSearchParams(location.search)
  const shadowView = q.get('view') === 'Experimental'
  const { rows, prior, state, research } = useRows(undefined, shadowView)
  const preset = (
    Object.hasOwn(presets, q.get('preset') || '') ? q.get('preset') : 'all'
  ) as keyof typeof presets
  const view = (Object.hasOwn(views, q.get('view') || '') ? q.get('view') : 'Summary') as keyof typeof views
  const map = q.get('view') === 'Scatter Map'
  const fields = views[view]
  const visible = ['company', ...fields] as Field[]
  const sort = visible.includes(q.get('sort') as Field) ? (q.get('sort') as Field) : fields[0]
  const desc = q.has('order') ? q.get('order') === 'desc' : view === 'Activity'
  const queryStr = q.toString()
  useEffect(() => {
    const root = tableRef.current
    if (!root || shadowView || map || !rows) return
    const bySymbol = new Map(rows.map((r) => [r.symbol, r]))
    const added: Element[] = []
    root.querySelectorAll<HTMLTableRowElement>('tbody tr').forEach((tr) => {
      const symbol = tr.querySelector<HTMLAnchorElement>('th.companyCell a')?.textContent?.trim()
      if (!symbol) return
      const actions = tr.querySelector('.stock-actions')
      if (actions && !actions.querySelector('[data-quick-peek]')) {
        const btn = document.createElement('button')
        btn.type = 'button'
        btn.className = 'icon'
        btn.setAttribute('data-quick-peek', symbol)
        btn.setAttribute('aria-label', 'Quick peek ' + symbol)
        btn.title = 'Quick peek'
        btn.innerHTML =
          '<svg xmlns="http://www.w3.org/2000/svg" width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M2.062 12.348a1 1 0 0 1 0-.696 10.75 10.75 0 0 1 19.876 0 1 1 0 0 1 0 .696 10.75 10.75 0 0 1-19.876 0"/><circle cx="12" cy="12" r="3"/></svg>'
        btn.onclick = () => setPeek(symbol)
        actions.appendChild(btn)
        added.push(btn)
      }
      if (view === 'Risk') {
        const row = bySymbol.get(symbol)
        const cell = tr.querySelector<HTMLTableCellElement>('td[data-key="daily_rms_return"]')
        if (
          cell &&
          row &&
          valid(row.daily_rms_return) &&
          valid(row.vol_20d) &&
          row.vol_20d > 0 &&
          !cell.querySelector('[data-vol-shift]')
        ) {
          const recentDaily = row.vol_20d / Math.sqrt(252)
          const relDiff = (row.daily_rms_return - recentDaily) / recentDaily
          if (Math.abs(relDiff) >= 0.3) {
            const cue = document.createElement('small')
            cue.setAttribute('data-vol-shift', '1')
            cue.className = relDiff >= 0.3 ? 'amber' : 'gain'
            const pctShift = Math.round(Math.abs(relDiff) * 100)
            cue.textContent = relDiff >= 0.3 ? `↑ +${pctShift}% vs 20d` : `↓ −${pctShift}% vs 20d`
            cell.appendChild(cue)
            added.push(cue)
          }
        }
      }
    })
    return () => added.forEach((el) => el.remove())
  }, [view, shadowView, map, queryStr, rows])
  const exportFields: Field[] =
    view === 'Summary'
      ? [
          'rank',
          'rank_change',
          'close',
          'ret_21d',
          'quintile',
          'volatility_percentile',
          'daily_rms_return',
          'raw_return_floor',
          'liquidity_probability',
        ]
      : fields
  const change = (data: Record<string, string>, replace = false) => {
    const next = new URLSearchParams(q)
    next.delete('page')
    Object.entries(data).forEach(([k, v]) => (v ? next.set(k, v) : next.delete(k)))
    const url = '/stocks?' + next
    if (replace) {
      history.replaceState(history.state, '', url)
      window.dispatchEvent(new PopStateEvent('popstate'))
    } else navigate(url)
  }
  const clear = () => navigate('/stocks?universe=' + cohort)
  const header = (
    <div className="line">
      <h1>{copy.stocks}</h1>
    </div>
  )
  if (!rows || !asOf)
    return (
      <>
        {header}
        <State request={state} />
      </>
    )
  const result = sortRows(filterRows(rows, q), sort, desc)
  const column = shadow.find((k) => k === q.get('sort'))
  if (shadowView && column)
    result.sort((a, b) => {
      const x = research?.[a.symbol]?.[column],
        y = research?.[b.symbol]?.[column]
      return x == null ? (y == null ? 0 : 1) : y == null ? -1 : (desc ? -1 : 1) * (x - y)
    })
  const hints = [
    'Daily movement using a range-based Huber model',
    'Daily movement including overnight and intraday variation',
    'Alternative probability of costly trading',
    'Chance of opening at least 2% below the reference close',
    'Chance of an elevated gap regime over 21 sessions',
  ]

  const total = Math.ceil(result.length / pageSize),
    page = Math.max(1, Math.min(total, Math.floor(Number(q.get('page')) || 1))),
    offset = (page - 1) * pageSize
  const base = new URLSearchParams(q)
  base.delete('preset')
  const pool = filterRows(rows, base)
  const chips: Record<string, string> = {
    floorBand: 'Bad-case band · ' + q.get('floorBand'),
    funds: copy.includeFundsAndEtfs,
    missing: q.get('missing') === 'only' ? copy.missingEstimates : copy.completeEstimates,
    review: copy.underReview,
  }
  for (const [k, [name, options]] of Object.entries(choices))
    chips[k] =
      name +
      ' · ' +
      q
        .get(k)
        ?.split(',')
        .map((v) => options[v])
        .join(', ')
  const active = Object.keys(chips).filter((k) => q.has(k))
  const sortBy = (key: Field) =>
    change({ sort: key, order: (!column && sort === key ? !desc : key === 'quintile') ? 'desc' : 'asc' })
  const hiddenFunds = rows.filter(hideFund).length
  const include = q.has('funds') ? rows : rows.filter((r) => !hideFund(r))
  return (
    <>
      {header}
      <p>
        {count(include.length)} {copy.listings} {count(include.filter((r) => r.return_rank != null).length)}{' '}
        {copy.withRiskData} {count(include.filter((r) => !missingRisk(r)).length)} {copy.withAllEstimates}{' '}
        {dateText(asOf)}
      </p>
      <div className="toolbar">
        <label className="finder">
          <Search size={19} />
          <input
            type="search"
            placeholder={copy.searchInThisList}
            aria-label={copy.searchInThisList}
            value={q.get('q') || ''}
            onChange={(e) => change({ q: e.target.value }, true)}
          />
        </label>
        <button onClick={() => show(true)}>
          <SlidersHorizontal size={17} /> {copy.filters}
          {active.length})
        </button>
        <button
          aria-pressed={!q.has('funds')}
          onClick={() => change({ funds: q.has('funds') ? '' : 'show' })}
        >
          Hide funds and ETFs ({q.has('funds') ? 0 : hiddenFunds} hidden)
        </button>
        <button
          disabled={!result.length}
          onClick={() =>
            shadowView ? downloadShadow(result, research, asOf) : download(result, exportFields, asOf, prior)
          }
        >
          <Download size={17} />
          Export {count(result.length)} rows (CSV)
        </button>
        {(active.length > 0 || q.has('q') || q.has('preset') || q.has('funds')) && (
          <button
            type="button"
            onClick={() => change({ q: '', preset: '', swing: '', cost: '', group: '', floorBand: '', delivery: '', funds: '' }, true)}
          >
            Clear all filters
          </button>
        )}
        <DevOnly>
          <button onClick={() => download(result, fields, asOf, prior, true)}>{copy.rawCSV}</button>
        </DevOnly>
      </div>
      {panel && (
        <Modal title={copy.filters2} kind="sheet" close={() => show(false)}>
          {Object.entries(choices).map(([k, [name, options]]) => (
            <label key={k}>
              {name}
              <select value={q.get(k) || ''} onChange={(e) => change({ [k]: e.target.value }, true)}>
                <option value="">{copy.any}</option>
                {Object.entries(options).map(([v, label]) => (
                  <option value={v} key={v}>
                    {label}
                  </option>
                ))}
              </select>
            </label>
          ))}
          <label>
            <input
              type="checkbox"
              checked={q.has('funds')}
              onChange={(e) => change({ funds: e.target.checked ? 'show' : '' }, true)}
            />{' '}
            Include funds and ETFs ({q.has('funds') ? 0 : hiddenFunds} {copy.hidden})
          </label>
          <label>
            <input
              type="checkbox"
              checked={q.get('missing') !== 'hide'}
              onChange={(e) => change({ missing: e.target.checked ? '' : 'hide' }, true)}
            />{' '}
            {copy.includeStocksWithoutEstimates}
          </label>
          <div className="line">
            <button onClick={clear}>{copy.clearAll}</button>
            <button className="primary" onClick={() => show(false)}>
              {copy.show} {count(result.length)} {copy.results}
            </button>
          </div>
        </Modal>
      )}
      {!!active.length && (
        <div className="chips">
          {active.map((k) => (
            <button key={k} onClick={() => change({ [k]: '' })}>
              {chips[k]} ×
            </button>
          ))}
          <button onClick={clear}>{copy.clearAll}</button>
        </div>
      )}
      <div className="chips">
        {Object.entries(presets).map(([k, [label]]) => (
          <button
            key={k}
            aria-pressed={preset === k}
            onClick={() =>
              change({
                preset: k,
                ...(k === 'volume' ? { view: 'Activity' } : k === 'missing' ? { view: 'Risk' } : {}),
              })
            }
          >
            {label}{' '}
            <span>{count(filterRows(pool, new URLSearchParams({ preset: k, funds: 'show' })).length)}</span>
          </button>
        ))}
      </div>
      <p className="caption">
        {presets[preset]?.[1]} {compare}
      </p>
      <details className="visual-filter-panel">
        <summary>Visual filters</summary>
        <div className="visual-filters">
          {[
            { key: 'swing', title: 'Expected swings', labels: swings, start: 0, value: swing },
            { key: 'cost', title: 'Trading cost risk', labels: costs, start: 0, value: cost },
            {
              key: 'group',
              title: 'Model rank',
              labels: groups,
              start: 1,
              value: (r: Row) => (r.volatility_warning ? null : r.quintile),
            },
          ].map(({ key, title, labels, start, value }) => {
            const query = new URLSearchParams(q)
            query.delete(key)
            const population = filterRows(rows, query)
            return (
              <article key={key}>
                <h3>{title}</h3>
                {(key === 'group' ? [...labels].reverse() : labels).map((label, i) => {
                  const id = String(key === 'group' ? labels.length - i : i + start),
                    active = q.get(key) === id
                  const size = population.filter(
                    (r) => value(r) === (key === 'group' ? labels.length - i : i + start),
                  ).length
                  return (
                    <button
                      key={label}
                      aria-pressed={active}
                      onClick={() => change({ [key]: active ? '' : id })}
                    >
                      {label} <b>{count(size)}</b>
                      <i
                        aria-hidden="true"
                        style={{ width: (population.length ? (size / population.length) * 100 : 0) + '%' }}
                      />
                    </button>
                  )
                })}
              </article>
            )
          })}
        </div>
      </details>
      <div className="line views">
        <div className="switch">
          {[...Object.keys(views), 'Scatter Map', 'Experimental'].map((v) => (
            <button
              key={v}
              aria-pressed={shadowView ? v === 'Experimental' : map ? v === 'Scatter Map' : v === view}
              onClick={() => change({ view: v, sort: '', order: '' })}
            >
              {v}
            </button>
          ))}
        </div>
        {!map && !shadowView && (
          <label className="mobileSort">
            {copy.sortBy}{' '}
            <select value={sort} onChange={(e) => sortBy(e.target.value as Field)}>
              {visible.map((k) => (
                <option key={k} value={k}>
                  {labels[k]}
                </option>
              ))}
            </select>
            <button aria-label={copy.reverseSort} onClick={() => sortBy(sort)}>
              {desc ? '↓' : '↑'}
            </button>
          </label>
        )}
      </div>
      {map ? (
        <>
          <MarketMap rows={result} onSelectStock={setPeek} />
          <p data-row-count={result.length}>{count(result.length)} matching listings</p>
        </>
      ) : result.length ? (
        <>
          {shadowView ? (
            <>
              <div className="line" style={{ marginBottom: 12 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                  <b className="shadow-tag">Experimental</b>
                  <span style={{ fontWeight: 600 }}>Experimental: not used for ranking</span>
                  <button
                    type="button"
                    className="icon"
                    aria-label="About Experimental Estimates"
                    popoverTarget="exp-cutoffs-pop"
                  >
                    ⓘ
                  </button>
                  <span popover="auto" className="pop" id="exp-cutoffs-pop">
                    Experimental models are not used for ranking. Highlighted amber values indicate Liquidity challenger &gt; 5% or 21-Day gap regime &gt; 35%.
                  </span>
                </div>
              </div>
              <div className="bento-card bento-table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th
                        className="num"
                        style={{ width: 56, textAlign: 'right', fontVariantNumeric: 'tabular-nums' }}
                        aria-sort={!column && sort === 'rank' ? (desc ? 'descending' : 'ascending') : undefined}
                      >
                        <button onClick={() => sortBy('rank')}>
                          # {!column && sort === 'rank' ? (desc ? '▼' : '▲') : '↕'}
                        </button>
                      </th>
                      <th
                        style={{ width: '22%', textAlign: 'left' }}
                        aria-sort={!column && sort === 'company' ? (desc ? 'descending' : 'ascending') : undefined}
                      >
                        <button onClick={() => sortBy('company')}>
                          Stock {!column && sort === 'company' ? (desc ? '▼' : '▲') : '↕'}
                        </button>
                      </th>
                      {shadow.map((id, i) => {
                        const parts = estimatorLabels[id].trim().split(/\s+/)
                        const tail = parts.pop() ?? ''
                        const head = parts.join(' ')
                        const onColSort = () =>
                          change({ sort: id, order: column === id && desc ? 'asc' : 'desc' })
                        return (
                          <th
                            key={id}
                            aria-sort={column === id ? (desc ? 'descending' : 'ascending') : undefined}
                          >
                            {head && (
                              <>
                                <button onClick={onColSort}>{head}</button>{' '}
                              </>
                            )}
                            <span className="header-tail">
                              <button onClick={onColSort}>
                                {tail} {column === id ? (desc ? '↓' : '↑') : '↕'}
                              </button>
                              <button aria-label={'About ' + estimatorLabels[id]} popoverTarget={id}>
                                ⓘ
                              </button>
                            </span>
                            <span popover="auto" className="pop" id={id}>
                              {hints[i]}
                            </span>
                          </th>
                        )
                      })}
                    </tr>
                  </thead>
                  <tbody>
                    {result.slice(offset, offset + pageSize).map((r) => (
                      <tr key={r.symbol}>
                        <td className="num">{r.rank != null ? '#' + count(r.rank) : '—'}</td>
                        <th scope="row" className="companyCell" style={{ minWidth: 150, whiteSpace: 'nowrap' }}>
                          <Link href={stockPath(r.symbol)} style={{ whiteSpace: 'nowrap' }}>{r.symbol}</Link>
                          <small style={{ maxWidth: 160, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                            {cleanName(r.name ?? '')}
                          </small>
                          <div style={{ display: 'inline-flex', alignItems: 'center', gap: 4, marginTop: 4 }}>
                            <StockActions compact symbol={r.symbol} />
                            <button
                              type="button"
                              className="icon"
                              aria-label={'Quick peek ' + r.symbol}
                              title="Quick peek"
                              onClick={() => setPeek(r.symbol)}
                            >
                              <PanelRightOpen size={16} />
                            </button>
                          </div>
                        </th>
                        {shadow.map((id) => {
                          const isFlagged =
                            (research?.[r.symbol]?.[id] ?? 0) >
                            (id === 'gap_21d' ? 0.35 : id === 'liquidity_challenger' ? 0.05 : Infinity)
                          return (
                            <td key={id}>
                              {isFlagged ? (
                                <span className="bento-pill warn">
                                  {estimateText(id, research?.[r.symbol]?.[id])}
                                </span>
                              ) : (
                                estimateText(id, research?.[r.symbol]?.[id])
                              )}
                            </td>
                          )
                        })}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </>
          ) : (
            <div ref={tableRef}>
              <Table
                columns={fields}
                rows={result.slice(offset, offset + pageSize)}
                sort={sort}
                desc={desc}
                onSort={sortBy}
                prior={prior}
                combined={view === 'Summary'}
              />
            </div>
          )}
          <div className="line pager" data-row-count={result.length}>
            <span>
              {copy.showing} {count(offset + 1)}–{count(Math.min(result.length, offset + pageSize))}{' '}
              {copy.outOf} {count(result.length)}
            </span>
            <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
              <button
                disabled={page === 1}
                aria-label="First page"
                onClick={() => {
                  change({ page: '1' })
                  scrollTo(0, 0)
                }}
              >
                «
              </button>
              <button
                disabled={page === 1}
                onClick={() => {
                  change({ page: String(page - 1) })
                  scrollTo(0, 0)
                }}
              >
                {copy.previous}
              </button>{' '}
              <span>
                {page} / {total}
              </span>{' '}
              <button
                disabled={page >= total}
                onClick={() => {
                  change({ page: String(page + 1) })
                  scrollTo(0, 0)
                }}
              >
                {copy.next}
              </button>
              <button
                disabled={page >= total}
                aria-label="Last page"
                onClick={() => {
                  change({ page: String(total) })
                  scrollTo(0, 0)
                }}
              >
                »
              </button>
            </div>
          </div>
        </>
      ) : (
        <div className="notice">
          {copy.noStocksMatchTheseFilters} <button onClick={clear}>{copy.clearFilters}</button>
        </div>
      )}
      <QuickPeekDrawer symbol={peek} onClose={() => setPeek(null)} />
    </>
  )
}
