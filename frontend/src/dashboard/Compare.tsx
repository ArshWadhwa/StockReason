import { useState } from 'react'
import { CartesianGrid, Legend, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { useData } from './client'
import { useDashboard, stockPath } from './context'
import { Link } from './ui'
import { State } from './shared'
import { usePersonal, toggleCompare } from './personalStore'
import { StockActions } from './PersonalActions'
import { ComparisonValue } from './PredictionDossier'
import { estimatorLabels, primary, shadow, type Estimator, type Prediction } from './predictionTypes'
import type { NiftySeries } from './types'
import { useRows } from './useRows'
import { cleanName, change, share, dailyMove, fixed, money, pct, signed, tone, valid } from './format'
import { Columns } from './QuantCharts'
type Compared = Prediction & {
  name: string | null
  cohort: 'full' | 'liquid'
  close: number | null
  normalized_prices: { date: string; value: number }[]
  rank_history: { date: string; percentile: number }[]
  peers: Record<string, number | null>
}
const hues = ['#4f46e5', '#0d9488', '#d97706', '#e11d48']
function Trajectories({
  rows,
  months,
  rank = false,
  nifty,
}: {
  rows: Compared[]
  months: number
  rank?: boolean
  nifty?: NiftySeries['series']
}) {
  const last = rows
    .flatMap((r) => r.normalized_prices.at(-1)?.date ?? [])
    .sort()
    .at(-1)
  if (!last) return <p>No verified observations.</p>
  const cut = new Date(last)
  cut.setUTCMonth(cut.getUTCMonth() - months)
  const first = cut.toISOString().slice(0, 10)
  const dates = new Map<string, Record<string, string | number>>()
  for (const stock of rows) {
    const series = rank
      ? stock.rank_history.map((p) => ({ date: p.date, value: p.percentile }))
      : stock.normalized_prices
    const points = series.filter((p) => p.date >= first),
      base = points[0]?.value
    for (const p of points) {
      const row = dates.get(p.date) ?? { date: p.date }
      row[stock.symbol] = rank ? p.value : (100 * p.value) / base!
      dates.set(p.date, row)
    }
  }
  if (!rank && nifty?.length) {
    const points = nifty.filter((p) => p.date >= first)
    const base = points[0]?.close
    if (valid(base) && base > 0) {
      for (const p of points) {
        const row = dates.get(p.date) ?? { date: p.date }
        row['NIFTY 50'] = (100 * p.close) / base
        dates.set(p.date, row)
      }
    }
  }
  const data = [...dates.values()].sort((a, b) => String(a.date).localeCompare(String(b.date)))
  if (!data.length) return <p>No eligible points in this period.</p>
  const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
  const monthLabel = (s: string) => {
    const d = new Date(s + 'T00:00:00Z')
    return `${MONTHS[d.getUTCMonth()]} ${String(d.getUTCFullYear()).slice(-2)}`
  }
  const dedupTicks = (() => {
    const seen = new Set<string>()
    const out: string[] = []
    for (const row of data) {
      const d = String(row.date)
      const label = monthLabel(d)
      if (!seen.has(label)) {
        seen.add(label)
        out.push(d)
      }
    }
    return out
  })()
  return (
    <div className="quant-chart">
      <ResponsiveContainer width="100%" height={285}>
        <LineChart data={data} margin={rank ? { top: 12, right: 12, bottom: 0, left: 0 } : undefined}>
          <CartesianGrid stroke="var(--border)" vertical={false} />
          <XAxis
            dataKey="date"
            minTickGap={28}
            ticks={dedupTicks}
            tickFormatter={monthLabel}
          />
          <YAxis
            width={58}
            domain={rank ? [0, 105] : ['auto', 'auto']}
            ticks={rank ? [0, 25, 50, 75, 100] : undefined}
            tickFormatter={(x) => (rank ? x + '%' : x.toFixed(0))}
          />
          <Tooltip
            formatter={(v) => (typeof v === 'number' ? v.toFixed(2) + (rank ? '%' : '') : String(v))}
          />
          <Legend itemSorter={null} />
          {rows.map((r, i) => {
            const firstPt = data.find((pt) => typeof pt[r.symbol] === 'number')?.[r.symbol] as number | undefined
            const lastPt = [...data].reverse().find((pt) => typeof pt[r.symbol] === 'number')?.[r.symbol] as
              | number
              | undefined
            const netLabel =
              !rank && firstPt && lastPt
                ? ` (${lastPt >= firstPt ? '+' : '−'}${Math.abs(((lastPt - firstPt) / firstPt) * 100).toFixed(1)}%)`
                : ''
            return (
              <Line
                key={r.symbol}
                type="linear"
                dataKey={r.symbol}
                name={`${r.symbol}${netLabel}`}
                stroke={hues[i]}
                strokeWidth={2}
                dot={rank ? { r: 3 } : false}
                connectNulls
                isAnimationActive={false}
              />
            )
          })}
          {!rank && nifty?.length ? (
            <Line
              key="NIFTY 50"
              type="linear"
              dataKey="NIFTY 50"
              stroke="var(--chart-slate, #64748b)"
              strokeWidth={1.75}
              strokeDasharray="5 4"
              dot={false}
              connectNulls
              isAnimationActive={false}
            />
          ) : null}
        </LineChart>
      </ResponsiveContainer>
    </div>
  )
}
const peer = [
  ['ret_21d_percentile', '1M change'],
  ['ret_63d_percentile', '3M change'],
  ['vol_20d_percentile', 'Recent swings'],
  ['delivery_pct_percentile', 'Delivery'],
  ['turnover_percentile', 'Turnover'],
]
const keyEstimators = new Set<Estimator>(['pairwise_risk_ranking', 'raw_downside_floor', 'liquidity_regime'])
const groupHeadStyle: React.CSSProperties = {
  background: 'var(--surface-2)',
  color: 'var(--text-2)',
  fontSize: '12px',
  fontWeight: 600,
  letterSpacing: '0.03em',
  textTransform: 'uppercase',
}
function Scorecard({
  rows,
  ids,
  lookup,
  safes,
}: {
  rows: Compared[]
  ids: readonly Estimator[]
  lookup: Map<string, NonNullable<ReturnType<typeof useRows>['rows']>[number]>
  safes: (NonNullable<ReturnType<typeof useRows>['rows']>[number] | undefined)[]
}) {
  const extra = rows.map((r, i) => {
    const row = lookup.get(r.symbol),
      safe = safes[i]
    return {
      'Latest close': money(r.close),
      '1-Month Return': change(safe?.ret_21d),
      '3-Month Return': change(safe?.ret_63d),
      'Model rank': r.rank ? '#' + r.rank.rank + ' / ' + r.rank.size : 'Under review',
      'Recent 20-Day Swing': dailyMove(valid(safe?.vol_20d) ? safe.vol_20d / Math.sqrt(252) : null),
      'Volume vs usual': valid(row?.volume_ratio) ? fixed(row.volume_ratio) + '×' : null,
      'Daily Traded Value (₹ Crore)': valid(row?.turnover_value)
        ? '₹' +
          (row.turnover_value / 1e7).toLocaleString('en-IN', {
            minimumFractionDigits: 2,
            maximumFractionDigits: 2,
          }) +
          ' Crore'
        : null,
      'Market Sensitivity (60-Day Beta)': valid(r.beta_60) ? fixed(r.beta_60) + '×' : null,
      Promoters: share(r.ownership.promoter_pct),
      'Foreign Institutional Investors': share(r.ownership.fii_pct),
      'Domestic Institutional Investors': share(r.ownership.dii_pct),
    }
  })
  const bestNum = (vals: (number | null | undefined)[], high = false) => {
    const validVals = vals.filter(valid)
    return validVals.length > 1 ? (high ? Math.max(...validVals) : Math.min(...validVals)) : null
  }
  const best1M = bestNum(safes.map((s) => s?.ret_21d), true)
  const bestRank = bestNum(rows.map((r) => r.rank?.rank))
  const bestBeta = bestNum(rows.map((r) => r.beta_60))
  const renderExtraRow = (k: keyof (typeof extra)[number]) => (
    <tr key={k}>
      <th scope="row">{k}</th>
      {extra.map((v, i) => {
        const isBest =
          (k === '1-Month Return' && best1M !== null && safes[i]?.ret_21d === best1M) ||
          (k === 'Model rank' && bestRank !== null && rows[i].rank?.rank === bestRank) ||
          (k === 'Market Sensitivity (60-Day Beta)' && bestBeta !== null && rows[i].beta_60 === bestBeta)
        const toneClass =
          k === '1-Month Return' ? tone(safes[i]?.ret_21d) : k === '3-Month Return' ? tone(safes[i]?.ret_63d) : ''
        const cls = [toneClass, isBest ? 'compare-best' : ''].filter(Boolean).join(' ') || undefined
        return (
          <td key={rows[i].symbol} className={cls}>
            {v[k] ??
              (k === 'Promoters' ? (
                <span
                  title="Professionally managed / no promoter group reported"
                  style={{ borderBottom: '1px dotted var(--text-3)', cursor: 'help' }}
                >
                  —
                </span>
              ) : (
                '—'
              ))}
            {isBest && (
              <span className="tag b0" style={{ marginLeft: 6, marginRight: 0 }}>
                Best
              </span>
            )}
          </td>
        )
      })}
    </tr>
  )
  const renderEstimatorRow = (id: Estimator) => {
    const values = rows.flatMap((r) => (valid(r.modules[id].prediction) ? [r.modules[id].prediction] : []))
    const best =
      values.length > 1 && id !== 'delivery_churn'
        ? id === 'raw_downside_floor'
          ? Math.max(...values)
          : Math.min(...values)
        : null
    return (
      <tr key={id}>
        <th scope="row">{estimatorLabels[id]}</th>
        {rows.map((r) => {
          const isBest = best !== null && r.modules[id].prediction === best
          return (
            <td key={r.symbol} className={isBest ? 'compare-best' : ''}>
              <ComparisonValue id={id} entry={r.modules[id]} showBaselines={false} />
              {isBest && keyEstimators.has(id) && (
                <span className="tag b0" style={{ marginLeft: 6, marginRight: 0 }}>
                  Best
                </span>
              )}
            </td>
          )
        })}
      </tr>
    )
  }
  const renderGroup = (title: string) => (
    <tr key={title}>
      <th colSpan={rows.length + 1} scope="colgroup" style={groupHeadStyle}>
        {title}
      </th>
    </tr>
  )
  return (
    <div className="structuredTable matrix">
      <table>
        <thead>
          <tr>
            <th>Measure</th>
            {rows.map((r) => (
              <th key={r.symbol} scope="col">
                <Link href={stockPath(r.symbol)}>{r.symbol}</Link>
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {ids === primary ? (
            <>
              {renderGroup('Price & Momentum')}
              {(['Latest close', '1-Month Return', '3-Month Return', 'Model rank'] as const).map(renderExtraRow)}
              {renderGroup('21-Day Risk Estimates')}
              {ids.map(renderEstimatorRow)}
              {(['Recent 20-Day Swing', 'Volume vs usual', 'Daily Traded Value (₹ Crore)'] as const).map(
                renderExtraRow,
              )}
              {renderGroup('Exposure & Ownership')}
              {(
                [
                  'Market Sensitivity (60-Day Beta)',
                  'Promoters',
                  'Foreign Institutional Investors',
                  'Domestic Institutional Investors',
                ] as const
              ).map(renderExtraRow)}
            </>
          ) : (
            ids.map(renderEstimatorRow)
          )}
        </tbody>
      </table>
    </div>
  )
}
export default function Compare() {
  const { cohort, search } = useDashboard(),
    { compare, watch } = usePersonal()
  const [months, setMonths] = useState(12)
  const [showNifty, setShowNifty] = useState(false)
  const resource = useData<Compared[]>(
    compare.length ? '/compare?' + new URLSearchParams({ symbols: compare.join(','), cohort }) : '',
  )
  const nifty = useData<NiftySeries>(showNifty ? '/benchmark/nifty50' : '')
  const d = resource.value?.data
  const lookup = new Map(useRows('full').rows?.map((r) => [r.symbol, r]))
  const safes = d ? d.map((r) => (r.anomaly_date ? undefined : lookup.get(r.symbol))) : []
  return (
    <>
      <div className="line">
        <h1>Compare stocks</h1>
      </div>
      <p>Pin up to four listings from search, My Stocks or the screener.</p>
      <div style={{ display: 'flex', alignItems: 'center', gap: 10, flexWrap: 'wrap', marginBottom: 14 }}>
        <button type="button" className="bento-pill neu" style={{ padding: '8px 16px', cursor: 'pointer', border: '1px solid var(--border-control)' }} onClick={() => search()}>
          + Find a stock
        </button>
        <Link href="/stocks" className="bento-pill neu" style={{ padding: '8px 16px', border: '1px solid var(--border-control)' }}>
          Browse stocks →
        </Link>
        <Link href="/watchlist" className="bento-pill neu" style={{ padding: '8px 16px', border: '1px solid var(--border-control)' }}>
          My Stocks →
        </Link>
      </div>
      {!compare.length && watch.length > 0 && (
        <div className="chips">
          {watch.map((x) => (
            <button key={x.symbol} onClick={() => toggleCompare(x.symbol)}>
              {x.symbol}
            </button>
          ))}
        </div>
      )}
      {compare.length > 0 &&
        (!d ? (
          <State request={resource} />
        ) : (
          <>
            <section className="compareCards" style={{ '--slots': d.length } as React.CSSProperties}>
              {d.map((r, i) => (
                <article key={r.symbol} style={{ borderTop: '3px solid ' + hues[i], minWidth: 0 }}>
                  <div className="line">
                    <h2>{r.symbol}</h2>
                    <div style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                      <StockActions compact symbol={r.symbol} />
                      <button
                        type="button"
                        className="icon"
                        aria-label={`Remove ${r.symbol} from compare`}
                        title="Remove from compare"
                        onClick={() => toggleCompare(r.symbol)}
                        style={{ minHeight: 28, width: 28, padding: 0, borderRadius: 9999 }}
                      >
                        ×
                      </button>
                    </div>
                  </div>
                  <p title={cleanName(r.name ?? '')}>{cleanName(r.name ?? '')}</p>
                  <small style={{ display: 'block', whiteSpace: 'nowrap', overflow: 'hidden', textOverflow: 'ellipsis' }}>
                    {money(r.close) ?? '—'} · {r.cohort === 'liquid' ? 'Top 400' : 'All stocks'}
                  </small>
                  <small>
                    {r.rank
                      ? 'Model position ' + r.rank.rank + ' / ' + r.rank.size
                      : 'Model rank under review'}
                  </small>
                </article>
              ))}
              {d.length < 4 && (
                <button
                  type="button"
                  onClick={() => search()}
                  style={{
                    border: '2px dashed var(--border-control)',
                    borderRadius: 20,
                    background: 'transparent',
                    minHeight: 110,
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    color: 'var(--text-secondary)',
                    fontSize: 13,
                    fontWeight: 600,
                    cursor: 'pointer',
                  }}
                >
                  + Add {d.length === 2 ? '3rd' : '4th'} stock to compare
                </button>
              )}
            </section>
            <section className="bento-kpi-grid" aria-label="Head-to-head leaders">
              {(() => {
                const pick = (fn: (r: Compared) => number | null | undefined, high = false) => {
                  const vRows = d.flatMap((r) => {
                    const val = fn(r)
                    return valid(val) ? [{ r, val }] : []
                  })
                  if (!vRows.length) return null
                  return vRows.reduce((b, c) => (high ? c.val > b.val : c.val < b.val) ? c : b)
                }
                const calmest = pick((r) => r.modules.pairwise_risk_ranking.prediction)
                const tightest = pick((r) => r.modules.raw_downside_floor.prediction, true)
                const lowestCost = pick((r) => r.modules.liquidity_regime.prediction)
                const bestRank = pick((r) => r.rank?.rank)
                const leader = calmest?.r.symbol ?? bestRank?.r.symbol ?? d[0]?.symbol
                return (
                  <>
                    <article className="bento-kpi-card hero-accent" style={{ minHeight: 120 }}>
                      <div className="bento-kpi-foot"><strong>Overall Risk Leader</strong></div>
                      <div className="bento-kpi-value" style={{ fontSize: 26 }}>{leader ?? '—'}</div>
                      <div className="bento-kpi-foot">
                        <span>Lowest expected swings{calmest ? ` (${dailyMove(calmest.val)})` : ''}</span>
                      </div>
                    </article>
                    <article className="bento-kpi-card" style={{ minHeight: 120 }}>
                      <div className="bento-kpi-foot"><strong>Tightest 1-Month Floor</strong></div>
                      <div className="bento-kpi-value" style={{ fontSize: 26 }}>{tightest?.r.symbol ?? '—'}</div>
                      <div className="bento-kpi-foot">
                        <span>{tightest ? signed(tightest.val) : '—'}</span>
                      </div>
                    </article>
                    <article className="bento-kpi-card" style={{ minHeight: 120 }}>
                      <div className="bento-kpi-foot"><strong>Lowest Trading Cost</strong></div>
                      <div className="bento-kpi-value" style={{ fontSize: 26 }}>{lowestCost?.r.symbol ?? '—'}</div>
                      <div className="bento-kpi-foot">
                        <span>{lowestCost ? pct(lowestCost.val) : '—'}</span>
                      </div>
                    </article>
                    <article className="bento-kpi-card" style={{ minHeight: 120 }}>
                      <div className="bento-kpi-foot"><strong>Highest Model Rank</strong></div>
                      <div className="bento-kpi-value" style={{ fontSize: 26 }}>{bestRank?.r.symbol ?? '—'}</div>
                      <div className="bento-kpi-foot">
                        <span>{bestRank ? `Rank #${bestRank.val}` : '—'}</span>
                      </div>
                    </article>
                  </>
                )
              })()}
            </section>
            <section className="bento-card">
              <div className="line">
                <h2>Adjusted prices · base 100</h2>
                <div style={{ display: 'flex', alignItems: 'center', gap: 12, flexWrap: 'wrap' }}>
                  <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 13, cursor: 'pointer' }}>
                    <input
                      type="checkbox"
                      checked={showNifty}
                      onChange={(e) => setShowNifty(e.target.checked)}
                    />
                    Compare vs NIFTY 50
                  </label>
                  <div className="switch">
                    {Object.entries({ '3M': 3, '6M': 6, '1Y': 12, '3Y': 36 }).map(([k, v]) => (
                      <button key={k} aria-pressed={v === months} onClick={() => setMonths(v)}>
                        {k}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
              <p>Each series starts at 100 on its first observation in the chosen period.</p>
              <Trajectories rows={d} months={months} nifty={showNifty ? nifty.value?.data.series : undefined} />
              <h2>Saved rank percentiles</h2>
              <p>
                Rank follows each listing’s stated universe. Earlier verified observations remain visible for
                flagged stocks.
              </p>
              <Trajectories rows={d} months={months} rank />
            </section>
            <section className="bento-card">
              <h2>Head-to-head comparison</h2>
              <p>
                Highlights mark the lower risk reading or milder ending-return estimate among the selected
                listings.
              </p>
              <Scorecard rows={d} ids={primary} lookup={lookup} safes={safes} />
            </section>
            <details className="prediction-tier">
              <summary>Shadow · Research comparison</summary>
              <Scorecard rows={d} ids={shadow} lookup={lookup} safes={safes} />
            </details>
            <section>
              <h2>Peer profile</h2>
              <Columns
                label="Saved stock peer percentiles"
                data={peer.map(([k, label]) => ({
                  label,
                  ...Object.fromEntries(d.map((r) => [r.symbol, r.peers[k] ?? null])),
                }))}
                series={d.map((r, i) => ({ key: r.symbol, name: r.symbol, color: hues[i] }))}
              />
            </section>
          </>
        ))}
    </>
  )
}
