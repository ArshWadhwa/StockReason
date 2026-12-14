import { type ReactNode, useId, useState } from 'react'
import {
  Area,
  CartesianGrid,
  ComposedChart,
  Line,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import type { NiftySeries, Stock } from './types'
import { useData } from './client'
import { change, count, dateText, money, valid } from './format'
import { groups } from './copy'

const ranges = { '3M': 3, '6M': 6, '1Y': 12, '3Y': 36 }
const monthLabel = (stamp: number) =>
  new Date(stamp).toLocaleDateString('en-GB', { timeZone: 'UTC', month: 'short', year: '2-digit' })
export default function History({
  data,
  scenario,
  scenarioToggle,
}: {
  data: Stock
  scenario?: number | null
  scenarioToggle?: ReactNode
}) {
  const gradient = useId()
  const [months, setMonths] = useState(12),
    [cursor, setCursor] = useState<number | null>(null),
    [compareNifty, setCompareNifty] = useState(false)
  const nifty = useData<NiftySeries>(compareNifty ? '/benchmark/nifty50' : '')
  const end = data.prices.at(-1)?.date ?? data.history.at(-1)?.date
  if (!end)
    return (
      <section>
        <h2>Price history</h2>
        <p>No verified history available.</p>
      </section>
    )
  const from = new Date(end)
  from.setUTCMonth(from.getUTCMonth() - months)
  const start = from.toISOString().slice(0, 10)
  const prices = data.prices.filter((p) => p.date >= start && valid(p.close) && p.close > 0)
  const ranks = data.history.filter(
    (r) => r.date >= start && (!data.rank_history_warning_from || r.date < data.rank_history_warning_from),
  )
  const anomaly = data.rank_history_warning_from
  const datedSlice = anomaly && prices.length > 0 && prices[0].date >= anomaly
  const dates = datedSlice
    ? prices.map((p) => p.date)
    : [...new Set([...prices, ...ranks].map((r) => r.date))].sort()
  if (!dates.length)
    return (
      <section>
        <h2>Price history</h2>
        <p>No verified observations in this window.</p>
      </section>
    )
  const priceByDate = new Map(prices.map((p) => [p.date, p.close])),
    rankByDate = new Map(ranks.map((r) => [r.date, r]))
  const first = prices[0]?.close,
    last = prices.at(-1)?.close
  const niftyWindow = (nifty.value?.data.series ?? []).filter(
    (p) => p.date >= (prices[0]?.date ?? start) && p.date <= end && valid(p.close) && p.close > 0,
  )
  const niftyBase = niftyWindow[0]?.close
  const niftyByDate = new Map(
    valid(first) && valid(niftyBase) && niftyBase > 0
      ? niftyWindow.map((p) => [p.date, (p.close / niftyBase) * first])
      : [],
  )
  const chart = dates.map((date) => ({
    date,
    time: Date.parse(date),
    close: priceByDate.get(date) ?? null,
    nifty: compareNifty ? (niftyByDate.get(date) ?? null) : null,
    rank: rankByDate.get(date) ?? null,
    percentile: rankByDate.get(date)?.percentile ?? null,
  }))
  const low = prices.length ? Math.min(...prices.map((p) => p.close)) : null
  const high = prices.length ? Math.max(...prices.map((p) => p.close)) : null
  const index = Math.min(cursor ?? dates.length - 1, dates.length - 1),
    selected = chart[index]
  const split = data.volatility_warning?.action_date
  const splitTime = split && split >= dates[0] && split <= end ? Date.parse(split) : null
  const domain = [Date.parse(dates[0]), Date.parse(end)]
  const tickCount = months <= 6 ? 4 : months <= 12 ? 6 : 7
  const selectedRank = selected.rank
  const selectedActivity = data.price_activity?.[selected.date]
  const visibleActions = (data.corporate_actions ?? []).filter(
    (a) => a.date >= dates[0] && a.date <= end,
  )
  const axis = (
    <XAxis
      type="number"
      dataKey="time"
      domain={domain}
      tickCount={tickCount}
      tickFormatter={monthLabel}
      minTickGap={16}
    />
  )
  const crosshair = <ReferenceLine x={selected.time} stroke="var(--chart-slate)" strokeDasharray="3 4" />
  const mark =
    splitTime !== null ? (
      <ReferenceLine x={splitTime} stroke="var(--risk-high)" strokeWidth={2} strokeDasharray="6 4" />
    ) : null
  return (
    <section className="historySection">
      <div className="line">
        <h2>Adjusted price and rank history</h2>
        <div className="line">
          {scenarioToggle}
          <label className="scenario-toggle">
            <input
              type="checkbox"
              checked={compareNifty}
              onChange={(e) => setCompareNifty(e.target.checked)}
            />
            Compare vs NIFTY 50
          </label>
          <div className="switch" role="group" aria-label="Chart period">
            {Object.entries(ranges).map(([label, n]) => (
              <button
                key={label}
                aria-pressed={n === months}
                onClick={() => {
                  setMonths(n)
                  setCursor(null)
                }}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </div>
      {split && (
        <p className="notice caution">
          Split boundary · {dateText(split)}. Rank points from {dateText(data.rank_history_warning_from)} are
          under review. Earlier saved ranks remain visible.
        </p>
      )}
      {datedSlice && (
        <p className="caption">
          Adjusted closes shown for the available slice {dateText(prices[0].date)} to{' '}
          {dateText(prices.at(-1)?.date)}.
        </p>
      )}
      {valid(first) && valid(last) && valid(low) && valid(high) && (
        <dl className="historyStats">
          {[
            [datedSlice ? 'Post-Split Return' : 'Period return', change(last / first - 1), last / first - 1],
            [datedSlice ? 'Post-Split High' : 'Period high', money(high), null],
            [datedSlice ? 'Post-Split Low' : 'Period low', money(low), null],
            ['From high', change(last / high - 1), last / high - 1],
            ['Sessions shown', `${prices.length} days`, null],
          ].map(([k, v, num]) => (
            <div key={String(k)}>
              <dt>{k}</dt>
              <dd style={{ color: typeof num === 'number' ? (num >= 0 ? 'var(--positive)' : 'var(--danger)') : undefined }}>
                {v}
              </dd>
            </div>
          ))}
        </dl>
      )}
      {valid(low) && valid(high) && high > low && valid(last) && (
        <div
          style={{
            margin: '10px 0 14px',
            padding: '10px 14px',
            borderRadius: 12,
            background: 'var(--bg-surface-subtle)',
            display: 'flex',
            alignItems: 'center',
            gap: 12,
            fontSize: 12,
          }}
        >
          <span style={{ fontWeight: 600, color: 'var(--text-secondary)', whiteSpace: 'nowrap' }}>
            {money(low)}
          </span>
          <div style={{ flex: 1, height: 6, borderRadius: 9999, background: 'var(--border-control)', position: 'relative' }}>
            <span
              style={{
                position: 'absolute',
                left: `calc(${Math.max(0, Math.min(100, ((last - low) / (high - low)) * 100))}% - 6px)`,
                top: -3,
                width: 12,
                height: 12,
                borderRadius: 9999,
                background: 'var(--brand-indigo)',
                border: '2px solid var(--bg-surface)',
              }}
            />
          </div>
          <span style={{ fontWeight: 600, color: 'var(--text-secondary)', whiteSpace: 'nowrap' }}>
            {money(high)}
          </span>
          <span style={{ color: 'var(--text-muted)', whiteSpace: 'nowrap' }}>
            ({Math.abs((last / high - 1) * 100).toFixed(1)}% off high)
          </span>
        </div>
      )}
      <article
        className="quant-panel quant-history"
        tabIndex={0}
        aria-label="Explore saved chart dates using the left and right arrow keys"
        onKeyDown={(e) => {
          if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return
          e.preventDefault()
          setCursor(
            e.key === 'Home'
              ? 0
              : e.key === 'End'
                ? dates.length - 1
                : Math.max(0, Math.min(dates.length - 1, index + (e.key === 'ArrowLeft' ? -1 : 1))),
          )
        }}
      >
        <output>
          {dateText(selected.date)} · {money(selected.close) ?? 'Price unavailable'}
          {selectedActivity
            ? ` (O ${money(selectedActivity.open) ?? '—'} · H ${money(selectedActivity.high) ?? '—'} · L ${money(selectedActivity.low) ?? '—'} · Vol ${valid(selectedActivity.volume) ? count(selectedActivity.volume) : '—'})`
            : ''}{' '}
          ·{' '}
          {selectedRank
            ? 'Saved rank #' + count(selectedRank.rank) + ' of ' + count(selectedRank.size)
            : 'No saved rank on this date'}
        </output>
        {!!prices.length && (
          <div className="quant-chart">
            <ResponsiveContainer width="100%" height={270}>
              <ComposedChart data={chart} syncId="stock-history" syncMethod="value">
                <defs>
                  <linearGradient id={gradient} x1="0" x2="0" y1="0" y2="1">
                    <stop offset="0%" stopColor="var(--brand)" stopOpacity={0.24} />
                    <stop offset="100%" stopColor="var(--brand)" stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid vertical={false} stroke="var(--border)" />
                {axis}
                <YAxis
                  orientation="right"
                  width={83}
                  domain={['auto', 'auto']}
                  tickFormatter={(v) => '₹' + count(v)}
                />
                {datedSlice && (
                  <ReferenceArea
                    x1={domain[0]}
                    x2={Date.parse(prices[0].date)}
                    fill="var(--chart-slate)"
                    fillOpacity={0.16}
                    label={{
                      value:
                        innerWidth < 700
                          ? 'Pre-split data withheld'
                          : 'Pre-split prices withheld pending adjustment reconciliation',
                      position: 'center',
                      fill: 'var(--text-2)',
                    }}
                  />
                )}
                {high !== null && (
                  <ReferenceLine y={high} stroke="var(--chart-slate)" strokeDasharray="3 5" />
                )}
                {low !== null && <ReferenceLine y={low} stroke="var(--chart-slate)" strokeDasharray="3 5" />}
                {valid(scenario) && (
                  <ReferenceLine
                    y={scenario}
                    ifOverflow="extendDomain"
                    stroke="var(--risk-high)"
                    strokeDasharray="7 5"
                    label={({ viewBox }) => {
                      if (!viewBox) return null
                      const text = 'Floor ≈ ₹' + count(Math.round(scenario))
                      const w = text.length * 6.5 + 14
                      const x = viewBox.x + viewBox.width - w - 6
                      const y = viewBox.y
                      return (
                        <g>
                          <rect
                            x={x}
                            y={y - 10}
                            width={w}
                            height={20}
                            rx={4}
                            fill="var(--risk-high-soft)"
                            stroke="var(--risk-high)"
                          />
                          <text
                            x={x + w / 2}
                            y={y}
                            fill="var(--risk-high)"
                            fontSize={11}
                            fontWeight={600}
                            textAnchor="middle"
                            dominantBaseline="central"
                          >
                            {text}
                          </text>
                        </g>
                      )
                    }}
                  />
                )}
                {crosshair}
                {mark}
                <Tooltip
                  labelFormatter={(v) => dateText(new Date(Number(v)).toISOString())}
                  formatter={(v) => money(Number(v)) ?? '—'}
                />
                {compareNifty && (
                  <Line
                    name="NIFTY 50 (rebased)"
                    dataKey="nifty"
                    type="linear"
                    connectNulls
                    stroke="var(--chart-slate)"
                    strokeDasharray="5 4"
                    dot={false}
                    isAnimationActive={false}
                  />
                )}
                <Area
                  name="Adjusted close"
                  dataKey="close"
                  type="linear"
                  connectNulls
                  stroke="var(--brand)"
                  fill={'url(#' + gradient + ')'}
                  isAnimationActive={false}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        )}
        <h3>Saved rank trajectory</h3>
        <p>Higher placement is better. The dashed line connects saved observations.</p>
        {ranks.length ? (
          <div className="quant-chart">
            <ResponsiveContainer width="100%" height={215}>
              <ComposedChart data={chart} syncId="stock-history" syncMethod="value">
                {axis}
                <YAxis
                  orientation="right"
                  domain={[0, 100]}
                  interval={0}
                  ticks={[0, 20, 40, 60, 80, 100]}
                  width={83}
                  tickFormatter={(v) => v + '%'}
                />
                {groups.map((g, i) => (
                  <ReferenceArea
                    key={g}
                    y1={i * 20}
                    y2={(i + 1) * 20}
                    fill={i % 2 === 0 ? 'var(--brand-soft)' : 'var(--surface-2)'}
                    fillOpacity={0.75}
                    stroke="none"
                  />
                ))}
                <Tooltip
                  labelFormatter={(v) => dateText(new Date(Number(v)).toISOString())}
                  content={({ label, payload }) => {
                    const r = payload?.[0]?.payload?.rank as Stock['history'][number] | undefined
                    return r ? (
                      <div className="quant-tooltip">
                        {dateText(new Date(Number(label)).toISOString())}
                        <br />
                        Rank #{count(r.rank)} of {count(r.size)}
                      </div>
                    ) : null
                  }}
                />
                {anomaly && anomaly <= end && (
                  <ReferenceArea
                    x1={Math.max(domain[0], Date.parse(anomaly))}
                    x2={domain[1]}
                    fill="var(--risk-high)"
                    fillOpacity={0.18}
                  />
                )}
                {crosshair}
                {mark}
                <Line
                  dataKey="percentile"
                  name="Rank percentile"
                  connectNulls
                  stroke="var(--brand)"
                  strokeDasharray="4 4"
                  dot={{ r: 3, fill: 'var(--brand)' }}
                  isAnimationActive={false}
                />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        ) : (
          <p>No verified ranks available in this period.</p>
        )}
      </article>
      {visibleActions.length > 0 && (
        <div style={{ display: 'flex', flexWrap: 'wrap', gap: 8, marginTop: 10, alignItems: 'center', fontSize: 12 }}>
          <span style={{ color: 'var(--text-muted)', fontWeight: 600 }}>Corporate actions in window:</span>
          {visibleActions.map((a) => (
            <span key={a.date + a.type} className="bento-pill neu">
              {dateText(a.date)} · {a.type}
            </span>
          ))}
        </div>
      )}
    </section>
  )
}
