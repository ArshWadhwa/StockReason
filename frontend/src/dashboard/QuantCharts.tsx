import { usePersonal } from './personalStore'
import { StockActions } from './PersonalActions'
import { median, percent } from './quantMetrics'
import { useMemo, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  LabelList,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ErrorBar,
} from 'recharts'
import { useDashboard, stockPath } from './context'
import { calmer, cost, swing, type Row } from './selectors'
import { change, count, money, valid } from './format'
import { groups, costs } from './copy'
import { Link } from './ui'

const palette = [
  'var(--brand)',
  'var(--chart-slate)',
  'var(--risk-high)',
  'var(--risk-low)',
  'var(--chart-rose)',
]
type Datum = { label: string; [key: string]: string | number | null | [number, number] }
export function Columns({
  data,
  series,
  format = percent,
  reference,
  label,
  direct = false,
}: {
  data: Datum[]
  series: { key: string; name: string; color?: string; error?: string }[]
  format?: (x: number) => string
  reference?: number
  label: string
  direct?: boolean
}) {
  if (!data.some((r) => series.some((s) => valid(r[s.key] as number))))
    return <p>No verified comparison available.</p>
  return (
    <div className="quant-chart" aria-label={label}>
      <ResponsiveContainer width="100%" height={260}>
        <BarChart data={data} margin={{ top: 24, left: 0, right: 10, bottom: 4 }}>
          <CartesianGrid vertical={false} stroke="var(--border)" />
          <XAxis dataKey="label" interval="preserveStartEnd" minTickGap={12} tickMargin={8} />
          <YAxis width={61} tickFormatter={format} />
          <ReferenceLine y={0} stroke="var(--chart-slate)" />
          {reference !== undefined && (
            <ReferenceLine y={reference} stroke="var(--risk-high)" strokeWidth={2} strokeDasharray="6 4" />
          )}
          <Tooltip
            cursor={{ fill: 'var(--surface-2)' }}
            formatter={(value) => (typeof value === 'number' ? format(value) : String(value))}
          />
          {series.length > 1 && <Legend itemSorter={null} />}
          {series.map(({ key, name, error }, i) => (
            <Bar
              key={key}
              dataKey={key}
              name={name}
              fill={series[i].color ?? palette[i % palette.length]}
              radius={[10, 10, 4, 4]}
              isAnimationActive={false}
            >
              {direct && (
                <LabelList
                  dataKey={key}
                  position="top"
                  formatter={(v) => (typeof v === 'number' ? format(v) : '')}
                  fill="var(--text-2)"
                />
              )}
              {error && <ErrorBar dataKey={error} width={6} stroke="var(--text)" direction="y" />}
            </Bar>
          ))}
        </BarChart>
      </ResponsiveContainer>
      <details className="chart-values">
        <summary>Chart data</summary>
        <div className="structuredTable">
          <table>
            <thead>
              <tr>
                <th scope="col">Group</th>
                {series.map((s) => (
                  <th scope="col" key={s.key}>
                    {s.name}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {data.map((r, i) => (
                <tr key={i}>
                  <th scope="row">{r.label}</th>
                  {series.map((s) => (
                    <td key={s.key}>{typeof r[s.key] === 'number' ? format(Number(r[s.key])) : '—'}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </details>
    </div>
  )
}
export function MarketMap({
  rows,
  onSelectStock,
}: {
  rows: Row[]
  onSelectStock?: (symbol: string) => void
}) {
  const { navigate, cohort } = useDashboard()
  const saved = new Set(usePersonal().watch.map((x) => x.symbol))
  const [focused, setFocused] = useState('')
  const [highlightSaved, setHighlightSaved] = useState(true)

  const [axis, setAxis] = useState<'rank' | 'downside'>('rank'),
    [color, setColor] = useState<'group' | 'cost'>('group')
  const points = useMemo(
    () =>
      rows.flatMap((r) => {
        if (r.volatility_warning || !valid(r.volatility_percentile)) return []
        const y = axis === 'rank' ? r.percentile : valid(r.raw_return_floor) ? r.raw_return_floor * 100 : null
        return valid(y) ? [{ x: r.volatility_percentile, y, symbol: r.symbol, row: r }] : []
      }),
    [rows, axis],
  )
  const stock = (symbol: string) => stockPath(symbol) + '?universe=' + cohort
  const colors =
    color === 'group'
      ? ['#e11d48', '#d97706', '#94a3b8', '#4f46e5', '#059669']
      : ['#059669', '#64748b', '#d97706']
  const legend = color === 'group' ? groups : costs
  const dotColor = (row: Row) => colors[color === 'group' ? row.quintile - 1 : (cost(row) ?? 1)]
  const basePoints = highlightSaved ? points.filter((p) => !saved.has(p.row.symbol)) : points
  const savedPoints = highlightSaved ? points.filter((p) => saved.has(p.row.symbol)) : []
  const handleDotClick = (d: { payload?: { row?: Row } }) => {
    const symbol = d.payload?.row?.symbol
    if (!symbol) return
    if (onSelectStock) onSelectStock(symbol)
    else navigate(stock(symbol))
  }
  return (
    <article className="quant-panel">
      <div className="line">
        <div>
          <h2>NSE risk–return landscape</h2>
          <p>
            Compare expected swings with relative rank or the bad-case return. Rings mark stocks that also
            meet the low-cost and company-share shortlist rules.
          </p>
        </div>
        <div className="map-controls">
          <label>
            Vertical axis{' '}
            <select value={axis} onChange={(e) => setAxis(e.target.value as typeof axis)}>
              <option value="rank">Model rank percentile</option>
              <option value="downside">Bad-case return</option>
            </select>
          </label>
          <label>
            Color by{' '}
            <select value={color} onChange={(e) => setColor(e.target.value as typeof color)}>
              <option value="group">Model group</option>
              <option value="cost">Trading cost risk</option>
            </select>
          </label>
          <label
            style={{
              display: 'inline-flex',
              alignItems: 'center',
              gap: 6,
              alignSelf: 'end',
              padding: '6px 10px',
              borderRadius: 999,
              border: '1px solid var(--border)',
              background: highlightSaved ? 'var(--surface-2)' : 'transparent',
              cursor: 'pointer',
              whiteSpace: 'nowrap',
            }}
          >
            <input
              type="checkbox"
              checked={highlightSaved}
              onChange={(e) => setHighlightSaved(e.target.checked)}
              style={{ width: 16, height: 16, margin: 0 }}
            />
            Highlight My Stocks
          </label>
        </div>
      </div>
      {points.length ? (
        <>
          <div className="quant-chart">
            <ResponsiveContainer width="100%" height={370}>
              <ScatterChart margin={{ top: 18, left: 0, right: 24, bottom: 30 }}>
                <CartesianGrid stroke="var(--border)" strokeDasharray="3 5" />
                <XAxis
                  type="number"
                  dataKey="x"
                  domain={[0, 100]}
                  tickCount={6}
                  name="Swing percentile"
                  label={{ value: 'Expected swings percentile', position: 'bottom', offset: 8 }}
                />
                <YAxis
                  type="number"
                  dataKey="y"
                  width={58}
                  domain={axis === 'rank' ? [0, 100] : ['auto', 'auto']}
                  name={axis === 'rank' ? 'Model percentile' : 'Bad-case return'}
                  tickFormatter={(v) => (axis === 'rank' ? String(v) : v + '%')}
                />
                {axis === 'rank' && (
                  <ReferenceArea x1={0} x2={50} y1={80} y2={100} fill="var(--risk-low)" fillOpacity={0.1} />
                )}
                <Tooltip
                  cursor={{ stroke: 'var(--chart-slate)', strokeDasharray: '4 4' }}
                  content={({ payload }) => {
                    const r = payload?.[0]?.payload?.row as Row | undefined
                    return r ? (
                      <div className="quant-tooltip">
                        <b>{r.symbol}</b>
                        <small>{r.name}</small>
                        <div>
                          Close {money(r.close) ?? '—'} · Rank #{count(r.rank)} · {groups[r.quintile - 1]}
                        </div>
                        <div>
                          Daily move{' '}
                          {valid(r.daily_rms_return) ? '±' + percent(r.daily_rms_return * 100) : '—'} · Bad
                          case {change(r.raw_return_floor) ?? '—'}
                        </div>
                        <div>
                          Cost risk{' '}
                          {valid(r.liquidity_probability) ? percent(r.liquidity_probability * 100) : '—'} ·
                          High delivery{' '}
                          {valid(r.settlement_delivery_probability)
                            ? percent(r.settlement_delivery_probability * 100)
                            : '—'}
                        </div>
                      </div>
                    ) : null
                  }}
                />
                <Scatter
                  data={basePoints}
                  isAnimationActive={false}
                  onClick={handleDotClick}
                >
                  {basePoints.map(({ row }) => (
                    <Cell
                      key={row.symbol}
                      fill={dotColor(row)}
                      fillOpacity={highlightSaved ? 0.32 : 0.72}
                      stroke={calmer(row) ? 'var(--text)' : 'none'}
                      strokeOpacity={highlightSaved ? 0.32 : 1}
                      strokeWidth={1}
                    />
                  ))}
                </Scatter>
                {savedPoints.length > 0 && (
                  <Scatter
                    data={savedPoints}
                    isAnimationActive={false}
                    onClick={handleDotClick}
                    shape={(props: { cx?: number; cy?: number; payload?: { row: Row } }) => {
                      const { cx, cy, payload } = props
                      if (cx == null || cy == null || !payload) return <g />
                      return (
                        <circle
                          cx={cx}
                          cy={cy}
                          r={7}
                          fill={dotColor(payload.row)}
                          fillOpacity={0.95}
                          stroke="#f59e0b"
                          strokeWidth={2.5}
                          style={{ cursor: 'pointer', filter: 'drop-shadow(0 0 2px #ffffff)' }}
                        />
                      )
                    }}
                  >
                    <LabelList
                      dataKey="symbol"
                      content={(props) => {
                        const { x, y, value } = props
                        if (typeof x !== 'number' || typeof y !== 'number' || !value) return null
                        return (
                          <text
                            x={x}
                            y={y < 24 ? y + 19 : y - 11}
                            textAnchor="middle"
                            fill="var(--text)"
                            stroke="var(--surface)"
                            strokeWidth={3}
                            paintOrder="stroke"
                            fontSize={11}
                            fontWeight={700}
                            style={{ pointerEvents: 'none' }}
                          >
                            {String(value)}
                          </text>
                        )
                      }}
                    />
                  </Scatter>
                )}
              </ScatterChart>
            </ResponsiveContainer>
          </div>
          <ul className="chart-legend">
            {legend.map((v, i) => (
              <li key={v}>
                <i style={{ background: colors[i] }} />
                {v}
              </li>
            ))}
          </ul>
          <p className="caption">
            {count(points.length)} plotted · {count(rows.length - points.length)} omitted where an axis value
            is missing or under review. The shaded zone uses rank and swings only.
          </p>
          <details>
            <summary>Find a plotted stock</summary>
            <form
              onSubmit={(e) => {
                e.preventDefault()
                const s = new FormData(e.currentTarget).get('stock')
                if (s) navigate(stock(String(s)))
              }}
            >
              <select
                aria-label="Plotted stock"
                name="stock"
                value={focused}
                onChange={(e) => setFocused(e.target.value)}
              >
                <option value="">Choose symbol</option>
                {[...points]
                  .sort((a, b) => a.row.symbol.localeCompare(b.row.symbol))
                  .map((p) => (
                    <option key={p.row.symbol}>{p.row.symbol}</option>
                  ))}
              </select>{' '}
              <button>Open stock</button>
              {focused && <StockActions symbol={focused} />}
            </form>
          </details>
        </>
      ) : (
        <p>
          No verified points match these filters. <Link href="/stocks">Browse stocks</Link>
        </p>
      )}
    </article>
  )
}
export function Histogram({ rows, kind }: { rows: Row[]; kind: 'move' | 'tail' }) {
  const daily = kind === 'move',
    step = daily ? 0.5 : 2
  const sample = rows.flatMap((r) => {
    const n = daily ? r.daily_rms_return : r.raw_return_floor
    return valid(n) && !r.volatility_warning ? [{ value: n * 100, tier: swing(r) }] : []
  })
  const middle = median(sample.map((r) => r.value))
  const edge = daily ? [0, 5] : [-30, 0]
  const low = Math.min(edge[0], ...sample.map((v) => Math.floor(v.value / step) * step))
  const high = Math.max(edge[1], ...sample.map((v) => Math.ceil(v.value / step) * step))
  const bins = Array.from({ length: Math.max(1, Math.ceil((high - low) / step)) }, (_, i) => ({
    start: low + i * step,
    calm: 0,
    normal: 0,
    turbulent: 0,
    unknown: 0,
    tail: 0,
    other: 0,
  }))
  for (const { value, tier } of sample) {
    const bucket = bins[Math.min(bins.length - 1, Math.floor((value - low) / step))]
    bucket[
      daily
        ? tier === 0
          ? 'calm'
          : tier === 1
            ? 'normal'
            : tier === 2
              ? 'turbulent'
              : 'unknown'
        : value < -15
          ? 'tail'
          : 'other'
    ]++
  }
  const series = daily
    ? ([
        ['calm', 'Calm', 3],
        ['normal', 'Normal', 1],
        ['turbulent', 'Turbulent', 2],
        ['unknown', 'Unclassified', 0],
      ] as const)
    : ([
        ['tail', 'Below −15%', 2],
        ['other', 'Other estimates', 0],
      ] as const)
  return (
    <article className="quant-panel">
      <h3>{daily ? 'Expected daily move distribution' : 'Bad-case return distribution'}</h3>
      <p>
        {count(sample.length)} estimates · Median {middle === null ? '—' : percent(middle)}
      </p>
      <div className="quant-chart">
        <ResponsiveContainer width="100%" height={240}>
          <BarChart data={bins} margin={{ top: 10, right: 12, left: 0, bottom: 2 }}>
            <CartesianGrid vertical={false} stroke="var(--border)" />
            <XAxis dataKey="start" tickFormatter={(v) => v + '%'} minTickGap={16} />
            <YAxis allowDecimals={false} width={38} />
            <Tooltip
              labelFormatter={(v) => v + '% to ' + (Number(v) + step) + '%'}
              cursor={{ fill: 'var(--surface-2)' }}
            />
            {middle !== null && (
              <ReferenceLine
                x={bins[Math.min(bins.length - 1, Math.floor((middle - low) / step))].start}
                stroke="var(--text)"
                strokeDasharray="5 3"
              />
            )}
            <Legend />
            {series
              .filter(([k]) => k !== 'unknown' || bins.some((b) => b.unknown))
              .map(([k, name, c]) => (
                <Bar
                  key={k}
                  dataKey={k}
                  name={name}
                  stackId="distribution"
                  fill={palette[c]}
                  isAnimationActive={false}
                />
              ))}
          </BarChart>
        </ResponsiveContainer>
      </div>
    </article>
  )
}
