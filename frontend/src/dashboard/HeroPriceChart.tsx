import { useId, useMemo, useState } from 'react'
import {
  Area,
  AreaChart,
  CartesianGrid,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { useData } from './client'
import { useDashboard } from './context'
import { change, cleanName, count, dateText, priceInr, tickerStyle, valid } from './format'
import type { Stock } from './types'
import type { Row } from './selectors'
import { Link } from './ui'
import { stockPath } from './context'

type Span = '3M' | '6M' | '1Y' | '3Y'
const SPAN_DAYS: Record<Span, number> = { '3M': 63, '6M': 126, '1Y': 252, '3Y': 756 }

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
function monthLabel(iso: string) {
  const d = new Date(iso + 'T00:00:00Z')
  return `${MONTHS[d.getUTCMonth()]} ${String(d.getUTCFullYear()).slice(-2)}`
}

export function HeroPriceChart({ row }: { row: Row }) {
  const { cohort } = useDashboard()
  const [span, setSpan] = useState<Span>('1Y')
  const [showFloor, setShowFloor] = useState(true)
  const gradId = useId().replace(/:/g, '')
  const req = useData<Stock>(`/stocks/${encodeURIComponent(row.symbol)}?cohort=${cohort}`)
  const rawPrices = req.value?.data.prices
  const activity = req.value?.data.price_activity

  const series = useMemo(() => {
    const slice = (rawPrices ?? []).slice(-SPAN_DAYS[span])
    return slice.map((p, idx) => {
      const lbl = monthLabel(p.date)
      const prevLbl = idx > 0 ? monthLabel(slice[idx - 1].date) : ''
      return {
        date: p.date,
        close: Number(p.close),
        tick: lbl !== prevLbl ? lbl : '',
      }
    })
  }, [rawPrices, span])

  const floorPrice =
    showFloor && valid(row.close) && valid(row.raw_return_floor) && !row.volatility_warning
      ? row.close * (1 + row.raw_return_floor)
      : null

  const spanRet =
    series.length > 1 && series[0].close > 0
      ? (series[series.length - 1].close - series[0].close) / series[0].close
      : row.ret_21d
  const spanUp = (spanRet ?? 0) >= 0
  const stroke = spanUp ? 'var(--positive)' : 'var(--danger)'

  return (
    <div className="bento-hero-chart">
      <div style={{ display: 'flex', flexWrap: 'wrap', justifyContent: 'space-between', gap: 12, marginBottom: 14 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 12 }}>
          <span className="bento-monogram" style={{ width: 40, height: 40, fontSize: 13, ...tickerStyle(row.symbol) }}>
            {row.symbol.slice(0, 2)}
          </span>
          <div>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              <Link href={stockPath(row.symbol)} style={{ fontSize: 17, fontWeight: 700, color: 'var(--text-primary)' }}>
                {row.name ? cleanName(row.name) : row.symbol}
              </Link>
              <span className="bento-pill neu">
                {row.symbol} · Rank #{row.rank} of 400
              </span>
            </div>
            <div style={{ fontSize: 12, color: 'var(--text-muted)', marginTop: 2 }}>
              Close: {dateText(row.date, true)} · 1-Month: {change(row.ret_21d) ?? '—'} · Expected swings{' '}
              {valid(row.daily_rms_return) ? `±${(row.daily_rms_return * 100).toFixed(2)}% per day` : '—'}
            </div>
          </div>
        </div>
        <div style={{ textAlign: 'right' }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8, justifyContent: 'flex-end' }}>
            <strong style={{ fontSize: 26, fontWeight: 700, letterSpacing: '-0.03em' }}>
              {priceInr(row.close)}
            </strong>
            {valid(spanRet) && (
              <span className={`bento-pill ${spanRet >= 0 ? 'pos' : 'neg'}`}>
                {change(spanRet)} ({span})
              </span>
            )}
          </div>
        </div>
      </div>

      <div style={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', justifyContent: 'space-between', gap: 10, marginBottom: 12 }}>
        <div className="bento-seg-pill" role="group" aria-label="Chart timeframe">
          {(['3M', '6M', '1Y', '3Y'] as Span[]).map((s) => (
            <button key={s} type="button" aria-pressed={span === s} onClick={() => setSpan(s)}>
              {s}
            </button>
          ))}
        </div>
        <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, fontSize: 12, color: 'var(--text-secondary)', cursor: 'pointer' }}>
          <input type="checkbox" checked={showFloor} onChange={(e) => setShowFloor(e.target.checked)} />
          <span>1-Month Bad-Case Floor {floorPrice ? `(${priceInr(floorPrice)})` : ''}</span>
        </label>
      </div>

      <div style={{ width: '100%', height: 270 }}>
        {series.length > 1 ? (
          <ResponsiveContainer width="100%" height="100%">
            <AreaChart data={series} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
              <defs>
                <linearGradient id={gradId} x1="0" y1="0" x2="0" y2="1">
                  <stop offset="0%" stopColor={stroke} stopOpacity={0.18} />
                  <stop offset="100%" stopColor={stroke} stopOpacity={0} />
                </linearGradient>
              </defs>
              <CartesianGrid vertical={false} stroke="var(--border-subtle)" strokeDasharray="3 4" />
              <XAxis
                dataKey="tick"
                axisLine={false}
                tickLine={false}
                minTickGap={52}
                tick={{ fontSize: 11, fill: 'var(--text-muted)' }}
              />
              <YAxis
                domain={['auto', 'auto']}
                axisLine={false}
                tickLine={false}
                width={62}
                tick={{ fontSize: 11, fill: 'var(--text-muted)' }}
                tickFormatter={(v) => `₹${Math.round(Number(v)).toLocaleString('en-IN')}`}
              />
              <Tooltip
                content={({ active, payload }) => {
                  if (!active || !payload?.length) return null
                  const pt = payload[0].payload as { date: string; close: number }
                  const bar = activity?.[pt.date]
                  return (
                    <div
                      style={{
                        background: '#111315',
                        color: '#ffffff',
                        borderRadius: 12,
                        padding: '10px 14px',
                        boxShadow: '0 10px 28px rgba(0,0,0,0.22)',
                        fontSize: 12,
                      }}
                    >
                      <div style={{ color: '#9ca3b2', marginBottom: 4 }}>{dateText(pt.date, true)}</div>
                      <strong style={{ fontSize: 14 }}>{priceInr(pt.close)}</strong>
                      {bar && (
                        <div style={{ color: '#d1d5db', marginTop: 4, fontSize: 11 }}>
                          O {priceInr(bar.open)} · H {priceInr(bar.high)} · L {priceInr(bar.low)}
                          {valid(bar.volume) ? ` · Vol ${count(bar.volume)}` : ''}
                        </div>
                      )}
                    </div>
                  )
                }}
              />
              {floorPrice !== null && (
                <ReferenceLine
                  y={floorPrice}
                  stroke="var(--danger)"
                  strokeDasharray="4 4"
                  label={{
                    value: `Floor ${priceInr(floorPrice)}`,
                    position: 'insideTopRight',
                    fill: 'var(--danger)',
                    fontSize: 11,
                  }}
                />
              )}
              <Area
                type="monotone"
                dataKey="close"
                stroke={stroke}
                strokeWidth={2}
                fill={`url(#${gradId})`}
                isAnimationActive={false}
              />
            </AreaChart>
          </ResponsiveContainer>
        ) : (
          <div style={{ height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center', color: 'var(--text-muted)', fontSize: 13 }}>
            Loading price history…
          </div>
        )}
      </div>
    </div>
  )
}
