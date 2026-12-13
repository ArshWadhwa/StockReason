import { useCallback, useEffect, useState } from 'react'
import { useRows } from './useRows'
import { usePersonal, seedWatch, setHolding, toggleWatch } from './personalStore'
import { saved, save } from './preferences'
import { StockActions } from './PersonalActions'
import { Sparkline, useSparklines } from './Sparkline'
import { useData } from './client'
import { fixed, money, priceInr, wholeInr, valid } from './format'
import { Link } from './ui'
import { stockPath } from './context'
import { State } from './shared'
import type { Prediction } from './predictionTypes'
import type { RiskProof } from './risk_first_data'
const starters = 'TCS RELIANCE HDFCBANK ICICIBANK INFY LT SBIN ITC'.split(' ')
const ONBOARDING_STARTERS = [
  'TCS',
  'RELIANCE',
  'HDFCBANK',
  'ICICIBANK',
  'INFY',
  'LT',
  'SBIN',
  'ITC',
  'TATAMOTORS',
  'BHARTIARTL',
]
export const ONBOARD_KEY = 'stockreason.onboarded.v1'
import { useDashboard } from './context'
import { swing as tier } from './selectors'
import { swings } from './copy'
import { change, total, cleanName, pct, signed, tone, dailyMove } from './format'
import { Columns } from './QuantCharts'
import { BarChart, Bar, CartesianGrid, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { setCompare } from './personalStore'

function BetaFetcher({
  symbol,
  onLoad,
}: {
  symbol: string
  onLoad: (symbol: string, beta: number | null) => void
}) {
  const res = useData<Prediction>('/stocks/' + encodeURIComponent(symbol) + '/predictions')
  const beta = res.value?.data.beta_60 ?? null
  useEffect(() => {
    if (res.value) onLoad(symbol, beta)
  }, [symbol, beta, res.value, onLoad])
  return null
}

function Picker({ action }: { action?: React.ReactNode }) {
  const [query, set] = useState('')
  const { watch } = usePersonal()
  const index = useData<{ symbol: string; name: string | null }[]>('/search-index')
  const term = query.trim().toLowerCase()
  const symbols = term
    ? (index.value?.data ?? [])
        .filter((r) => [r.symbol, r.name].some((n) => n?.toLowerCase().includes(term)))
        .sort((a, b) => Number(b.symbol.toLowerCase() === term) - Number(a.symbol.toLowerCase() === term))
        .map((r) => r.symbol)
    : watch.length < 5
      ? starters
      : []
  const hits = symbols.filter((s) => !watch.some((x) => x.symbol === s)).slice(0, 8)
  const add = (s: string) => {
    seedWatch([s])
    set('')
  }
  return (
    <div className="picker">
      <div className="line">
        <input
          type="search"
          aria-label="Add stock"
          placeholder="+ Add ticker or company"
          style={{ width: '260px' }}
          value={query}
          onChange={(e) => set(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && hits.length) add(hits[0])
            if (e.key === 'Escape') set('')
          }}
        />
        {action}
      </div>
      {(hits.length > 0 || (term && !hits.length)) && (
        <div className="chips">
          {hits.map((s) => (
            <button key={s} onClick={() => add(s)}>
              + {s}
            </button>
          ))}
          {term && !hits.length && <small>No new matches</small>}
        </div>
      )}
    </div>
  )
}
function Diversification() {
  const request = useData<RiskProof>('/risk-evidence')
  const groups = request.value?.data.portfolio.data.filter((x) =>
    /^random_equal_weight_(10|15|25)$/.test(x.group),
  )
  return (
    <article>
      <h2>Historical diversification</h2>
      <p>Mean absolute daily error · equal-weight groups</p>
      {groups ? (
        <Columns
          data={groups.map((r) => ({
            label: r.group.split('_').at(-1) + ' stocks',
            single: 100 * r.single_mae,
            group: 100 * r.model_mae,
          }))}
          label="Historical estimation error"
          format={(x) => `${x.toFixed(2)}%`}
          series={[
            { key: 'single', name: '1 stock' },
            { key: 'group', name: 'Group', color: '#059669' },
          ]}
          direct
        />
      ) : (
        <State request={request} />
      )}
      <small>Historical samples only. These results do not measure this list’s risk.</small>
    </article>
  )
}
export function OnboardingCard({ onDone }: { onDone: () => void }) {
  const [query, setQuery] = useState('')
  const { watch } = usePersonal()
  const { rows } = useRows()
  const watched = new Set(watch.map((x) => x.symbol))
  const term = query.trim().toLowerCase()
  const matches = term
    ? (rows ?? [])
        .filter((r) => [r.symbol, r.name].some((v) => v?.toLowerCase().includes(term)))
        .sort((a, b) => Number(b.symbol.toLowerCase() === term) - Number(a.symbol.toLowerCase() === term))
        .slice(0, 8)
    : []
  const finish = () => {
    save(ONBOARD_KEY, '1')
    onDone()
  }
  const addMatch = (symbol: string) => {
    if (!watched.has(symbol)) seedWatch([symbol])
    setQuery('')
  }
  return (
    <section className="onboarding-card snapshot" aria-label="Choose stocks to follow">
      <h2>Which stocks do you want to keep in mind?</h2>
      <p>
        Pick a few NSE stocks you follow or own. We&apos;ll track their daily swings, 1-month bad-case risk,
        and rank changes here.
      </p>
      <div className="picker" style={{ position: 'relative' }}>
        <input
          type="search"
          aria-label="Add ticker or company"
          placeholder="+ Add ticker or company"
          style={{ width: '100%', maxWidth: '340px' }}
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && matches.length) addMatch(matches[0].symbol)
            if (e.key === 'Escape') setQuery('')
          }}
        />
        {term && (
          <div
            role="listbox"
            aria-label="Matching stocks"
            style={{
              marginTop: 6,
              background: 'var(--surface)',
              border: '1px solid var(--border)',
              borderRadius: 8,
              padding: 6,
              display: 'flex',
              flexDirection: 'column',
              gap: 4,
              maxWidth: 340,
            }}
          >
            {matches.length ? (
              matches.map((r) => {
                const isAdded = watched.has(r.symbol)
                return (
                  <button
                    key={r.symbol}
                    type="button"
                    role="option"
                    aria-selected={isAdded}
                    onClick={() => addMatch(r.symbol)}
                    style={{
                      display: 'flex',
                      justifyContent: 'space-between',
                      alignItems: 'center',
                      textAlign: 'left',
                      gap: 8,
                    }}
                  >
                    <span>
                      <strong>{r.symbol}</strong>{' '}
                      <small>{cleanName(r.name ?? '')}</small>
                    </span>
                    <span>{isAdded ? '✓' : '+'}</span>
                  </button>
                )
              })
            ) : (
              <small style={{ padding: '4px 6px' }}>No matching stocks</small>
            )}
          </div>
        )}
      </div>
      <div className="chips" role="group" aria-label="Popular NSE stocks">
        {ONBOARDING_STARTERS.map((sym) => {
          const isAdded = watched.has(sym)
          return (
            <button
              key={sym}
              type="button"
              aria-pressed={isAdded}
              onClick={() => toggleWatch(sym)}
            >
              {isAdded ? '✓ ' : '+ '}
              {sym}
            </button>
          )
        })}
      </div>
      <div className="line" style={{ gap: 12, flexWrap: 'wrap' }}>
        <button type="button" onClick={finish}>
          Skip for now
        </button>
        {watch.length > 0 && (
          <button type="button" onClick={finish}>
            Show my risk overview →
          </button>
        )}
      </div>
    </section>
  )
}

export function WatchPreview() {
  return <Watchlist preview />
}
export default function Watchlist({ preview = false }: { preview?: boolean }) {
  const { watch, compare } = usePersonal()
  const sparklines = useSparklines(watch.map((h) => h.symbol), 21)
  const [onboarding, setOnboarding] = useState(() => watch.length === 0 && saved(ONBOARD_KEY) !== '1')
  const { cohort, navigate } = useDashboard()
  const active = useRows()
  const { rows, state, research } = useRows('full', Boolean(watch.length))
  const selected = new Map(active.rows?.map((r) => [r.symbol, r]))
  const match = new Map(rows?.map((r) => [r.symbol, r]))
  const [betas, setBetas] = useState<Record<string, number | null>>({})
  const onBeta = useCallback(
    (sym: string, beta: number | null) =>
      setBetas((prev) => (prev[sym] === beta ? prev : { ...prev, [sym]: beta })),
    [],
  )
  const positions = watch.map((holding) => {
    const r =
      selected.get(holding.symbol) ??
      (cohort === 'full' || !match.get(holding.symbol)?.liquid ? match.get(holding.symbol) : undefined)
    const scope = cohort === 'liquid' && r?.liquid ? 'Top 400' : 'All stocks'
    const amount =
      holding.quantity === null
        ? null
        : holding.mode === 'amount'
          ? holding.quantity
          : valid(r?.close)
            ? holding.quantity * r.close
            : null
    const shadow = research?.[holding.symbol]
    const warnings: { text: string; positive?: boolean }[] = []
    if (r?.volatility_warning) warnings.push({ text: 'Split warning' })
    if (!r?.volatility_warning && valid(r?.liquidity_probability) && r.liquidity_probability > 0.6)
      warnings.push({ text: 'High trading cost risk' })
    if (r?.breakout_watch) warnings.push({ text: 'High volume and low expected delivery' })
    if (!r?.volatility_warning && valid(r?.rank_change) && r.rank_change >= 25)
      warnings.push({ text: 'Rank moved up ' + r.rank_change + ' places in ' + scope, positive: true })
    if (
      (shadow?.gap_1d != null && shadow.gap_1d >= 0.5) ||
      (shadow?.gap_21d != null && shadow.gap_21d >= 0.5)
    )
      warnings.push({ text: 'Gap probability ≥50% · Shadow research' })
    const safe = r?.volatility_warning ? undefined : r
    const floor = safe?.raw_return_floor,
      move = safe?.daily_rms_return
    return {
      holding,
      r,
      amount,
      warnings,
      scope,
      safe,
      floor,
      move,
      daily: amount && valid(move) ? amount * move : null,
      loss: amount && valid(floor) ? amount * floor : null,
    }
  })
  const valued = positions.filter((x) => x.amount !== null)
  const sum = (key: 'daily_rms_return' | 'raw_return_floor') =>
    valued.reduce(
      (a, p) => {
        const value = p.r?.[key]
        return valid(value) && !p.r?.volatility_warning
          ? { n: a.n + 1, value: a.value + p.amount! * value }
          : a
      },
      { n: 0, value: 0 },
    )
  const swing = sum('daily_rms_return'),
    tail = sum('raw_return_floor')
  const value = valued.reduce((sum, p) => sum + p.amount!, 0)
  const ret1m = valued.reduce(
    (a, p) =>
      valid(p.safe?.ret_21d)
        ? { n: a.n + 1, w: a.w + p.amount!, v: a.v + p.amount! * p.safe!.ret_21d! }
        : a,
    { n: 0, w: 0, v: 0 },
  )
  const weightedRet1m = ret1m.w > 0 ? ret1m.v / ret1m.w : null
  const betaAcc = valued.reduce((a, p) => {
    const b = betas[p.holding.symbol]
    return valid(b) ? { n: a.n + 1, w: a.w + p.amount!, v: a.v + p.amount! * b } : a
  }, { n: 0, w: 0, v: 0 })
  const portfolioBeta = betaAcc.w > 0 ? betaAcc.v / betaAcc.w : null
  const rawRiskShares = positions.map((p) =>
    tail.value !== 0 && p.loss !== null ? Math.abs(p.loss) / Math.abs(tail.value) : null,
  )
  const riskSumTenths = 1000
  const validRiskIndices = rawRiskShares.flatMap((v, idx) => (v !== null ? [idx] : []))
  const riskTenths = rawRiskShares.map((v) => (v !== null ? Math.floor(v * 1000) : null))
  if (validRiskIndices.length > 0) {
    const used = validRiskIndices.reduce((s, idx) => s + (riskTenths[idx] ?? 0), 0)
    const rem = riskSumTenths - used
    if (rem > 0) {
      validRiskIndices
        .map((idx) => ({ idx, frac: rawRiskShares[idx]! * 1000 - (riskTenths[idx] ?? 0) }))
        .sort((a, b) => b.frac - a.frac)
        .slice(0, rem)
        .forEach(({ idx }) => {
          riskTenths[idx] = (riskTenths[idx] ?? 0) + 1
        })
    }
  }
  const attributed = positions.map((p, idx) => ({
    ...p,
    weight: value > 0 && p.amount !== null ? p.amount / value : null,
    riskShare: riskTenths[idx] !== null ? riskTenths[idx]! / 1000 : null,
  }))
  const pct1 = (v: number | null) => (valid(v) ? fixed(v * 100, 1) + '%' : '—')
  const floors = positions.flatMap((p) => (valid(p.floor) ? [p.floor * 100] : []))
  const alerts = positions.flatMap((p) =>
    p.warnings.map((w) => ({ text: p.holding.symbol + ' · ' + w.text, positive: w.positive })),
  )
  const chosen = watch.map((h) => h.symbol).filter((s) => compare.includes(s))
  const table = (
    <div className="structuredTable matrix">
      <table>
        <thead>
          <tr>
            {[
              'Stock',
              'Close',
              '1M',
              'Expected swings',
              'Bad case · 1M',
              'Cost risk',
              ...(preview
                ? ['Model rank', 'Bad-case ₹']
                : ['Rank', 'Delivery', 'Position', 'Weight', 'Risk share', 'Daily ₹', 'Bad case ₹']),
            ].map((k) => (
              <th key={k}>{k}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {attributed
            .slice(0, preview ? 5 : undefined)
            .map(({ holding: h, r, safe, scope, move, floor, amount, daily, loss, weight, riskShare }) => (
              <tr key={h.symbol}>
                <th>
                  <Link href={stockPath(h.symbol)}>{h.symbol}</Link>
                  {!preview && (
                    <>
                      <small>{cleanName(r?.name ?? '')}</small>
                      <StockActions compact symbol={h.symbol} />
                    </>
                  )}
                </th>
                <td>{money(r?.close) ?? '—'}</td>
                <td className={tone(safe?.ret_21d)}>{change(safe?.ret_21d) ?? '—'}</td>
                <td>{dailyMove(move) ?? '—'}</td>
                <td>{signed(floor)}</td>
                <td>{pct(safe?.liquidity_probability)}</td>
                {preview ? (
                  <>
                    <td>
                      {safe ? '#' + safe.rank : '—'}
                      <small>{scope}</small>
                    </td>
                    <td>{total(loss)}</td>
                  </>
                ) : (
                  <>
                    <td>
                      {safe ? '#' + safe.rank : '—'}
                      <small>{scope}</small>
                    </td>
                    <td>{pct(r?.settlement_delivery_probability)}</td>
                    <td>{total(amount)}</td>
                    <td>{pct1(weight)}</td>
                    <td>{pct1(riskShare)}</td>
                    <td>{daily ? '±' + total(daily) : '—'}</td>
                    <td>{total(loss)}</td>
                  </>
                )}
              </tr>
            ))}
        </tbody>
      </table>
    </div>
  )
  if (onboarding) return <OnboardingCard onDone={() => setOnboarding(false)} />
  return (
    <section className={preview ? 'snapshot' : 'watch'}>
      {preview ? (
        <>
          <div className="line">
            <h2>My Stocks · {watch.length}</h2>
            <Link href="/watchlist">Open My Stocks →</Link>
          </div>
          {!watch.length && <Picker />}
        </>
      ) : (
        <header>
          <div className="line">
            <h1>My Stocks</h1>
            <Picker
              action={
                <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                  <button
                    disabled={!watch.length || (!chosen.length && watch.length > 4)}
                    onClick={() => {
                      setCompare(chosen.length ? chosen : watch.map((x) => x.symbol))
                      navigate('/compare')
                    }}
                  >
                    Compare selected ({chosen.length}) →
                  </button>
                  {watch.length > 0 && (
                    <button
                      type="button"
                      onClick={() => {
                        const blob = new Blob([JSON.stringify(watch, null, 2)], { type: 'application/json' })
                        const url = URL.createObjectURL(blob)
                        const a = document.createElement('a')
                        a.href = url
                        a.download = 'stockreason-my-stocks.json'
                        a.click()
                        URL.revokeObjectURL(url)
                      }}
                    >
                      Export JSON
                    </button>
                  )}
                </div>
              }
            />
          </div>
          <small>
            Saved in this browser · Select up to four with the compare icons. Stocks outside Top 400 use All
            stocks ranks.
          </small>
        </header>
      )}
      {watch.length > 0 && (
        <>
          {watch.map((h) => (
            <BetaFetcher key={h.symbol} symbol={h.symbol} onLoad={onBeta} />
          ))}
          {!rows && <State request={state} />}
          <section className="bento-card-compact" aria-label="Portfolio summary">
            <div className="bento-tiles-3">
              <div className="bento-tile lime">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 11, fontWeight: 600 }}>
                  <span>Tracked Value</span>
                  <span className="bento-pill" style={{ background: '#111315', color: '#ffffff' }}>
                    {valued.length}/{watch.length} sized
                  </span>
                </div>
                <div className="bento-tile-val">{valued.length ? wholeInr(value) : '—'}</div>
                <div style={{ fontSize: 12, fontWeight: 600 }}>
                  1M Return: {change(weightedRet1m) ?? '—'}
                </div>
              </div>
              <div className="bento-tile charcoal">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 11, fontWeight: 600 }}>
                  <span>Weighted Daily Move</span>
                  <span className="bento-pill" style={{ background: '#ffffff', color: '#111315' }}>
                    Beta {valid(portfolioBeta) ? fixed(portfolioBeta) + '×' : '—'}
                  </span>
                </div>
                <div className="bento-tile-val">{swing.n ? '±' + wholeInr(swing.value) : '—'}</div>
                <div style={{ fontSize: 12, opacity: 0.85 }}>
                  {swing.n}/{valued.length} sized stocks covered
                </div>
              </div>
              <div className="bento-tile soft">
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 11, fontWeight: 600 }}>
                  <span>Unhedged Bad-Case</span>
                  <span className="bento-pill neg">21 sessions</span>
                </div>
                <div className="bento-tile-val" style={{ color: 'var(--danger)' }}>
                  {tail.n
                    ? (tail.value < 0 ? '−' : tail.value > 0 ? '+' : '') + wholeInr(Math.abs(tail.value))
                    : '—'}
                </div>
                <div style={{ fontSize: 12, color: 'var(--text-muted)' }}>
                  {tail.n}/{valued.length} sized stocks covered
                </div>
              </div>
            </div>
          </section>
          <small>
            Sum of individual estimates, before diversification. All bad cases are applied together. Losses
            can be larger.
          </small>
          <div className="flags">
            {alerts.slice(0, preview ? 3 : undefined).map((a) => (
              <span className={a.positive ? 'tag gain' : 'shadow-tag'} key={a.text}>
                {a.text}
              </span>
            ))}
          </div>
          {preview ? (
            table
          ) : (
            <>
              <section className="holdingCards">
                {attributed.map(
                  ({ holding: h, r, amount, safe, scope, daily, loss, floor, move, weight, riskShare }) => (
                    <article key={h.symbol}>
                      <div className="line">
                        <h3>
                          <Link href={stockPath(h.symbol)}>{h.symbol}</Link>
                        </h3>
                        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                          <Sparkline series={sparklines[h.symbol]} width={60} height={24} />
                          <StockActions compact symbol={h.symbol} />
                        </div>
                      </div>
                      <small>{cleanName(r?.name ?? '')}</small>
                      <div className="line">
                        <b>{priceInr(r?.close)}</b>
                        <b className={tone(safe?.ret_21d)}>1M {change(safe?.ret_21d) ?? '—'}</b>
                      </div>
                      <dl>
                        {Object.entries({
                          'Model rank': safe ? '#' + safe.rank + ' · ' + scope : 'Under review',
                          'Expected swings':
                            safe && tier(safe) !== null ? swings[tier(safe)!] + ' · ' + dailyMove(move) : '—',
                          'Bad case · 1M': signed(floor),
                          'Cost risk': pct(safe?.liquidity_probability),
                          'Delivery prob':
                            pct(r?.settlement_delivery_probability) + (r?.breakout_watch ? ' · Watch' : ''),
                          'Portfolio weight': pct1(weight),
                          'Risk contribution': pct1(riskShare),
                        }).map(([k, v]) => (
                          <div key={k}>
                            <dt>{k}</dt>
                            <dd>{v}</dd>
                          </div>
                        ))}
                      </dl>
                      <div className="sizer-input">
                        <select
                          aria-label={'Units for ' + h.symbol}
                          value={h.mode}
                          onChange={(e) => setHolding(h.symbol, e.target.value as typeof h.mode, null)}
                        >
                          <option value="amount">Amount (₹)</option>
                          <option value="shares">Shares</option>
                        </select>
                        <input
                          aria-label={'Position for ' + h.symbol}
                          type="number"
                          min="0"
                          step={h.mode === 'shares' ? '1' : '0.01'}
                          placeholder="Optional"
                          value={h.quantity ?? ''}
                          onChange={(e) =>
                            setHolding(h.symbol, h.mode, e.target.value ? Number(e.target.value) : null)
                          }
                        />
                      </div>
                      <small>Tracked position {total(amount)}</small>
                      <div className="impact line">
                        <b>{valid(daily) ? '±' + total(daily) + '/day' : '—'}</b>
                        <b className="loss">{valid(loss) ? total(loss) + ' bad case' : '—'}</b>
                      </div>
                    </article>
                  ),
                )}
              </section>
              <section className="quant-grid">
                <article>
                  <h2>Risk comparison</h2>
                  <p>One-month bad-case floor vs expected daily move</p>
                  <div
                    style={{
                      display: 'grid',
                      gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))',
                      gap: 14,
                    }}
                  >
                    <div className="quant-chart">
                      <small style={{ display: 'block', marginBottom: 4, fontWeight: 600 }}>
                        Bad-case 1M Floor (%)
                      </small>
                      <ResponsiveContainer width="100%" height={Math.max(200, watch.length * 44 + 48)}>
                        <BarChart
                          layout="vertical"
                          margin={{ top: 8, right: 16, left: 4, bottom: 4 }}
                          data={positions.map((p) => ({
                            symbol: p.holding.symbol,
                            floor: valid(p.floor) ? p.floor * 100 : null,
                          }))}
                        >
                          <CartesianGrid horizontal={false} stroke="var(--border)" />
                          <XAxis
                            type="number"
                            domain={[Math.floor(Math.min(...floors, -10) - 2), 0]}
                            tickFormatter={(n) => n + '%'}
                          />
                          <YAxis dataKey="symbol" type="category" width={82} interval={0} />
                          <ReferenceLine x={0} stroke="var(--chart-slate)" />
                          <Tooltip formatter={(v) => (typeof v === 'number' ? v.toFixed(2) + '%' : '—')} />
                          <Bar
                            dataKey="floor"
                            name="Bad-case 1M Floor (%)"
                            fill="#d97706"
                            isAnimationActive={false}
                          />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                    <div className="quant-chart">
                      <small style={{ display: 'block', marginBottom: 4, fontWeight: 600 }}>
                        Expected Daily Move (±%/day)
                      </small>
                      <ResponsiveContainer width="100%" height={Math.max(200, watch.length * 44 + 48)}>
                        <BarChart
                          layout="vertical"
                          margin={{ top: 8, right: 16, left: 4, bottom: 4 }}
                          data={positions.map((p) => ({
                            symbol: p.holding.symbol,
                            move: valid(p.move) ? p.move * 100 : null,
                          }))}
                        >
                          <CartesianGrid horizontal={false} stroke="var(--border)" />
                          <XAxis type="number" domain={[0, 'auto']} tickFormatter={(n) => '±' + n + '%'} />
                          <YAxis dataKey="symbol" type="category" width={82} interval={0} />
                          <Tooltip
                            formatter={(v) => (typeof v === 'number' ? '±' + v.toFixed(2) + '%' : '—')}
                          />
                          <Bar
                            dataKey="move"
                            name="Expected Daily Move (±%/day)"
                            fill="#4f46e5"
                            isAnimationActive={false}
                          />
                        </BarChart>
                      </ResponsiveContainer>
                    </div>
                  </div>
                </article>
                <Diversification />
              </section>
            </>
          )}
        </>
      )}
    </section>
  )
}
