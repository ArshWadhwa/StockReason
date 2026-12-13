import { useState } from 'react'
import { Eye } from 'lucide-react'
import { useRows } from './useRows'
import { useData } from './client'
import { useDashboard, stockPath } from './context'
import { cleanName, count, money, tone, dateText, change, valid } from './format'
import { StockActions } from './PersonalActions'
import { QuickPeekDrawer } from './QuickPeekDrawer'
import type { Mover, Pulse } from './predictionTypes'
import { Link } from './ui'
import { State } from './shared'
export function MacroStrip({ pulse, date }: { pulse?: Pulse; date?: string }) {
  const m = pulse?.macro
  const vix = m?.india_vix_level
  const vixDelta = m?.india_vix_change_5d
  const vixTone = !valid(vixDelta) || vixDelta === 0 ? '' : vixDelta < 0 ? 'gain' : 'amber'
  const vixRegime = !valid(vix) ? null : vix < 13 ? 'Calm' : vix > 20 ? 'Elevated' : 'Normal'
  const breadth = m?.market_breadth_pct_up
  const breadthRegime = !valid(breadth) ? null : breadth > 0.55 ? 'Broad' : breadth < 0.45 ? 'Weak' : 'Mixed'
  return (
    <section className="macro-strip" aria-label="Market pulse">
      <div>
        <small>NIFTY 50 · close</small>
        <strong>
          {valid(m?.nifty_close)
            ? m.nifty_close.toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
            : '—'}
        </strong>
        <small>
          1D <b className={tone(m?.nifty50_ret_1d)}>{change(m?.nifty50_ret_1d) ?? '—'}</b> · 5D{' '}
          <b className={tone(m?.nifty50_ret_5d)}>{change(m?.nifty50_ret_5d) ?? '—'}</b> · 21D{' '}
          <b className={tone(m?.nifty50_ret_21d)}>{change(m?.nifty50_ret_21d) ?? '—'}</b>
        </small>
        <small>
          NIFTY 50 20-session annualized volatility{' '}
          {valid(m?.nifty50_vol_20d) ? (m.nifty50_vol_20d * 100).toFixed(2) + '%' : '—'}
        </small>
      </div>
      <div>
        <small>
          India VIX{' '}
          {vixRegime && (
            <span
              className={
                'macro-regime' + (vixRegime === 'Calm' ? ' gain' : vixRegime === 'Elevated' ? ' amber' : '')
              }
            >
              {vixRegime}
            </span>
          )}
        </small>
        <strong>{vix?.toFixed(2) ?? '—'}</strong>
        <small className={vixTone}>5D change {vixDelta?.toFixed(2) ?? '—'} pts</small>
      </div>
      <div>
        <small>
          Market breadth{' '}
          {breadthRegime && (
            <span
              className={
                'macro-regime' +
                (breadthRegime === 'Broad' ? ' gain' : breadthRegime === 'Weak' ? ' loss' : '')
              }
            >
              {breadthRegime}
            </span>
          )}
        </small>
        <strong className={tone((breadth ?? 0.5) - 0.5)}>
          {valid(breadth) ? (breadth * 100).toFixed(1) + '%' : '—'}
        </strong>
        <small>Share advancing</small>
      </div>
      <div>
        <small>Verified market close</small>
        <strong>{dateText(date, true) ?? '—'}</strong>
        {location.pathname === '/trends' ? (
          <small>End of day · NSE</small>
        ) : (
          <Link href="/trends">Open market trends →</Link>
        )}
      </div>
    </section>
  )
}
export function Movers({
  rows,
  kind,
  onPeek,
}: {
  rows: Mover[]
  kind: string
  onPeek?: (symbol: string) => void
}) {
  const { cohort } = useDashboard()
  const rowMap = new Map(useRows().rows?.map((r) => [r.symbol, r]))
  const peak = Math.max(0.000001, ...rows.map((r) => Math.abs(r.value)))
  const fmt = (r: Mover) => {
    const v = r.value
    const full = rowMap.get(r.symbol)
    if (kind.startsWith('rank')) {
      const delta = (v > 0 ? '+' : '') + v.toLocaleString('en-IN')
      return valid(full?.rank) ? delta + ' → #' + count(full.rank) : delta + ' places'
    }
    if (kind === 'volume') return v.toFixed(2) + '×'
    if (kind.startsWith('gap')) return (v * 100).toFixed(2) + '%'
    if (kind === 'heating' || kind === 'cooling') {
      if (valid(full?.vol_20d) && valid(full?.daily_rms_return))
        return `±${((full.vol_20d / Math.sqrt(252)) * 100).toFixed(2)}% → ±${(full.daily_rms_return * 100).toFixed(2)}%/d`
      return (v > 0 ? '+' : '') + (v * 100).toFixed(2) + ' pp/day'
    }
    return change(v)
  }
  return rows.length ? (
    <ul className="mover-list">
      {rows.map((r) => (
        <li key={r.symbol}>
          <span>
            <Link href={stockPath(r.symbol) + '?universe=' + cohort}>{r.symbol}</Link>{' '}
            {money(rowMap.get(r.symbol)?.close)}
            <small title={r.name ?? undefined}>{cleanName(r.name ?? '')}</small>
          </span>
          <b
            style={{ whiteSpace: 'nowrap' }}
            className={
              'spark ' +
              (kind.startsWith('gap') || kind === 'heating'
                ? 'amber'
                : kind === 'cooling'
                  ? 'gain'
                  : tone(r.value))
            }
          >
            {fmt(r)}
            <i style={{ width: (100 * Math.abs(r.value)) / peak + '%' }} />
          </b>
          <span className="stock-actions">
            <StockActions compact symbol={r.symbol} />
            {onPeek && (
              <button
                type="button"
                className="icon"
                aria-label={'Quick peek ' + r.symbol}
                title="Quick peek"
                onClick={() => onPeek(r.symbol)}
              >
                <Eye size={17} />
              </button>
            )}
          </span>
        </li>
      ))}
    </ul>
  ) : (
    <p>No eligible observations.</p>
  )
}
const cards = [
  { title: 'Model rank movement', tabs: { rank_up: 'Climbers', rank_down: 'Fallers' } },
  { title: 'Expected vs recent daily swings', tabs: { heating: 'Heating up', cooling: 'Cooling down' } },
  {
    title: 'Observed return momentum',
    tabs: {
      momentum_up: '1M higher',
      momentum_down: '1M lower',
      momentum3_up: '3M higher',
      momentum3_down: '3M lower',
    },
  },
  {
    title: 'Trading activity and gap research',
    tabs: { volume: 'High volume', gap_1d: 'Gap 1D', gap_21d: 'Gap 21D' },
  },
]
function MoverCard({
  title,
  tabs,
  pulse,
  onPeek,
}: {
  title: string
  tabs: Record<string, string | undefined>
  pulse: Pulse
  onPeek: (symbol: string) => void
}) {
  const [tab, setTab] = useState(Object.keys(tabs)[0])
  return (
    <article>
      <h2>{title}</h2>
      <div className="switch">
        {Object.entries(tabs).map(([k, v]) => (
          <button key={k} aria-pressed={k === tab} onClick={() => setTab(k)}>
            {v}
          </button>
        ))}
      </div>
      {tab.startsWith('gap') && (
        <p>
          <b className="shadow-tag">Shadow · Research</b> · Saved probability
        </p>
      )}
      <Movers rows={pulse.movers[tab] ?? []} kind={tab} onPeek={onPeek} />
    </article>
  )
}
export default function Trends() {
  const { cohort } = useDashboard(),
    request = useData<Pulse>('/market-pulse?cohort=' + cohort),
    pulse = request.value?.data
  const [peek, setPeek] = useState<string | null>(null)
  return (
    <>
      <div className="line">
        <h1>Market pulse and trends</h1>
      </div>
      <p>End-of-day market context and changes across the selected stock list.</p>
      {pulse ? (
        <>
          <MacroStrip pulse={pulse} date={request.value?.as_of} />
          <div className="quant-grid">
            {cards.map((c) => (
              <MoverCard key={c.title} {...c} pulse={pulse} onPeek={setPeek} />
            ))}
          </div>
        </>
      ) : (
        <State request={request} />
      )}
      <QuickPeekDrawer symbol={peek} onClose={() => setPeek(null)} />
    </>
  )
}
