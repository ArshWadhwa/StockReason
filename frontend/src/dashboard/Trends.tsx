import { useState } from 'react'
import { Activity, ArrowUpRight, BarChart3, Gauge, PanelRightOpen } from 'lucide-react'
import { useRows } from './useRows'
import { useData } from './client'
import { useDashboard, stockPath } from './context'
import { cleanName, count, priceInr, tone, change, valid } from './format'
import { StockActions } from './PersonalActions'
import { QuickPeekDrawer } from './QuickPeekDrawer'
import type { Mover, Pulse } from './predictionTypes'
import { Link } from './ui'
import { State } from './shared'

export function MacroStrip({ pulse }: { pulse?: Pulse; date?: string }) {
  const m = pulse?.macro
  const { rows } = useRows()
  const vix = m?.india_vix_level
  const vixDelta = m?.india_vix_change_5d
  const vixRegime = !valid(vix) ? null : vix < 13 ? 'Calm' : vix > 20 ? 'Elevated' : 'Normal'
  const breadth = m?.market_breadth_pct_up
  const advPct = valid(breadth) ? Math.round(breadth * 100) : null
  const breadthRegime = !valid(breadth) ? null : breadth > 0.55 ? 'Broad' : breadth < 0.45 ? 'Weak' : 'Mixed'
  const breakoutCount = (rows ?? []).filter((r) => r.breakout_watch === true).length

  return (
    <section className="bento-kpi-grid" aria-label="Market pulse">
      <article className="bento-kpi-card hero-accent">
        <div className="bento-kpi-top">
          <span className="bento-kpi-icon" aria-hidden="true">
            <Activity size={17} />
          </span>
          <button
            type="button"
            className="bento-kpi-jump"
            aria-label="NIFTY 50 Volatility details"
            popoverTarget="nifty-vol-pop"
            style={{ background: 'transparent', cursor: 'pointer' }}
          >
            ⓘ
          </button>
          <span popover="auto" className="pop" id="nifty-vol-pop">
            NIFTY 50 20-session annualized volatility:{' '}
            <strong>{valid(m?.nifty50_vol_20d) ? (m.nifty50_vol_20d * 100).toFixed(2) + '%' : '—'}</strong>
          </span>
        </div>
        <div className="bento-kpi-mid">
          <span className="bento-kpi-value">
            {valid(m?.nifty_close)
              ? m.nifty_close.toLocaleString('en-IN', { minimumFractionDigits: 2, maximumFractionDigits: 2 })
              : '—'}
          </span>
        </div>
        <div className="bento-kpi-foot">
          <strong>NIFTY 50 Index · {change(m?.nifty50_ret_21d) ?? '—'} (1-Month)</strong>
          <span>
            {change(m?.nifty50_ret_1d) ?? '—'} 1-Day · {change(m?.nifty50_ret_5d) ?? '—'} 5-Day
          </span>
        </div>
      </article>

      <article className="bento-kpi-card">
        <div className="bento-kpi-top">
          <span className="bento-kpi-icon" aria-hidden="true">
            <Gauge size={17} />
          </span>
          {vixRegime && (
            <span className={`bento-pill ${vixRegime === 'Calm' ? 'pos' : vixRegime === 'Elevated' ? 'warn' : 'neu'}`}>
              {vixRegime}
            </span>
          )}
        </div>
        <div className="bento-kpi-mid">
          <span className="bento-kpi-value">{vix?.toFixed(2) ?? '—'}</span>
        </div>
        <div className="bento-kpi-foot">
          <strong style={{ color: 'var(--text-primary)' }}>India Volatility Index (VIX)</strong>
          <span>
            {valid(vixDelta)
              ? `${vixDelta >= 0 ? 'Up' : 'Down'} ${Math.abs(vixDelta).toFixed(2)} points over 5 days`
              : '5-Day change unavailable'}
          </span>
          {valid(vix) && (
            <div className="bento-seg-bar" aria-hidden="true" style={{ background: 'var(--bg-surface-subtle)' }}>
              <span style={{ width: `${Math.min(100, (vix / 40) * 100)}%`, background: 'var(--brand-indigo)' }} />
            </div>
          )}
        </div>
      </article>

      <article className="bento-kpi-card">
        <div className="bento-kpi-top">
          <span className="bento-kpi-icon" aria-hidden="true">
            <BarChart3 size={17} />
          </span>
          {breadthRegime && (
            <span className={`bento-pill ${breadthRegime === 'Broad' ? 'pos' : breadthRegime === 'Weak' ? 'neg' : 'neu'}`}>
              {breadthRegime}
            </span>
          )}
        </div>
        <div className="bento-kpi-mid">
          <span className="bento-kpi-value">{valid(breadth) ? (breadth * 100).toFixed(1) + '%' : '—'}</span>
        </div>
        <div className="bento-kpi-foot">
          <strong style={{ color: 'var(--text-primary)' }}>Market Breadth · Advancing</strong>
          <span>
            {advPct !== null ? `${advPct}% advancing · ${100 - advPct}% declining` : 'Share advancing'}
          </span>
          {advPct !== null && (
            <div className="bento-seg-bar" aria-hidden="true">
              <span style={{ flex: advPct, background: 'var(--positive)' }} />
              <span style={{ flex: 100 - advPct, background: 'var(--danger)' }} />
            </div>
          )}
        </div>
      </article>

      <article className="bento-kpi-card">
        <div className="bento-kpi-top">
          <span className="bento-kpi-icon" aria-hidden="true">
            <Activity size={17} />
          </span>
          <Link href="/stocks?preset=volume&view=Activity" className="bento-kpi-jump" aria-label="Open Delivery Breakout Watch">
            <ArrowUpRight size={16} />
          </Link>
        </div>
        <div className="bento-kpi-mid">
          <span className="bento-kpi-value">{count(breakoutCount)}</span>
          <span className="bento-pill warn">Flagged</span>
        </div>
        <div className="bento-kpi-foot">
          <strong style={{ color: 'var(--text-primary)' }}>Delivery Breakout Watch</strong>
          <span>High volume with low expected delivery</span>
        </div>
      </article>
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
    if (kind === 'rank_leaders') return `#${count(v)}`
    if (kind.startsWith('rank')) {
      const action = v >= 0 ? `▲${count(Math.abs(v))}` : `▼${count(Math.abs(v))}`
      const ret1m = valid(full?.ret_21d) ? ` · ${change(full!.ret_21d)}` : ''
      return valid(full?.rank) ? `${action} · #${count(full.rank)}${ret1m}` : `${action}${ret1m}`
    }
    if (kind === 'volume') {
      const del = valid(full?.settlement_delivery_probability)
        ? ` · ${(full.settlement_delivery_probability * 100).toFixed(1)}% del`
        : ''
      return `${v.toFixed(2)}× vol${del}`
    }
    if (kind.startsWith('gap')) return `${(v * 100).toFixed(2)}% prob`
    if (kind === 'heating' || kind === 'cooling') {
      if (valid(full?.vol_20d) && valid(full?.daily_rms_return))
        return `±${((full.vol_20d / Math.sqrt(252)) * 100).toFixed(2)}% → ±${(full.daily_rms_return * 100).toFixed(2)}%/d`
      return (v > 0 ? '+' : '−') + Math.abs(v * 100).toFixed(2) + ' pp/d'
    }
    return change(v)
  }
  return rows.length ? (
    <ul className="mover-list">
      {rows.map((r) => (
        <li key={r.symbol}>
          <span>
            <Link href={stockPath(r.symbol) + '?universe=' + cohort}>{r.symbol}</Link>{' '}
            {priceInr(rowMap.get(r.symbol)?.close)}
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
            {kind !== 'rank_leaders' && <i style={{ width: (100 * Math.abs(r.value)) / peak + '%' }} />}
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
                <PanelRightOpen size={16} />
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
  {
    title: 'Model Return Rankings',
    subtitle: 'Current return-rank leaders and changes over 21 trading sessions when comparable ranks are available.',
    tabs: { rank_leaders: 'Current Leaders', rank_up: 'Biggest Climbers', rank_down: 'Biggest Fallers' },
  },
  {
    title: 'Volatility Shift Radar',
    subtitle: 'Stocks where expected daily price swings are rising sharply above—or cooling below—the last 20 days.',
    tabs: { heating: 'Swings Heating Up', cooling: 'Swings Cooling Down' },
  },
  {
    title: 'Price Return Leaders & Laggards',
    subtitle: 'Stocks with the strongest gains or steepest declines over the past 1 month or 3 months.',
    tabs: {
      momentum_up: '1-Month Gainers',
      momentum_down: '1-Month Losers',
      momentum3_up: '3-Month Gainers',
      momentum3_down: '3-Month Losers',
    },
  },
  {
    title: 'Unusual Trading Volume',
    subtitle: 'Stocks trading far above their normal 20-day daily volume.',
    tabs: {
      volume: 'Volume Spikes',
    },
  },
]

function MoverCard({
  title,
  subtitle,
  tabs,
  pulse,
  onPeek,
}: {
  title: string
  subtitle: string
  tabs: Record<string, string | undefined>
  pulse: Pulse
  onPeek: (symbol: string) => void
}) {
  const visibleTabs = Object.entries(tabs).filter(([key]) =>
    (key !== 'rank_up' && key !== 'rank_down') || Boolean(pulse.movers[key]?.length),
  )
  const [requestedTab, setTab] = useState(visibleTabs[0]?.[0])
  const tab = visibleTabs.some(([key]) => key === requestedTab) ? requestedTab : visibleTabs[0]?.[0]
  if (!tab) return null
  return (
    <article className="bento-card" style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      <div>
        <h2 style={{ fontSize: 17, fontWeight: 600 }}>{title}</h2>
        <p style={{ margin: '4px 0 0', fontSize: 12.5, color: 'var(--text-secondary)' }}>{subtitle}</p>
      </div>
      <div style={{ display: 'flex', flexWrap: 'nowrap', gap: 4, overflowX: 'auto' }} className="bento-seg-pill">
        {visibleTabs.map(([k, v]) => (
          <button key={k} type="button" style={{ whiteSpace: 'nowrap' }} aria-pressed={k === tab} onClick={() => setTab(k)}>
            {v}
          </button>
        ))}
      </div>
      {tab.startsWith('gap') && (
        <p style={{ margin: 0, fontSize: 12 }}>
          <b className="shadow-tag">Shadow · Research</b> · Experimental gap probability model
        </p>
      )}
      <Movers rows={pulse.movers[tab] ?? []} kind={tab} onPeek={onPeek} />
      <div style={{ marginTop: 'auto', paddingTop: 6 }}>
        <Link
          href={tab === 'volume' ? '/stocks?preset=volume&view=Activity' : '/stocks'}
          style={{ fontSize: 12.5, fontWeight: 600 }}
        >
          View all in Screener →
        </Link>
      </div>
    </article>
  )
}

export default function Trends() {
  const { cohort } = useDashboard(),
    request = useData<Pulse>('/market-pulse?cohort=' + cohort),
    pulse = request.value?.data
  const [peek, setPeek] = useState<string | null>(null)
  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
      <div>
        <h1 style={{ fontSize: 26, letterSpacing: '-0.025em' }}>Market pulse and trends</h1>
        <p style={{ fontSize: 13, color: 'var(--text-secondary)', marginTop: 2 }}>
          End-of-day market context and notable movers across the selected stock list.
        </p>
      </div>
      {pulse ? (
        <>
          <MacroStrip pulse={pulse} date={request.value?.as_of} />
          <div className="quant-grid" style={{ gap: 20 }}>
            {cards.map((c) => (
              <MoverCard key={c.title} {...c} pulse={pulse} onPeek={setPeek} />
            ))}
          </div>
        </>
      ) : (
        <State request={request} />
      )}
      <QuickPeekDrawer symbol={peek} onClose={() => setPeek(null)} />
    </div>
  )
}
