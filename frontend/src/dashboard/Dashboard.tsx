import { StockActions, CompareTray } from './PersonalActions'
import { lazy, Suspense, useEffect, useState } from 'react'
import {
  Search,
  Menu,
  X,
  Moon,
  Sun,
  CodeXml,
  ArrowUpRight,
  Home as HomeIcon,
  Bookmark,
  SlidersHorizontal,
  TrendingUp,
  GitCompareArrows,
  Award,
  BookOpen,
  Bell,
  CalendarDays,
  Eye,
  EyeOff,
  AlertTriangle,
} from 'lucide-react'
import { DashboardContext, stockPath } from './context'
import { Link, Boundary } from './ui'
import { useData, usePolling } from './client'
import { cleanName, count, dateText, indiaTime, money } from './format'
import { usePersonal } from './personalStore'
import { Modal, State, UniverseSwitch } from './shared'
import { Mode, useDevMode, saved, save } from './preferences'
import { DevOnly } from './mode'
import { copy, disclaimer, searchLabel, groups } from './copy'
import { devSetting, devKey } from './constants'
import type { Meta, Cohort, RankRow } from './types'
import '@fontsource/ibm-plex-sans/latin-400.css'
import '@fontsource/ibm-plex-sans/latin-500.css'
import '@fontsource/ibm-plex-sans/latin-600.css'
import './dashboard.css'
import './bento.css'
import type { Pulse } from './predictionTypes'
import { useRows } from './useRows'
import { change, wholeInr, fixed, valid } from './format'
const Watchlist = lazy(() => import('./Watchlist')),
  Compare = lazy(() => import('./Compare')),
  Trends = lazy(() => import('./Trends'))
const sidebarSections = [
  {
    title: 'Workspace',
    items: [
      { to: '/', label: 'Overview', icon: HomeIcon },
      { to: '/watchlist', label: 'My Stocks', icon: Bookmark, countKey: 'watch' as const },
      { to: '/stocks', label: 'Stocks Screener', icon: SlidersHorizontal },
      { to: '/trends', label: 'Market Trends', icon: TrendingUp },
      { to: '/compare', label: 'Compare', icon: GitCompareArrows, countKey: 'compare' as const },
    ],
  },
  {
    title: 'Research & Trust',
    items: [
      { to: '/track-record', label: 'Track Record', icon: Award },
      { to: '/how-it-works', label: 'How It Works', icon: BookOpen },
    ],
  },
]
const screenerSubLinks = [
  { view: 'Summary', label: 'Summary' },
  { view: 'Risk', label: 'Risk' },
  { view: 'Price & rank', label: 'Price & rank' },
  { view: 'Activity', label: 'Activity' },
  { view: 'Scatter Map', label: 'Scatter Map' },
  { view: 'Experimental', label: 'Experimental' },
]
const productLinks: Record<string, string> = Object.fromEntries(
  sidebarSections.flatMap((s) => s.items.map((item) => [item.to, item.label])),
)
const Home = lazy(() => import('./Overview')),
  Stocks = lazy(() => import('./Rankings')),
  Stock = lazy(() => import('./Stock')),
  Proof = lazy(() => import('./Track')),
  How = lazy(() => import('./How')),
  Developer = lazy(() => import('./Developer'))
const aliases: Record<string, string> = {
  '/risk': '/stocks',
  '/baskets': '/stocks',
  '/rankings': '/stocks',
  '/evidence': '/track-record',
  '/methodology': '/how-it-works',
}
function address() {
  const url = new URL(location.href),
    q = url.searchParams
  if (aliases[url.pathname]) {
    if (url.pathname === '/risk' && !q.has('view')) q.set('view', 'Risk')
    if (q.has('quintiles')) q.set('group', q.get('quintiles')!)
    if (q.get('gate') === 'top') q.set('preset', 'calmer')
    const old: Record<string, string> = {
      symbol: 'company',
      name: 'company',
      volatility_rank: 'volatility_percentile',
      liquidity_risk: 'liquidity_probability',
      downside_floor: 'raw_return_floor',
      percentile: 'rank',
    }
    if (q.get('sort') === 'percentile') q.set('order', q.get('order') === 'desc' ? 'asc' : 'desc')
    if (old[q.get('sort')!]) q.set('sort', old[q.get('sort')!])
    for (const key of ['hide', 'gate', 'quintiles']) q.delete(key)
    url.pathname = aliases[url.pathname]
  }
  if (q.has('dev')) {
    save(devKey, String(devSetting(url.search, saved(devKey))))
    q.delete('dev')
  }
  if (!q.has('universe')) q.set('universe', saved('stockreason-cohort') === 'full' ? 'full' : 'liquid')
  history.replaceState(history.state, '', url)
  return url
}
type Identity = Pick<RankRow, 'symbol' | 'name' | 'liquid' | 'close' | 'quintile'> & {
  instrument: string | null
  has_warning: boolean
}
function SearchCommand({ close, seed }: { close: () => void; seed: string }) {
  const request = useData<Identity[]>('/search-index')
  const { watch } = usePersonal()
  const [text, set] = useState(seed),
    [index, select] = useState(0)
  const key = text.trim().toLowerCase()
  const all = request.value?.data ?? []
  const bySymbol = new Map(all.map((r) => [r.symbol, r]))
  const watchItems = watch.map((h) => bySymbol.get(h.symbol)).filter((r): r is Identity => Boolean(r))
  const popularItems = all.filter((r) => r.liquid && !watch.some((h) => h.symbol === r.symbol)).slice(0, 6)
  const hits = key
    ? all
        .filter((r) => [r.symbol, r.name].some((v) => v?.toLowerCase().includes(key)))
        .sort((a, b) => Number(b.symbol.toLowerCase() === key) - Number(a.symbol.toLowerCase() === key))
        .slice(0, 8)
    : watchItems.length > 0
      ? watchItems.slice(0, 6)
      : popularItems
  return (
    <Modal title={copy.searchStocks} close={close} kind="command">
      <div className="finder">
        <Search />
        <input
          autoFocus
          role="combobox"
          aria-controls="results"
          aria-expanded={!!hits?.length}
          aria-label={searchLabel}
          aria-activedescendant={hits?.length ? 'hit' + index : undefined}
          value={text}
          placeholder="Search ticker or company name..."
          onChange={(e) => {
            set(e.target.value)
            select(0)
          }}
          onKeyDown={(e) => {
            if (!hits?.length) return
            if (e.key === 'Enter') document.getElementById('hit' + index)?.click()
            if (['ArrowDown', 'ArrowUp'].includes(e.key)) {
              e.preventDefault()
              const n = (index + (e.key === 'ArrowDown' ? 1 : -1) + hits.length) % hits.length
              select(n)
              document.getElementById('hit' + n)?.scrollIntoView({ block: 'nearest' })
            }
          }}
        />
      </div>
      {!key && hits.length > 0 && (
        <div style={{ fontSize: 11, fontWeight: 700, textTransform: 'uppercase', letterSpacing: '0.06em', color: 'var(--text-muted)', padding: '8px 4px 4px' }}>
          {watchItems.length > 0 ? 'Your Watchlist' : 'Popular NSE Stocks'}
        </div>
      )}
      <div id="results" role="listbox" aria-label={copy.searchResults}>
        {hits?.map((r, i) => {
          return (
            <div key={r.symbol} className="search-hit-row" role="presentation">
              <Link
                id={'hit' + i}
                role="option"
                aria-selected={index === i}
                href={stockPath(r.symbol)}
                onClick={close}
                className="hit"
              >
                <span>
                  <b>{r.symbol}</b> {r.liquid && <small>{copy.top400}</small>}
                  <small title={r.name ?? undefined}>{r.name && cleanName(r.name)}</small>
                </span>
                <small>
                  {money(r.close) ?? '—'} · {r.has_warning ? 'Under review' : groups[r.quintile - 1]}
                </small>
                <ArrowUpRight size={17} />
              </Link>
              <StockActions compact symbol={r.symbol} />
            </div>
          )
        })}
      </div>
      {!request.value ? (
        <State request={request} />
      ) : (
        key &&
        !hits.length && (
          <p>
            {copy.noNSEStockMatches}
            {text}
            {copy.checkTheSpellingOrTryTheSymbol}
          </p>
        )
      )}
      <div
        style={{
          marginTop: 12,
          paddingTop: 10,
          borderTop: '1px solid var(--border-subtle)',
          display: 'flex',
          justifyContent: 'space-between',
          fontSize: 11.5,
          color: 'var(--text-muted)',
        }}
      >
        <span>↑ ↓ Navigate · ↵ Open Stock</span>
        <span>Esc Close</span>
      </div>
    </Modal>
  )
}
function Controls({ dark, toggle }: { dark: boolean; toggle: () => void }) {
  const dev = useDevMode()
  return (
    <>
      <button className="bento-circle-btn" onClick={toggle} aria-label={copy.switchColorTheme}>
        {dark ? <Sun size={17} /> : <Moon size={17} />}
      </button>
      {import.meta.env.VITE_SHOW_DEV_TOGGLE !== 'false' && (
        <button className="bento-dev-pill" role="switch" aria-checked={dev.active} onClick={dev.toggle}>
          <CodeXml size={15} /> <span>{copy.developer}</span>
        </button>
      )}
    </>
  )
}
function SidebarHeroCard({ cohort }: { cohort: Cohort }) {
  const { watch } = usePersonal()
  const { rows } = useRows(cohort)
  const pulse = useData<Pulse>('/market-pulse?cohort=' + cohort)
  const [masked, setMasked] = useState(false)
  const rowMap = new Map((rows ?? []).map((r) => [r.symbol, r]))
  let totalValue = 0
  let weightedRet = 0
  let totalBadCase = 0
  for (const h of watch) {
    const r = rowMap.get(h.symbol)
    if (!r || h.quantity == null) continue
    const val = h.mode === 'amount' ? h.quantity : valid(r.close) ? h.quantity * r.close : 0
    if (val > 0) {
      totalValue += val
      if (valid(r.ret_21d)) weightedRet += val * r.ret_21d
      if (valid(r.raw_return_floor) && !r.volatility_warning) {
        totalBadCase += val * r.raw_return_floor
      }
    }
  }
  const hasPortfolio = totalValue > 0
  const ret1M = hasPortfolio ? weightedRet / totalValue : pulse.value?.data.macro.nifty50_ret_21d ?? null
  const pillCls = ret1M === null ? 'neu' : ret1M >= 0 ? 'pos' : 'neg'
  const macro = pulse.value?.data.macro
  const vix = macro?.india_vix_level
  const vixRegime = vix == null ? '—' : vix < 14 ? 'Calm' : vix <= 20 ? 'Normal' : 'Elevated'
  return (
    <div className="bento-sidebar-hero">
      <svg className="bento-sidebar-hero-waves" viewBox="0 0 120 120" aria-hidden="true">
        <circle cx="95" cy="25" r="24" fill="none" stroke="white" strokeWidth="1.5" />
        <circle cx="95" cy="25" r="44" fill="none" stroke="white" strokeWidth="1.5" />
        <circle cx="95" cy="25" r="64" fill="none" stroke="white" strokeWidth="1.5" />
      </svg>
      <div className="bento-sidebar-hero-top">
        <span>{hasPortfolio ? 'My Tracked Value' : 'NIFTY 50 · Close'}</span>
        {ret1M !== null && (
          <span className={`bento-hero-pill ${pillCls}`}>
            {hasPortfolio ? '' : '21D '}
            {change(ret1M)} {ret1M >= 0 ? '↑' : '↓'}
          </span>
        )}
      </div>
      <div className="bento-sidebar-hero-val" style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
        <Link href={hasPortfolio ? '/watchlist' : '/trends'} style={{ color: '#ffffff', textDecoration: 'none' }}>
          {masked
            ? '₹ ••••••'
            : hasPortfolio
              ? wholeInr(totalValue)
              : macro?.nifty_close != null
                ? fixed(macro.nifty_close, 2)
                : '—'}
        </Link>
        {hasPortfolio && (
          <button
            type="button"
            aria-label={masked ? 'Show tracked value' : 'Mask tracked value'}
            onClick={() => setMasked((v) => !v)}
            style={{
              background: 'rgba(255,255,255,0.1)',
              border: 'none',
              borderRadius: 9999,
              width: 26,
              height: 26,
              minHeight: 26,
              color: '#d1d5db',
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
              cursor: 'pointer',
              padding: 0,
            }}
          >
            {masked ? <EyeOff size={13} /> : <Eye size={13} />}
          </button>
        )}
      </div>
      <div className="bento-sidebar-hero-foot">
        {hasPortfolio ? (
          <>
            <span>Bad-case 1M</span>
            <strong style={{ color: '#fca5a5' }}>
              {masked ? '—' : totalBadCase < 0 ? '−' + wholeInr(Math.abs(totalBadCase)) : '—'}
            </strong>
          </>
        ) : (
          <>
            <span>India VIX</span>
            <strong>
              {vix != null ? fixed(vix, 2) : '—'} · {vixRegime}
            </strong>
          </>
        )}
      </div>
    </div>
  )
}
function TopMacroPulse({ cohort }: { cohort: Cohort }) {
  const pulse = useData<Pulse>('/market-pulse?cohort=' + cohort)
  const m = pulse.value?.data.macro
  if (!m) return null
  const vix = m.india_vix_level
  const vixLabel = vix == null ? '—' : vix < 14 ? 'Calm' : vix <= 20 ? 'Normal' : 'Elevated'
  return (
    <Link href="/trends" className="bento-top-macro">
      <span>
        NIFTY 50 <strong style={{ color: 'var(--text-primary)' }}>{m.nifty_close != null ? count(Math.round(m.nifty_close)) : '—'}</strong>{' '}
        <span style={{ color: (m.nifty50_ret_1d ?? 0) >= 0 ? 'var(--positive)' : 'var(--danger)', fontWeight: 600 }}>
          {change(m.nifty50_ret_1d) ?? ''}
        </span>
      </span>
      <span style={{ opacity: 0.35 }}>|</span>
      <span>
        VIX <strong style={{ color: 'var(--text-primary)' }}>{vix != null ? fixed(vix, 2) : '—'}</strong> {vixLabel}
      </span>
      <span style={{ opacity: 0.35 }}>|</span>
      <span>
        Breadth{' '}
        <strong style={{ color: (m.market_breadth_pct_up ?? 0) >= 0.5 ? 'var(--positive)' : 'var(--danger)' }}>
          {m.market_breadth_pct_up != null ? (m.market_breadth_pct_up * 100).toFixed(1) + '%' : '—'}
        </strong>
      </span>
    </Link>
  )
}
function AuditWarningsLink({ cohort }: { cohort: Cohort }) {
  const { rows } = useRows(cohort)
  const warningCount = (rows ?? []).filter(
    (r) => Boolean(r.volatility_warning) || Boolean(r.missing_lookback),
  ).length
  return (
    <Link href={`/stocks?universe=${cohort}&preset=missing&view=Risk`} className="bento-nav-link">
      <AlertTriangle size={17} aria-hidden="true" />
      <span>Audit &amp; Warnings</span>
      {warningCount > 0 && (
        <b className="bento-nav-count" style={{ background: 'var(--danger)', color: '#ffffff' }}>
          {warningCount}
        </b>
      )}
    </Link>
  )
}
function AlertsBell({ cohort }: { cohort: Cohort }) {
  const { rows } = useRows(cohort)
  const { watch } = usePersonal()
  const [read, setRead] = useState(false)
  const watchSet = new Set(watch.map((h) => h.symbol))
  const actionable = (rows ?? []).filter(
    (r) => r.volatility_warning || (watchSet.has(r.symbol) && r.breakout_watch),
  )
  const alertCount = read ? 0 : actionable.length
  return (
    <div className="bento-bell-wrap">
      <button type="button" className="bento-circle-btn" popoverTarget="alerts-pop" aria-label="Market and watchlist alerts">
        <Bell size={17} />
      </button>
      {alertCount > 0 && <span className="bento-bell-badge">{alertCount > 9 ? '9+' : alertCount}</span>}
      <div id="alerts-pop" popover="auto" className="pop" style={{ minWidth: 290 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
          <strong>Watchlist &amp; Audit Alerts ({count(actionable.length)})</strong>
          {actionable.length > 0 && !read && (
            <button
              type="button"
              onClick={() => setRead(true)}
              style={{
                border: 'none',
                background: 'transparent',
                color: 'var(--brand-indigo)',
                fontSize: 11.5,
                fontWeight: 600,
                cursor: 'pointer',
                minHeight: 0,
                padding: 0,
              }}
            >
              Mark all read
            </button>
          )}
        </div>
        <p style={{ fontSize: 12, marginTop: 4 }}>
          Split-boundary reviews and breakout flags on your watched stocks.
        </p>
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginTop: 10, maxHeight: 220, overflowY: 'auto' }}>
          {actionable.length ? (
            actionable.slice(0, 6).map((r) => (
              <Link key={r.symbol} href={stockPath(r.symbol)} style={{ display: 'flex', justifyContent: 'space-between', fontSize: 12.5 }}>
                <strong>{r.symbol}</strong>
                <span style={{ color: r.volatility_warning ? 'var(--warning)' : 'var(--text-secondary)' }}>
                  {r.volatility_warning ? 'Split review' : 'Breakout watch'}
                </span>
              </Link>
            ))
          ) : (
            <span style={{ fontSize: 12, color: 'var(--text-muted)' }}>No active alerts on your watchlist.</span>
          )}
        </div>
      </div>
    </div>
  )
}
function DataDateChip({ meta, date }: { meta?: Meta; date?: string }) {
  const status = meta?.refresh,
    delay =
      (status?.sessions_behind ?? 0) > 0 ||
      (!!status && status.status !== 'fresh') ||
      !!(date && status?.last_completed_session && status.last_completed_session > date)
  const full = date
    ? delay
      ? copy.updateDelayedShowing + dateText(date, true)
      : copy.data + dateText(date, true) + copy.closeSuffix
    : copy.checkingDate
  const behind = status?.sessions_behind ?? 0
  return (
    <div className="bento-fresh-card" style={{ borderRadius: 18, padding: 14 }}>
      <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
        <span
          style={{
            width: 32,
            height: 32,
            borderRadius: 9999,
            background: delay ? 'var(--warning-bg)' : 'var(--bg-surface)',
            border: '1px solid var(--border-subtle)',
            color: delay ? 'var(--warning)' : '#64748b',
            display: 'inline-flex',
            alignItems: 'center',
            justifyContent: 'center',
            flexShrink: 0,
          }}
        >
          <CalendarDays size={16} />
        </span>
        <div style={{ minWidth: 0 }}>
          <div className="bento-fresh-head">
            <span>{delay ? 'Delayed Market Close' : 'Latest Market Close'}</span>
          </div>
          <div className="bento-fresh-sub" style={{ marginTop: 1 }}>
            {dateText(date) ?? 'Checking'} · {behind === 0 ? 'Up to date' : `${count(behind)} behind`}
          </div>
        </div>
      </div>
      <button
        type="button"
        aria-label={full}
        popoverTarget="updated"
        style={{
          marginTop: 10,
          width: '100%',
          height: 34,
          minHeight: 34,
          borderRadius: 9999,
          border: 'none',
          background: 'var(--bg-obsidian)',
          color: '#ffffff',
          fontSize: 12,
          fontWeight: 600,
          display: 'inline-flex',
          alignItems: 'center',
          justifyContent: 'center',
          cursor: 'pointer',
        }}
      >
        Daily Market Summary
      </button>
      <div id="updated" popover="auto" className="pop">
        <strong>{dateText(date)}</strong>
        <p>{copy.updatedAfterMarketCloseThisIsNot}</p>
        <dl>
          <div>
            <dt>Last completed session</dt>
            <dd>{dateText(status?.last_completed_session) ?? '—'}</dd>
          </div>
          <div>
            <dt>Last verified refresh</dt>
            <dd>{indiaTime(status?.last_successful_refresh)}</dd>
          </div>
          <div>
            <dt>Sessions behind</dt>
            <dd>{count(status?.sessions_behind)}</dd>
          </div>
        </dl>
        <Link href="/how-it-works#updates">How updates work →</Link>
      </div>
    </div>
  )
}
export default function Dashboard() {
  const [url, setUrl] = useState(address),
    [menu, setMenu] = useState(false),
    [search, open] = useState<string | null>(null)
  const [active, setActive] = useState(() => devSetting(location.search, saved(devKey)))
  const [theme, setTheme] = useState(() => saved('stockreason-theme'))
  const [system, setSystem] = useState(() => matchMedia('(prefers-color-scheme:dark)').matches)
  const dark = theme ? theme === 'dark' : system
  const path = url.pathname,
    stock = path.startsWith('/stocks/'),
    meta = useData<Meta>('/meta')
  usePolling()
  const cohort: Cohort =
    (url.searchParams.get('universe') || saved('stockreason-cohort')) === 'full' ? 'full' : 'liquid'
  const toggle = () => {
    const v = dark ? 'light' : 'dark'
    setTheme(v)
    save('stockreason-theme', v)
  }
  const controls = <Controls dark={dark} toggle={toggle} />
  const { watch, compare } = usePersonal()
  const activeView = url.searchParams.get('view') || 'Summary'
  const sidebarNav = (
    <nav aria-label="Workspace navigation" className="bento-nav">
      {sidebarSections.map((section, sIdx) => (
        <div key={section.title}>
          {sIdx > 0 && <div className="bento-nav-divider" />}
          <div className="bento-nav-section-label">{section.title}</div>
          {section.items.map(({ to, label, icon: Icon, countKey }) => {
            const isCurrent = path === to || (stock && to === '/stocks')
            return (
              <div key={to}>
                <Link
                  href={to}
                  className="bento-nav-link"
                  aria-current={isCurrent ? 'page' : undefined}
                >
                  <Icon size={17} aria-hidden="true" />
                  <span>{label}</span>
                  {countKey && (
                    <b className="bento-nav-count">
                      {countKey === 'watch' ? watch.length : compare.length}
                    </b>
                  )}
                </Link>
                {to === '/stocks' && path === '/stocks' && (
                  <div className="bento-nav-sub">
                    {screenerSubLinks.map((sub) => (
                      <Link
                        key={sub.view}
                        href={`/stocks?universe=${cohort}&view=${sub.view}`}
                        className={activeView === sub.view ? 'active' : undefined}
                      >
                        {sub.label}
                      </Link>
                    ))}
                  </div>
                )}
              </div>
            )
          })}
        </div>
      ))}
      <AuditWarningsLink cohort={cohort} />
      <DevOnly>
        <div className="bento-nav-divider" />
        <Link
          href="/developer"
          className="bento-nav-link"
          aria-current={path === '/developer' ? 'page' : undefined}
        >
          <CodeXml size={17} aria-hidden="true" />
          <span>{copy.developerTools}</span>
        </Link>
      </DevOnly>
    </nav>
  )
  const navigate = (to: string) => {
    const next = new URL(to, location.href)
    history.replaceState({ ...history.state, y: scrollY }, '', location.href)
    history.pushState({ fromList: path === '/stocks' }, '', next)
    setUrl(address())
    setMenu(false)
    open(null)
    if (next.pathname !== path || next.hash) {
      window.scrollTo(0, 0)
      requestAnimationFrame(() => document.getElementById('main')?.focus({ preventScroll: true }))
    }
  }
  useEffect(() => {
    history.scrollRestoration = 'manual'
    const scheme = matchMedia('(prefers-color-scheme:dark)')
    const change = () => setSystem(scheme.matches)
    const pop = () => {
      setUrl(address())
      open(null)
      setMenu(false)
    }
    const keys = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setMenu(false)
      if (
        ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') ||
        (e.key === '/' && !/INPUT|TEXTAREA|SELECT/.test((e.target as Element).tagName))
      ) {
        e.preventDefault()
        open('')
      }
    }
    scheme.addEventListener('change', change)
    window.addEventListener('popstate', pop)
    window.addEventListener('keydown', keys)
    return () => {
      scheme.removeEventListener('change', change)
      window.removeEventListener('popstate', pop)
      window.removeEventListener('keydown', keys)
    }
  }, [])
  useEffect(() => {
    save('stockreason-cohort', cohort)
    document.title =
      ((productLinks as Record<string, string>)[path] || (stock ? path.split('/')[2] : 'Developer')) +
      ' | StockReason'
    const y = history.state?.y ?? 0
    if (!url.hash && !y) return
    const restore = () => {
      if (url.hash) document.getElementById(url.hash.slice(1))?.scrollIntoView()
      else window.scrollTo(0, y)
    }
    const observer = new ResizeObserver(restore)
    observer.observe(document.body)
    restore()
    const stop = () => observer.disconnect(),
      timer = setTimeout(stop, 2500)
    return () => {
      clearTimeout(timer)
      stop()
    }
  }, [url, cohort, stock, path])
  useEffect(() => {
    document.documentElement.dataset.theme = dark ? 'dark' : 'light'
  }, [dark])
  let symbol = ''
  try {
    symbol = decodeURIComponent(path.split('/')[2] || '').toUpperCase()
  } catch {
    /* invalid URL */
  }
  const context = {
    cohort,
    meta: meta.value?.data,
    asOf: meta.value?.as_of,
    navigate,
    notify: () => {},
    search: (s = '') => open(s),
  }
  return (
    <DashboardContext.Provider value={context}>
      <Mode.Provider
        value={{
          active,
          toggle: () => {
            save(devKey, String(!active))
            setActive(!active)
          },
        }}
      >
        <a href="#main" className="skip">
          {copy.skipToContent}
        </a>
        <div className="bento-shell">
          {menu && <div className="sidebar-backdrop" aria-hidden="true" onClick={() => setMenu(false)} />}
          <aside className={`bento-sidebar${menu ? ' open' : ''}`} aria-label="Primary sidebar">
            <div className="bento-brand">
              <Link className="bento-brand-link" href="/">
                <span className="bento-brand-mark" aria-hidden="true">
                  <svg width="18" height="18" viewBox="0 0 32 32">
                    <path
                      d="M8 23V15 M16 23V9 M24 23V18"
                      stroke="#d9f93d"
                      strokeWidth="3.2"
                      strokeLinecap="round"
                    />
                    <circle fill="#6888ff" cx="24" cy="10" r="2.6" />
                  </svg>
                </span>
                <span>{copy.stockreason}</span>
                <span className="bento-pill neu" style={{ fontSize: 10, padding: '2px 7px' }}>
                  BETA
                </span>
              </Link>
              <button
                type="button"
                className="icon sidebar-close"
                aria-label="Close navigation"
                onClick={() => setMenu(false)}
              >
                <X size={18} />
              </button>
            </div>
            <SidebarHeroCard cohort={cohort} />
            {sidebarNav}
            <DataDateChip meta={context.meta} date={context.asOf} />
          </aside>
          <div className="bento-main-col">
            <header className="bento-topbar">
              <div className="bento-topbar-left">
                <button
                  type="button"
                  aria-label={copy.openMenu}
                  aria-expanded={menu}
                  className="bento-menu-btn"
                  onClick={() => setMenu((v) => !v)}
                >
                  <Menu size={19} />
                </button>
                <button className="bento-search-pill" aria-label={copy.searchStocksK} onClick={() => open('')}>
                  <Search size={16} />
                  <span>Search NSE stocks...</span>
                  <kbd aria-hidden="true">⌘K</kbd>
                </button>
              </div>
              <TopMacroPulse cohort={cohort} />
              <div className="bento-topbar-right">
                <UniverseSwitch />
                <AlertsBell cohort={cohort} />
                {controls}
              </div>
            </header>
            <div className="bento-main-content">
              <DevOnly>
                <div className="banner">
                  <span>
                    {path === '/developer' ? (
                      'Developer mode active'
                    ) : (
                      <Link href="/developer">Developer mode active · Open Developer workspace →</Link>
                    )}
                  </span>
                </div>
              </DevOnly>
              <main id="main" tabIndex={-1}>
                <Boundary key={path}>
                  <Suspense fallback={<State request={meta.value ? { retry: meta.retry } : meta} />}>
                    {meta.error && <State request={meta} />}
                    {path === '/' ? (
                      <Home />
                    ) : path === '/stocks' ? (
                      <Stocks />
                    ) : path === '/track-record' ? (
                      <Proof />
                    ) : path === '/how-it-works' ? (
                      <How />
                    ) : path === '/watchlist' ? (
                      <Watchlist />
                    ) : path === '/compare' ? (
                      <Compare />
                    ) : path === '/trends' ? (
                      <Trends />
                    ) : stock ? (
                      <Stock symbol={symbol} />
                    ) : path === '/developer' ? (
                      <Developer />
                    ) : (
                      <h1>{copy.pageUnavailable}</h1>
                    )}
                  </Suspense>
                </Boundary>
              </main>
              <footer
                style={{
                  marginTop: 24,
                  padding: '14px 20px',
                  borderRadius: 18,
                  background: 'var(--bg-surface)',
                  border: '1px solid var(--border-subtle)',
                  fontSize: 12,
                  color: 'var(--text-muted)',
                  display: 'flex',
                  flexWrap: 'wrap',
                  justifyContent: 'space-between',
                  gap: 10,
                }}
              >
                <span>
                  Accepted Session: {dateText(context.asOf, true) ?? '—'} · Risk Receipt Verified · End-of-day NSE research
                </span>
                <span>{disclaimer}</span>
              </footer>
            </div>
          </div>
        </div>
        {(['/', '/stocks', '/watchlist', '/trends'].includes(path) || stock) && <CompareTray />}
        {search !== null && <SearchCommand seed={search} close={() => open(null)} />}
      </Mode.Provider>
    </DashboardContext.Provider>
  )
}
