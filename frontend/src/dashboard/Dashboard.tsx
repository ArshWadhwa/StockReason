import { setCompare, toggleCompare, usePersonal } from './personalStore'
import { usePortfolioExposure } from './portfolioExposure'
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
  Cpu,
  PanelLeftClose,
  PanelLeftOpen,
} from 'lucide-react'
import { DashboardContext, stockPath } from './context'
import { Link, Boundary } from './ui'
import { useData, usePolling } from './client'
import { cleanName, count, dateText, indiaTime, money } from './format'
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
import { StockActions } from './PersonalActions'
import { useRows } from './useRows'
import { change, wholeInr } from './format'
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
    title: 'Research & Intelligence',
    items: [
      { to: '/#risk-engines', label: 'Risk Intelligence', icon: Cpu },
      { to: '/track-record', label: 'Track Record', icon: Award },
      { to: '/how-it-works', label: 'How It Works', icon: BookOpen },
    ],
  },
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
  return (
    <button className="bento-circle-btn" onClick={toggle} aria-label={copy.switchColorTheme}>
      {dark ? <Sun size={17} /> : <Moon size={17} />}
    </button>
  )
}
function SidebarPortfolioCard({ collapsed }: { collapsed: boolean }) {
  const exposure = usePortfolioExposure()
  const [masked, setMasked] = useState(false)

  if (collapsed) {
    return (
      <Link
        href="/watchlist"
        className="sr-sidebar-exposure-mini"
        title={
          exposure.totalValue > 0
            ? `Tracked Value: ${wholeInr(exposure.totalValue)} (${exposure.sizedCount}/${exposure.watchCount} sized)`
            : 'My Stocks & Position Sizing'
        }
      >
        <Bookmark size={16} />
      </Link>
    )
  }

  const hasSized = exposure.totalValue > 0
  const ret21d = exposure.weightedRet21d
  const retCls = ret21d === null ? 'neu' : ret21d >= 0 ? 'pos' : 'neg'
  const coverageIncomplete = exposure.watchCount > 0 && exposure.sizedCount < exposure.watchCount

  return (
    <section className="sr-sidebar-exposure" aria-label="Personal tracked value">
      <div className="sr-sidebar-exposure-top">
        <span>Tracked Value</span>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          {hasSized && ret21d !== null && (
            <span className={`sr-exposure-ret ${retCls}`} title="Weighted 21-session trailing return">
              21D {change(ret21d)}
            </span>
          )}
          {hasSized && (
            <button
              type="button"
              className="sr-exposure-eye"
              aria-label={masked ? 'Show tracked value' : 'Hide tracked value'}
              onClick={() => setMasked((v) => !v)}
            >
              {masked ? <EyeOff size={13} /> : <Eye size={13} />}
            </button>
          )}
        </div>
      </div>

      {hasSized ? (
        <>
          <Link href="/watchlist" className="sr-sidebar-exposure-val">
            {masked ? '₹ ••••••' : wholeInr(exposure.totalValue)}
          </Link>
          <div className="sr-sidebar-exposure-meta">
            <div>
              <span>21-session downside</span>
              <strong style={{ color: 'var(--danger)' }}>
                {masked
                  ? '—'
                  : exposure.simultaneousDownsideAmount !== null && exposure.simultaneousDownsideAmount < 0
                    ? '−' + wholeInr(Math.abs(exposure.simultaneousDownsideAmount))
                    : '—'}
              </strong>
            </div>
            <div>
              <span>Positions</span>
              <strong>
                {coverageIncomplete
                  ? `${count(exposure.sizedCount)} of ${count(exposure.watchCount)} sized`
                  : `${count(exposure.sizedCount)} sized`}
              </strong>
            </div>
          </div>
          {exposure.missingCoverageCount > 0 && (
            <div className="sr-sidebar-exposure-note">
              {count(exposure.missingCoverageCount)} sized position missing risk estimate
            </div>
          )}
        </>
      ) : (
        <div className="sr-sidebar-exposure-empty">
          <span>
            {exposure.watchCount > 0
              ? `${count(exposure.watchCount)} watched · size positions to track exposure`
              : 'Watch & size stocks to monitor exposure'}
          </span>
          <Link href="/watchlist">Set positions →</Link>
        </div>
      )}
    </section>
  )
}

function HeaderCompareControl() {
  const { compare } = usePersonal()
  if (!compare.length) return null
  const isFull = compare.length >= 4
  return (
    <div className="sr-compare-header-wrap">
      <button
        type="button"
        className="sr-compare-pill"
        popoverTarget="compare-header-pop"
        aria-label={isFull ? 'Compare 4 of 4 stocks (full) — click to manage' : `Compare ${compare.length} of 4 stocks`}
        title={isFull ? '4/4 full — click to manage or remove a stock' : `Compare ${compare.length}/4`}
      >
        <GitCompareArrows size={15} />
        <span>{isFull ? 'Compare 4/4 (full)' : `Compare ${compare.length}/4`}</span>
      </button>
      <div id="compare-header-pop" popover="auto" className="pop" style={{ minWidth: 260 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 8 }}>
          <strong>Pinned for Compare ({compare.length}/4)</strong>
          <button
            type="button"
            onClick={() => setCompare([])}
            style={{
              border: 'none',
              background: 'transparent',
              color: 'var(--text-secondary)',
              fontSize: 11.5,
              fontWeight: 600,
              cursor: 'pointer',
              minHeight: 0,
              padding: 0,
            }}
          >
            Clear all
          </button>
        </div>
        {isFull && (
          <p style={{ margin: '6px 0 0', fontSize: 11.5, color: 'var(--text-secondary)' }}>
            4/4 limit reached — remove a stock below to add or swap another.
          </p>
        )}
        <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginTop: 10 }}>
          {compare.map((sym) => (
            <div
              key={sym}
              style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontSize: 13 }}
            >
              <Link href={stockPath(sym)} style={{ fontWeight: 600 }}>
                {sym}
              </Link>
              <button
                type="button"
                aria-label={`Remove ${sym} from comparison`}
                onClick={() => toggleCompare(sym)}
                style={{
                  border: 'none',
                  background: 'transparent',
                  color: 'var(--text-muted)',
                  cursor: 'pointer',
                  padding: 2,
                  minHeight: 0,
                }}
              >
                <X size={14} />
              </button>
            </div>
          ))}
        </div>
        <Link
          href="/compare"
          style={{
            marginTop: 12,
            display: 'inline-flex',
            alignItems: 'center',
            justifyContent: 'center',
            width: '100%',
            height: 34,
            borderRadius: 9999,
            background: 'var(--bg-obsidian)',
            color: '#ffffff',
            fontSize: 12.5,
            fontWeight: 600,
          }}
        >
          Open Side-by-Side Compare →
        </Link>
      </div>
    </div>
  )
}

function AuditWarningsLink({ cohort }: { cohort: Cohort }) {
  const { rows } = useRows(cohort)
  const warningCount = (rows ?? []).filter(
    (r) => Boolean(r.volatility_warning) || Boolean(r.missing_lookback),
  ).length
  return (
    <Link
      href={`/stocks?universe=${cohort}&preset=missing&view=Risk`}
      className="bento-nav-link"
      title="Audit & Warnings"
    >
      <span className="bento-nav-icon">
        <AlertTriangle size={16} aria-hidden="true" />
      </span>
      <span className="bento-nav-label">Audit &amp; Warnings</span>
      {warningCount > 0 && <b className="bento-nav-count warn">{warningCount}</b>}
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
function DataDateChip({ meta, date, collapsed }: { meta?: Meta; date?: string; collapsed?: boolean }) {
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
    <div className={`bento-fresh-card${collapsed ? ' collapsed' : ''}`}>
      <button
        type="button"
        className="sr-fresh-trigger"
        aria-label={full}
        popoverTarget="updated"
        title={`${delay ? 'Delayed' : 'Verified'} · ${dateText(date) ?? 'Checking'}`}
      >
        <span className={`sr-fresh-icon${delay ? ' delayed' : ''}`} aria-hidden="true">
          <CalendarDays size={15} />
        </span>
        {!collapsed && (
          <span className="sr-fresh-copy">
            <strong>{dateText(date) ?? 'Checking'}</strong>
            <small>{delay ? `${count(behind)} behind` : 'Verified close · Summary'}</small>
          </span>
        )}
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
    [collapsed, setCollapsed] = useState(() => saved('stockreason-sidebar-collapsed') === '1'),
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
  const dev = useDevMode()
  const toggleSidebar = () => {
    const next = !collapsed
    setCollapsed(next)
    save('stockreason-sidebar-collapsed', next ? '1' : '0')
  }
  const sidebarNav = (
    <nav aria-label="Workspace navigation" className="bento-nav">
      {sidebarSections.map((section, sIdx) => (
        <div key={section.title} className="bento-nav-group">
          {sIdx > 0 && <div className="bento-nav-divider" />}
          {!collapsed && <div className="bento-nav-section-label">{section.title}</div>}
          {section.items.map(({ to, label, icon: Icon, countKey }) => {
            const isHashItem = to.includes('#')
            const [itemPath, itemHash] = to.split('#')
            const isCurrent = isHashItem
              ? path === (itemPath || '/') && url.hash === '#' + itemHash
              : to === '/'
                ? path === '/' && url.hash !== '#risk-engines'
                : path === to || (stock && to === '/stocks')
            return (
              <Link
                key={to}
                href={to}
                className="bento-nav-link"
                aria-current={isCurrent ? 'page' : undefined}
                title={collapsed ? label : undefined}
              >
                <span className="bento-nav-icon">
                  <Icon size={16} aria-hidden="true" />
                </span>
                <span className="bento-nav-label">{label}</span>
                {countKey && (
                  <b className="bento-nav-count">
                    {countKey === 'watch' ? watch.length : compare.length}
                  </b>
                )}
              </Link>
            )
          })}
        </div>
      ))}
      <div className="bento-nav-group">
        <div className="bento-nav-divider" />
        {!collapsed && <div className="bento-nav-section-label">System &amp; Tools</div>}
        <AuditWarningsLink cohort={cohort} />
        {import.meta.env.VITE_SHOW_DEV_TOGGLE !== 'false' && (
          <button
            type="button"
            className="bento-nav-link"
            role="switch"
            aria-checked={dev.active}
            onClick={dev.toggle}
            title="Show API source links and raw inspection panels"
            style={{ width: '100%', border: 'none', background: 'transparent', cursor: 'pointer' }}
          >
            <span className="bento-nav-icon">
              <CodeXml size={16} aria-hidden="true" />
            </span>
            <span className="bento-nav-label">Developer mode</span>
            <b className="bento-nav-count">{dev.active ? 'On' : 'Off'}</b>
          </button>
        )}
        <DevOnly>
          <Link
            href="/developer"
            className="bento-nav-link"
            aria-current={path === '/developer' ? 'page' : undefined}
            title={collapsed ? copy.developerTools : undefined}
          >
            <span className="bento-nav-icon">
              <CodeXml size={16} aria-hidden="true" />
            </span>
            <span className="bento-nav-label">{copy.developerTools}</span>
          </Link>
        </DevOnly>
      </div>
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
  const isMac = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform || navigator.userAgent)
  const searchShortcut = isMac ? '⌘K' : 'Ctrl+K'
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
        <div className={`bento-shell${collapsed ? ' collapsed' : ''}`}>
          {menu && <div className="sidebar-backdrop" aria-hidden="true" onClick={() => setMenu(false)} />}
          <aside className={`bento-sidebar${menu ? ' open' : ''}${collapsed ? ' collapsed' : ''}`} aria-label="Primary sidebar">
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
                    <circle fill="#6b8eff" cx="24" cy="10" r="2.6" />
                  </svg>
                </span>
                {!collapsed && (
                  <>
                    <span>{copy.stockreason}</span>
                    <span className="sr-beta-tag">Beta</span>
                  </>
                )}
              </Link>
              <button
                type="button"
                className="sr-collapse-btn"
                aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
                onClick={toggleSidebar}
                title={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
              >
                {collapsed ? <PanelLeftOpen size={16} /> : <PanelLeftClose size={16} />}
              </button>
              <button
                type="button"
                className="icon sidebar-close"
                aria-label="Close navigation"
                onClick={() => setMenu(false)}
              >
                <X size={18} />
              </button>
            </div>
            {sidebarNav}
            <SidebarPortfolioCard collapsed={collapsed} />
            <DataDateChip meta={context.meta} date={context.asOf} collapsed={collapsed} />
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
                  <kbd aria-hidden="true">{searchShortcut}</kbd>
                </button>
              </div>
              <div className="bento-topbar-right">
                {collapsed && (
                  <button
                    type="button"
                    className="sr-header-status"
                    popoverTarget="updated"
                    title={`Snapshot: ${dateText(context.asOf) ?? 'Checking'}`}
                    style={{ border: 'none', cursor: 'pointer', minHeight: 34 }}
                  >
                    <i aria-hidden="true" />
                    <span>{dateText(context.asOf) ?? 'Checking'}</span>
                  </button>
                )}
                <UniverseSwitch />
                <HeaderCompareControl />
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
        {search !== null && <SearchCommand seed={search} close={() => open(null)} />}
      </Mode.Provider>
    </DashboardContext.Provider>
  )
}
