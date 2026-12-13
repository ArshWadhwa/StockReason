import { StockActions, CompareTray } from './PersonalActions'
import { lazy, Suspense, useEffect, useState } from 'react'
import {
  Search,
  Menu,
  X,
  Moon,
  Sun,
  CodeXml,
  CalendarDays,
  ArrowUpRight,
  Home as HomeIcon,
  Bookmark,
  SlidersHorizontal,
  TrendingUp,
  GitCompareArrows,
  Award,
  BookOpen,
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
const Watchlist = lazy(() => import('./Watchlist')),
  Compare = lazy(() => import('./Compare')),
  Trends = lazy(() => import('./Trends'))
const sidebarSections = [
  {
    title: 'Workspace',
    items: [
      { to: '/', label: 'Home', icon: HomeIcon },
      { to: '/watchlist', label: 'My Stocks', icon: Bookmark, countKey: 'watch' as const },
      { to: '/stocks', label: 'Stocks', icon: SlidersHorizontal },
      { to: '/trends', label: 'Trends', icon: TrendingUp },
      { to: '/compare', label: 'Compare', icon: GitCompareArrows, countKey: 'compare' as const },
    ],
  },
  {
    title: 'Methodology',
    items: [
      { to: '/track-record', label: 'Track record', icon: Award },
      { to: '/how-it-works', label: 'How it works', icon: BookOpen },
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
  const [text, set] = useState(seed),
    [index, select] = useState(0)
  const key = text.trim().toLowerCase()
  const hits = request.value?.data
    .filter((r) => key && [r.symbol, r.name].some((v) => v?.toLowerCase().includes(key)))
    .sort((a, b) => Number(b.symbol.toLowerCase() === key) - Number(a.symbol.toLowerCase() === key))
    .slice(0, 8)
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
          placeholder={searchLabel}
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
      {!hits ? (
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
    </Modal>
  )
}
function Controls({ dark, toggle }: { dark: boolean; toggle: () => void }) {
  const dev = useDevMode()
  return (
    <>
      <button className="icon" onClick={toggle} aria-label={copy.switchColorTheme}>
        {dark ? <Sun /> : <Moon />}
      </button>
      {import.meta.env.VITE_SHOW_DEV_TOGGLE !== 'false' && (
        <button className="devSwitch" role="switch" aria-checked={dev.active} onClick={dev.toggle}>
          <CodeXml size={17} /> {copy.developer} <i />
        </button>
      )}
    </>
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
  return (
    <div className="date">
      <button aria-label={full} className={delay ? 'amber' : ''} popoverTarget="updated">
        <i
          className={date ? (delay ? 'freshDot delayedDot' : 'freshDot') : 'freshDot delayedDot'}
          aria-hidden="true"
        />
        <CalendarDays size={16} />
        <span>
          {delay ? 'Delayed · ' : ''}
          {dateText(date, true) ?? 'Checking'}
        </span>
        <span className="shortDate">
          {delay && copy.delayed}
          {dateText(date, true)?.split(' ').slice(1).join(' ') ?? copy.checkingDate}
        </span>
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
  const sidebarNav = (
    <nav aria-label="Workspace navigation" className="sidebar-nav">
      {sidebarSections.map((section) => (
        <div key={section.title} className="sidebar-section">
          <div className="sidebar-section-title">{section.title}</div>
          {section.items.map(({ to, label, icon: Icon, countKey }) => (
            <Link
              key={to}
              href={to}
              className="sidebar-link"
              aria-current={path === to || (stock && to === '/stocks') ? 'page' : undefined}
            >
              <Icon size={17} aria-hidden="true" />
              <span>{label}</span>
              {countKey && <b className="navcount">{countKey === 'watch' ? watch.length : compare.length}</b>}
            </Link>
          ))}
        </div>
      ))}
      <DevOnly>
        <div className="sidebar-section">
          <div className="sidebar-section-title">System</div>
          <Link
            href="/developer"
            className="sidebar-link"
            aria-current={path === '/developer' ? 'page' : undefined}
          >
            <CodeXml size={17} aria-hidden="true" />
            <span>{copy.developerTools}</span>
          </Link>
        </div>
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
        <header className="topbar">
          <div className="navInner">
            <div className="topbar-left">
              <button
                type="button"
                aria-label={copy.openMenu}
                aria-expanded={menu}
                className="menu icon sidebar-toggle"
                onClick={() => setMenu((v) => !v)}
              >
                <Menu size={20} />
              </button>
              <Link className="logo" href="/">
                <svg viewBox="0 0 32 32" aria-hidden="true">
                  <rect width="32" height="32" rx="8" fill="currentColor" />
                  <path
                    d="M8 23V15 M16 23V9 M24 23V18"
                    stroke="var(--on-brand)"
                    strokeWidth="3"
                    strokeLinecap="round"
                  />
                  <circle fill="var(--on-brand)" cx="24" cy="10" r="2.5" />
                </svg>
                {copy.stockreason}
              </Link>
            </div>
            <div className="topbar-utility">
              <div className="scope">
                <UniverseSwitch />
              </div>
              <button className="navbarSearch" aria-label={copy.searchStocksK} onClick={() => open('')}>
                <Search size={17} />
                <span>Search</span>
                <kbd aria-hidden="true">{copy.k}</kbd>
              </button>
              <DataDateChip meta={context.meta} date={context.asOf} />
              <div className="topbar-controls">{controls}</div>
            </div>
          </div>
        </header>
        <div className="app-shell">
          {menu && <div className="sidebar-backdrop" aria-hidden="true" onClick={() => setMenu(false)} />}
          <aside className={`app-sidebar${menu ? ' open' : ''}`} aria-label="Primary sidebar">
            <div className="sidebar-mobile-head">
              <span className="sidebar-mobile-title">{copy.stockreason}</span>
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
          </aside>
          <div className="app-main">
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
            <footer>
              <div className="line">
                <span>{disclaimer}</span>
                <Link href="/how-it-works">{copy.howItWorks}</Link>
                <Link href="/track-record">{copy.trackRecord}</Link>
              </div>
            </footer>
          </div>
        </div>
        {(['/', '/stocks', '/watchlist', '/trends'].includes(path) || stock) && <CompareTray />}
        {search !== null && <SearchCommand seed={search} close={() => open(null)} />}
      </Mode.Provider>
    </DashboardContext.Provider>
  )
}
