import {lazy, Suspense, useEffect, useMemo, useRef, useState} from 'react'
import {Activity, ArrowUpRight, BarChart3, BookOpen, ChartNoAxesColumnIncreasing, ChevronRight, LayoutGrid, Menu, Moon, Search, Sun, X} from 'lucide-react'
import {useData} from './client'
import {cohortName, count, day} from './format'
import {Boundary, Empty, Link, Loading} from './ui'
import {DashboardContext, stockPath} from './context'
import type {Cohort, Meta, Rankings} from './types'
import './dashboard.css'

const Overview=lazy(()=>import('./Overview'))
const RankingPage=lazy(()=>import('./Rankings'))
const StockPage=lazy(()=>import('./Stock'))
const EvidencePage=lazy(()=>import('./Evidence'))
const RiskPage=lazy(()=>import('./Risk'))
const LimitsPage=lazy(()=>import('./Limits'))
const tabs=[
  {path:'/',name:'Overview',icon:LayoutGrid},
  {path:'/rankings',name:'Rankings',icon:ChartNoAxesColumnIncreasing},
  {path:'/evidence',name:'Evidence',icon:BarChart3},
  {path:'/risk',name:'Risk',icon:Activity},
  {path:'/methodology',name:'Methodology & Limits',icon:BookOpen},
]
const disclaimer='Research preview. Not investment advice.'

function GlobalSearch({close}:{close:()=>void}) {
  const ref=useRef<HTMLDialogElement>(null)
  const input=useRef<HTMLInputElement>(null)
  const ranking=useData<Rankings>('/rankings?cohort=full')
  const [query,setQuery]=useState('')
  const hits=useMemo(()=>{
    const needle=query.trim().toLowerCase()
    return (ranking.value?.data.rows ?? []).filter(r=>!needle || r.symbol.toLowerCase().includes(needle) || r.name?.toLowerCase().includes(needle)).slice(0,10)
  },[ranking.value,query])
  useEffect(()=>{
    ref.current?.showModal()
    input.current?.focus()
  },[])
  return <dialog className="sr-search-dialog" ref={ref} onCancel={close} onClick={event=>{if(event.target===event.currentTarget)close()}} aria-label="Search stocks">
    <div className="sr-dialog-content">
      <div className="sr-search-field"><Search size={18}/><input ref={input} value={query} onChange={e=>setQuery(e.target.value)} placeholder="Search by symbol or company" aria-label="Search by symbol or company"
        onKeyDown={event=>{if(event.key==='ArrowDown') {event.preventDefault(); ref.current?.querySelector<HTMLAnchorElement>('a')?.focus()}}}/><button onClick={close} aria-label="Close search"><X size={17}/></button></div>
      {ranking.error ? <p className="sr-helper">{ranking.error}</p> : !ranking.value ? <Loading/> : hits.length ? <ul>
        {hits.map(r=><li key={r.symbol}><Link href={stockPath(r.symbol)} onClick={close}><b>{r.symbol}</b><span>{r.name}</span><ArrowUpRight size={14}/></Link></li>)}
      </ul> : <Empty title="No matching stock"/>}
    </div>
  </dialog>
}

function initialCohort():Cohort {
  const requested=new URLSearchParams(location.search).get('universe')
  return requested==='liquid'||requested==='full' ? requested : localStorage.getItem('stockreason-cohort')==='liquid'?'liquid':'full'
}
function Route({path}:{path:string}) {
  switch(path) {
    case '/':return <Overview/>
    case '/rankings':return <RankingPage/>
    case '/evidence':return <EvidencePage/>
    case '/risk':return <RiskPage/>
    case '/methodology':return <LimitsPage/>
    default:
      if(path.startsWith('/stocks/')) {
        let symbol:string
        try {symbol=decodeURIComponent(path.split('/')[2])} catch {return <Empty title="Unknown stock"/>}
        return <StockPage symbol={symbol}/>
      }
      return <Empty title="Page unavailable"><Link href="/">Return to overview</Link></Empty>
  }
}
function refreshTime(value: string | null | undefined) {
  if (!value) return 'Unavailable'
  return new Intl.DateTimeFormat('en-IN',{day:'2-digit',month:'short',year:'numeric',hour:'2-digit',minute:'2-digit',
    timeZone:'Asia/Kolkata',timeZoneName:'short'}).format(new Date(value))
}
function Freshness({meta,asOf,error}:{meta?:Meta;asOf?:string;error?:string}) {
  const source=meta?.sources[0]
  const refresh=meta?.refresh
  const status=error ? 'unavailable' : refresh?.status ?? source?.status
  const attempt=refresh?.attempts[0]
  return <details className="sr-status">
    <summary className={'sr-status-chip '+(status ?? 'unavailable')} aria-label="Saved-data status"><i/>{status ?? (error?'Unavailable':'Checking')}</summary>
    <div className="sr-popover sr-status-panel">
      <b>Saved-data freshness</b><small>Rankings as of {day(asOf)}</small>
      {meta ? <>
        {refresh?<><p>Fresh when verified for the latest session. Aging at one to three sessions behind. Stale after a failed or incomplete refresh, a gap over three sessions, a missed weekday update by 22:30 IST, a snapshot over three calendar days old or a check over 72 hours old. Source-file ages below use calendar days in India.</p>
          <div className="sr-status-row"><span>Latest verified session</span><span>{day(refresh.last_completed_session)}</span></div>
          <div className="sr-status-row"><span>Last successful refresh</span><span>{refreshTime(refresh.last_successful_refresh)}</span></div>
          <div className="sr-status-row"><span>Last attempt</span><span>{refreshTime(attempt?.time)}{attempt?' · '+attempt.status.replaceAll('_',' '):''}</span></div>
          {attempt?.reason && <p className="sr-helper">{attempt.reason}</p>}</>:<p>Trading-session freshness is unavailable until the next upstream check.</p>}
        {meta.sources.map(s=><div className="sr-status-row" key={s.label}><span>{s.label}</span><span>{day(s.as_of)}{s.age!==null?' · '+s.age+' days':''}</span></div>)}
      </> : <p>{error ?? 'Checking the saved data bundle.'}</p>}
    </div>
  </details>
}

export default function Dashboard() {
  const [path,setPath]=useState(location.pathname)
  const [cohort,setCohort]=useState<Cohort>(initialCohort)
  const [theme,setTheme]=useState(localStorage.getItem('stockreason-theme') ?? '')
  const [search,setSearch]=useState(false)
  const [menu,setMenu]=useState(false)
  const [toast,setToast]=useState('')
  const metaRequest=useData<Meta>('/meta')
  const meta=metaRequest.value?.data
  const asOf=metaRequest.value?.as_of
  const nav=tabs.find(t=>t.path===path)
  const title=nav?.name ?? (path.startsWith('/stocks/')?'Stock detail':'Research')
  const navigate=(url:string)=>{
    if(url===location.pathname+location.search)return
    history.pushState({},'',url)
    setPath(location.pathname)
    if(new URLSearchParams(location.search).has('universe')) setCohort(initialCohort())
    setMenu(false)
    window.scrollTo(0,0)
    requestAnimationFrame(()=>document.getElementById('sr-main')?.focus())
  }
  useEffect(()=>{
    const pop=()=>{setPath(location.pathname);setCohort(initialCohort());setMenu(false)}
    const keyboard=(event:KeyboardEvent)=>{
      if((event.metaKey||event.ctrlKey)&&event.key.toLowerCase()==='k'){event.preventDefault();setSearch(value=>!value)}
    }
    window.addEventListener('popstate',pop)
    window.addEventListener('keydown',keyboard)
    return ()=>{window.removeEventListener('popstate',pop);window.removeEventListener('keydown',keyboard)}
  },[])
  useEffect(()=>{
    document.title=title+' | StockReason'
  },[title])
  useEffect(()=>{
    localStorage.setItem('stockreason-cohort',cohort)
  },[cohort])
  useEffect(()=>{
    if (!toast)return
    const wait=window.setTimeout(()=>setToast(''),3200)
    return ()=>window.clearTimeout(wait)
  },[toast])

  const toggleTheme=()=>{
    const dark=theme==='dark'||(!theme&&matchMedia('(prefers-color-scheme: dark)').matches)
    const next=dark?'light':'dark'
    localStorage.setItem('stockreason-theme',next)
    setTheme(next)
  }
  const setUniverse=(value:Cohort)=>{
    setCohort(value)
    if(path==='/rankings'){
      const url=new URL(location.href)
      url.searchParams.set('universe',value)
      history.replaceState({},'',url)
    }
  }
  return <DashboardContext.Provider value={{cohort,meta,asOf,navigate,notify:setToast}}>
    <div className="sr-shell" data-theme={theme || undefined}>
      <a className="sr-skip" href="#sr-main">Skip to content</a>
      <aside className={'sr-sidebar '+(menu?'is-open':'')}>
        <Link href="/" className="sr-brand" aria-label="StockReason overview">
          <span className="sr-mark" aria-hidden="true"><svg viewBox="0 0 32 32"><path d="M8 23V17M16 23V12M24 23V7"/></svg></span>
          <span>StockReason<small>Equity research</small></span>
        </Link>
        <nav aria-label="Research pages">
          {tabs.map(({path:href,name,icon:Icon})=><Link aria-current={href===path||(href==='/rankings'&&path.startsWith('/stocks/'))?'page':undefined} className="sr-nav-link" key={href} href={href}><Icon size={17}/>{name}</Link>)}
        </nav>
        <div className="sr-sidebar-note"><span>NSE equities</span><small>{meta ? meta.lineage.horizon+'-session ranking horizon' : 'Saved ranking research'}</small></div>
      </aside>
      <div className="sr-workspace">
        <header className="sr-header">
          <div className="sr-breadcrumb"><button className="sr-icon sr-menu" type="button" aria-label="Toggle navigation" aria-expanded={menu} onClick={()=>setMenu(v=>!v)}><Menu size={19}/></button><Link href="/" className="sr-mobile-brand">StockReason</Link><span>Research</span><ChevronRight size={13}/><b>{title}</b></div>
          <div className="sr-header-controls">
            <button className="sr-search-toggle" onClick={()=>setSearch(true)} aria-label="Search stocks"><Search size={17}/><span>Search stocks</span><kbd>⌘ K</kbd></button>
            <div className="sr-segment" role="group" aria-label="Ranking universe">
              {(['full','liquid'] as const).map(v=><button key={v} aria-pressed={cohort===v} onClick={()=>setUniverse(v)}>{cohortName(v)}</button>)}
            </div>
            <Freshness meta={meta} asOf={asOf} error={metaRequest.error}/>
            <button className="sr-icon" aria-label="Switch color theme" onClick={toggleTheme}>{theme==='dark'?<Sun size={17}/>:<Moon size={17}/>}</button>
          </div>
        </header>
        <div className="sr-context sr-refresh-context"><div><span>Research snapshot · Rankings as of <b>{day(asOf)}</b>{meta?.counts[cohort] ? <span className="sr-context-count"> · {count(meta.counts[cohort])} scored stocks</span>:null}</span>
          {meta&&<span className="sr-fold-line">Model · {meta.lineage.year} fold, trained through {day(meta.lineage.calendar_training_end)}</span>}</div><span>{disclaimer}</span></div>
        {(meta?.refresh?.warning || metaRequest.error) &&
          <div className="sr-refresh-warning" role="status">
            {meta?.refresh?.warning ?? 'Unable to confirm data freshness.'} {asOf && <>Showing saved rankings from <strong>{day(asOf)}</strong>.</>}
            <button onClick={() => location.reload()}>Check again</button>
          </div>}
        <main id="sr-main" tabIndex={-1} className="sr-main">
          <Boundary key={path}><Suspense fallback={<Loading/>}><Route path={path}/></Suspense></Boundary>
        </main>
        <footer className="sr-footer">
          <span>{disclaimer}</span>
          <span>Rankings as of {day(asOf)} · Pilot {day(meta?.sources.find(s=>s.label==='Pilot headlines')?.as_of)}</span>
          {meta&&<span>Model · {meta.lineage.year} fold, trained through {day(meta.lineage.calendar_training_end)}</span>}
          <span title={meta?.manifest_hash}>Build {meta?.build_commit.slice(0,8) || '—'} · Manifest {meta?.manifest_hash.slice(0,10) || '—'}</span>
        </footer>
      </div>
      {search&&<GlobalSearch close={()=>setSearch(false)}/>}
      {toast&&<div role="status" className="sr-toast">{toast}</div>}
    </div>
  </DashboardContext.Provider>
}
