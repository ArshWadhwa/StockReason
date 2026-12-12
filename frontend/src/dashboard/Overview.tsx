import {ArrowRight, ArrowUpRight, CalendarDays, Database} from 'lucide-react'
import {useData} from './client'
import {QuintileDistribution} from './charts'
import {cohortName, count, day, fixed, pct} from './format'
import {Empty, ErrorState, InfoTip, Kpi, Link, Loading, Missing, PageTitle, Panel, Pill, Quintile} from './ui'
import {stockPath, useDashboard} from './context'
import type {Evidence, RankRow, Rankings} from './types'

function RankList({title,rows}:{title:string;rows:RankRow[]}) {
  return <Panel title={title} tools={<InfoTip field="rank" label="How ranks are assigned"/>} className="sr-ladder">
    {rows.length?<ol>
      {rows.map(r=><li key={r.symbol}><Link href={stockPath(r.symbol)}><span className="sr-ladder-rank">{r.rank}</span><span className="sr-ladder-name"><b>{r.symbol}</b><small>{r.name ?? 'Company name unavailable'}</small></span><Quintile value={r.quintile}/><span className="sr-ladder-pct" title="Rank percentile">{fixed(r.percentile,1)}</span><ArrowUpRight size={14}/></Link></li>)}
    </ol>:<Empty title="No scored stocks"/>}
  </Panel>
}
export default function Overview() {
  const {cohort,meta}=useDashboard()
  const ranks=useData<Rankings>('/rankings?cohort='+cohort)
  const evidence=useData<Evidence>('/evidence')
  const rows=ranks.value?.data.rows ?? []
  const stats=evidence.value?.data
  const asOf=ranks.value?.as_of
  const distribution=Array.from({length:5},(_,i)=>rows.filter(r=>r.quintile===i+1).length)
  const key=(c:'full'|'liquid')=>stats?.baskets.observed.cohorts[c]
  return <>
    <PageTitle title="Daily ranking overview" sub="Explore the saved ordering of Indian equities over the next 21 trading sessions.">
      <Link className="sr-primary" href="/rankings">Explore rankings <ArrowRight size={17}/></Link>
    </PageTitle>
    <div className="sr-kpi-grid">
      <Kpi label="Daily Rank IC" value={stats?<>{fixed(stats.baseline.full.overall.ic,3)} <small>/</small> {fixed(stats.baseline.liquid.overall.ic,3)}</>:<Missing reason={evidence.error ?? 'Evidence is loading.'}/>}
        sub="All scored / Liquid 400" info={<InfoTip field="ic" label="Mean daily Rank IC" asOf={stats?.end}/>}/>
      {(['full','liquid'] as const).map(c=><Kpi key={c} label={c==='full'?'Decile wins · All scored':'Decile wins · Liquid 400'}
        value={key(c)?pct(key(c)?.strategy.long_short_positive.win_rate):<Missing reason={evidence.error ?? 'Evidence is loading.'}/>}
        sub={key(c)?'Random '+pct(key(c)?.random_equal_weight.long_short_positive.win_rate)+' · observed members':'Observed member outcomes'}
        info={<InfoTip field="observed" label="Top versus bottom decile wins" asOf={key(c)?.end}/>}/>)}
      <Kpi label="Stocks ranked" value={ranks.value?count(rows.length):<Missing reason={ranks.error ?? 'Rankings are loading.'}/>}
        sub={<><CalendarDays size={13}/> {day(asOf)} · {cohortName(cohort)}</>} info={<InfoTip field="rank" label="Scored stocks in this snapshot"/>}/>
    </div>
    {evidence.error&&<ErrorState message={evidence.error} retry={evidence.retry}/>}
    {ranks.error?<ErrorState message={ranks.error} retry={ranks.retry}/>:!ranks.value?<Loading/>:<>
      <Panel title="Current rank distribution" sub={cohortName(cohort)+' · '+day(asOf)} tools={<InfoTip field="quintile" label="Rank quintile assignment"/>} className="sr-distribution">
        <div className="sr-distribution-body"><div><span>Lowest relative rank</span><span>Highest relative rank</span></div><QuintileDistribution counts={distribution}/></div>
      </Panel>
      <div className="sr-grid-two">
        <RankList title="Highest relative rank" rows={rows.slice(0,10)}/>
        <RankList title="Lowest relative rank" rows={rows.slice(-10).reverse()}/>
      </div>
    </>}
    <div className="sr-grid-two">
      <Panel title="How to read this screen" tools={<InfoTip field="percentile" label="Rank percentile"/>}>
        <p>Relative rank compares each stock with its peers in the selected universe. It measures position in the ordering, not the magnitude of a future move. Historical validation sits on the Evidence page.</p>
        <Link className="sr-text-link" href="/evidence">Read the evidence <ArrowRight size={15}/></Link>
      </Panel>
      <Panel title="Source freshness" tools={<Database size={18}/>} sub="Independent dates for the saved input files">
        {meta?<div className="sr-source-list">{meta.sources.map(s=><div key={s.label}><span>{s.label}</span><span>{day(s.as_of)} <Pill>{s.status}</Pill></span></div>)}</div>:<Empty title="Source dates unavailable"/>}
      </Panel>
    </div>
  </>
}
