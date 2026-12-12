import {useMemo, useState} from 'react'
import {ArrowLeft} from 'lucide-react'
import {useData} from './client'
import {PriceRankChart, RankTrace} from './charts'
import {cohortName, count, day, fixed, inr, pct} from './format'
import {Empty, ErrorState, InfoTip, Kpi, Link, Loading, Missing, NumberValue, PageTitle, Panel, Percentile, Pill, Quintile, RankChange, SessionNote} from './ui'
import {useDashboard} from './context'
import type {RankRow, Stock as StockData} from './types'

const descriptions:[string,keyof RankRow,keyof RankRow,(v:number)=>string][]=[
  ['21-session momentum','ret_21d','ret_21d_percentile',pct],
  ['63-session momentum','ret_63d','ret_63d_percentile',pct],
  ['20-day realized volatility','vol_20d','vol_20d_percentile',pct],
  ['60-day realized volatility','vol_60d','vol_60d_percentile',pct],
  ['Delivery percentage','delivery_pct','delivery_pct_percentile',v=>pct(v,1)],
  ['Promoter holding','promoter_pct','promoter_pct_percentile',v=>pct(v,1)],
  ['Foreign institutional holding','fii_pct','fii_pct_percentile',v=>pct(v,1)],
  ['Turnover','turnover_percentile','turnover_percentile',v=>pct(v,1)],
]
const ranges=[['3M',3],['6M',6],['1Y',12],['3Y',36]] as const

export default function Stock({symbol}:{symbol:string}) {
  const {cohort}=useDashboard()
  const request=useData<StockData>('/stocks/'+encodeURIComponent(symbol)+'?cohort='+cohort)
  const [range,setRange]=useState(12)
  const [tab,setTab]=useState<'risk'|'news'>('risk')
  const data=request.value?.data
  const asOf=request.value?.as_of
  const anchor=data?.prices.at(-1)?.date ?? data?.history.at(-1)?.date
  const cutoff=useMemo(()=>{
    if(!anchor) return ''
    const point=new Date(anchor+'T00:00:00Z')
    point.setUTCMonth(point.getUTCMonth()-range)
    return point.toISOString().slice(0,10)
  },[anchor,range])
  if(request.error)return <><Link className="sr-text-link" href="/rankings"><ArrowLeft size={16}/> Rankings</Link><ErrorState message={request.error} retry={request.retry}/></>
  if(!data)return <Loading/>
  const row=data.ranked
  const pilot=data.pilot
  const band=pilot?.interval
  const prices=data.prices.filter(v=>v.date>=cutoff), ranks=data.history.filter(v=>v.date>=cutoff)
  const numerator=row ? 100*row.rank/row.size : null
  return <>
    <Link className="sr-text-link sr-back" href="/rankings"><ArrowLeft size={16}/> Rankings</Link>
    <PageTitle title={data.identity.symbol} sub={data.identity.name ?? 'Company name unavailable'}>
      <div className="sr-stock-tags">{row&&<Quintile value={row.quintile}/>}<Pill>{data.identity.liquid?'Liquid 400 member':'Outside Liquid 400'}</Pill></div>
    </PageTitle>
    <div className="sr-stock-summary">
      <SessionNote asOf={asOf??''} label={cohortName(cohort)}/>
      <p>{row?'Ranks in the top '+fixed(numerator,1)+'% of '+count(row.size)+' scored stocks as of '+day(asOf)+'.':'This stock has no score in the selected cohort for this session. Switch to All scored to see its current rank.'}</p>
    </div>
    <div className="sr-kpi-grid">
      <Kpi label="Rank" value={row?count(row.rank):<Missing reason="This symbol is outside the selected cohort."/>} sub={row?'of '+count(row.size)+' stocks':cohortName(cohort)} info={<InfoTip field="rank" label="Rank" asOf={asOf}/>}/>
      <Kpi label="Percentile" value={row?fixed(row.percentile,1):<Missing reason="This symbol is outside the selected cohort."/>} sub="Relative position" info={<InfoTip field="percentile" label="Relative percentile" asOf={asOf}/>}/>
      <Kpi label="Rank change" value={<RankChange value={row?.rank_change??null} priorDate={data.prior_date}/>} sub={'Since '+day(data.prior_date)} info={<InfoTip field="rank_change" label="21-session rank change" asOf={asOf}/>}/>
      <Kpi label="Last close" value={<NumberValue value={row?.close} format={inr}/>} sub={day(row?.close_date)} info={<InfoTip field="close" label="Nominal close" asOf={row?.close_date??asOf}/>}/>
    </div>

    <Panel title="Adjusted price & rank" sub="Daily adjusted close in INR with saved rebalance percentiles below"
      tools={<div className="sr-inline"><div className="sr-segment" role="group" aria-label="Chart date range">{ranges.map(([label,months])=><button key={label} aria-pressed={months===range} onClick={()=>setRange(months)}>{label}</button>)}</div><InfoTip field="price_history" label="Adjusted price history" asOf={anchor}/></div>}>
      {(!prices.length||!ranks.length)&&<p className="sr-helper">{!prices.length?'No adjusted prices in this date range.':'No saved cohort ranks in this date range.'}</p>}
      <PriceRankChart prices={prices} ranks={ranks} label={symbol+' adjusted close and rank by date'}/>
    </Panel>
    <div className="sr-grid-two">
      <Panel title="Profile versus universe" sub={'Descriptive measures · '+cohortName(cohort)+' · '+day(asOf)} tools={<InfoTip field="profile_percentiles" label="Profile percentile method"/>}>
        {!row?<Empty title="No profile for this cohort"/>:<div className="sr-profile">{descriptions.map(([label,field,percentile,format])=><div key={field}>
          <div>{label}<InfoTip field={field==='turnover_percentile'?'turnover':field} label={label}/></div>
          <b><NumberValue value={row[field] as number|null} format={format}/></b>
          <Percentile value={row[percentile] as number|null}/>
        </div>)}</div>}
      </Panel>
      <Panel title="Rank history" sub="Saved 21-session grid and snapshot comparison dates" tools={<InfoTip field="rank_history" label="Rank history dates"/>}>
        <RankTrace points={data.history}/>
      </Panel>
    </div>
    <Panel title="Stock research archive" tools={<div className="sr-segment" aria-label="Stock archive views" role="group">
      <button aria-pressed={tab==='risk'} onClick={()=>setTab('risk')}>Risk</button><button aria-pressed={tab==='news'} onClick={()=>setTab('news')}>News &amp; sentiment</button>
    </div>}>
      {tab==='risk'?<div className="sr-stock-risk">
        <div><span>Current 20-day realized volatility <InfoTip field="vol_20d" label="Current realized volatility"/></span><strong><NumberValue value={row?.vol_20d} format={pct}/></strong><Percentile value={row?.vol_20d_percentile??null}/></div>
        <div><span>21-session risk interval <InfoTip field="interval" label="Archived 21-session interval" asOf={band?.as_of}/></span>
          {band?<><strong>{pct(band.lower)} to {pct(band.upper)}</strong><small>{day(band.as_of)} · {pct(band.nominal_coverage,100)} nominal coverage · {pct(band.observed_coverage)} observed</small></>:<><Missing reason={pilot?.interval_reason ?? 'Intervals are supported only for pilot symbols with eligible history.'}/><small>{pilot?.interval_reason ?? 'This symbol is outside the risk-interval pilot.'}</small></>}</div>
      </div>:!pilot?<Empty title="No news coverage for this symbol" detail="The saved headline and sentiment archive only covers pilot symbols."/>:<div className="sr-news">
        <p className="sr-helper">Pilot news ends {day(pilot.news_end)} for this symbol. Sentiment ends {day(pilot.sentiment_end)}.</p>
        {pilot.sentiment.length>0&&<div className="sr-news-sentiment"><span>Latest saved sentiment <InfoTip field="sentiment" label="Saved text sentiment" asOf={pilot.sentiment_end}/></span><strong><NumberValue value={pilot.sentiment.at(-1)?.sentiment_mean} format={fixed}/></strong><small>{count(pilot.sentiment.at(-1)?.news_count)} headlines on the saved sentiment row</small></div>}
        {pilot.headlines.length?<ul>{pilot.headlines.map((n,i)=><li key={n.title+i}><b>{n.title}</b><small>{n.source} · {day(n.date)}</small></li>)}</ul>:<Empty title="No headlines eligible for display"/>}
      </div>}
    </Panel>
  </>
}
