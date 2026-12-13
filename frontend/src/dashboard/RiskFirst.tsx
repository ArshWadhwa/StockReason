import {useMemo, useState} from 'react'
import {Download} from 'lucide-react'
import {useData} from './client'
import {stockPath} from './context'
import {count, day, fixed, indiaTime, pct, signed} from './format'
import {Empty, ErrorState, Explain, Kpi, Link, Loading, Missing, Panel, Pill, Quintile, SessionNote} from './ui'
import {Bars} from './charts'
import './risk_first.css'

import {controlledRisk, etfVisible, useScreener, type RiskStock, type Screener, type RiskProof, type Summary} from './risk_first_data'

type LedgerRow={status:string;scored_rows:number;sessions_matured:number;horizon_sessions:number;matched_rows:number|null;missing_outcomes:number|null}
type ForwardData={summary:Summary;breadth_count:number;joint_risk_count:number;modules:Record<string,{non_overlapping_matured_windows:number;first_receipt_at_ist:string|null}>;receipts:{snapshot_date:string;modules:Record<string,LedgerRow>;unavailable:Record<string,string>}[]}
const lowImpact=(v:number|null)=>v!==null&&v<.30
const elevatedImpact=(v:number|null)=>v!==null&&v>.60
const calm=(v:number|null)=>v!==null&&v<=25
const tier=(v:number|null)=>v===null?'Unavailable':lowImpact(v)?'Low':elevatedImpact(v)?'High':'Watch'
const volatilityTier=(v:number)=>calm(v)?'Calm':v>=75?'Turbulent':'Normal'
const number=(v:number|null|undefined,render:(v:number)=>string,reason?:string)=>
 v===null||v===undefined?<Missing reason={reason}/>:render(v)

export function Impact({value}:{value:number|null|undefined}){
 if(value===null||value===undefined)return <Missing reason="No verified liquidity probability for this stock."/>
 return <span className={'rf-impact '+tier(value).toLowerCase()}>
   <span className="rf-track" aria-hidden="true"><i style={{width:100*value+'%'}}/></span><span>{pct(value)} <small>{tier(value)}</small></span>
 </span>
}
export function Floor({row,eligibility}:{row?:RiskStock;eligibility?:string}){
 return number(row?.raw_return_floor,signed,row?.missing_lookback?eligibility??'Insufficient trailing lookback history.':'No verified downside floor for this stock.')
}
export function Volatility({row,eligibility}:{row?:RiskStock;eligibility?:string}){
 if(row?.volatility_warning)return <span title={row.volatility_warning.reason}><Missing reason={row.volatility_warning.reason}/> <small>Input flagged</small></span>
 if(row?.volatility_percentile===null||row?.volatility_percentile===undefined)
  return <Missing reason={row?.missing_lookback?eligibility??'Insufficient trailing lookback history.':'No verified volatility estimate.'}/>
 return <span className="rf-vol">
    <span className="rf-track" aria-hidden="true"><i style={{width:Math.max(1,row.volatility_percentile)+'%'}}/></span>
    <span>{count(1+row.volatility_percentile*.99)} / 100 <small>{volatilityTier(row.volatility_percentile)}</small></span>
    <small>{pct(row.daily_rms_return)} daily variability</small>
 </span>
}
function Ticker({row}:{row:RiskStock}){
 return <><Link className="sr-ticker" href={stockPath(row.symbol)}>{row.symbol}</Link> {row.instrument&&<Pill>{row.instrument==='liquid_debt'?'Liquid/debt ETF':'Fund'}</Pill>}
   {row.name&&<small>{row.name}</small>}</>
}
export function Progress({label,value,max}:{label:string;value:number|null;max:number|null}){
 return <div className="rf-progress"><span>{label}</span><strong>{count(value)} / {count(max)}</strong>
   {value!==null&&max!==null&&<progress aria-label={label} value={value} max={max}/>}</div>
}
export function ForwardPanel({expanded=false}:{expanded?:boolean}){
 const request=useData<ForwardData>('/risk-forward')
 const payload=request.value?.data
 const s=payload?.summary
 return <Panel title={expanded?'Prospective ledger':'Forward validation progress'} tools={<Pill>Forward validation</Pill>}>
   {request.error?<ErrorState message={request.error} retry={request.retry}/>:!payload||!s?<Loading/>:<>
     <p className="sr-helper">First raw floor receipt · <strong>{indiaTime(s.first_receipt_at_ist)}</strong></p>
     <p className="sr-helper">{count(payload.breadth_count)} delivery and liquidity rows · {count(payload.joint_risk_count)} volatility and downside rows</p>
     <Progress label="Sessions observed" value={s.sessions_matured} max={s.horizon_sessions}/>
     <Progress label="Non-overlapping windows" value={s.non_overlapping_matured_windows} max={s.minimum_windows_for_review}/>
     {!expanded?<Link className="sr-text-link" href="/evidence">View Proof &amp; Benchmarks →</Link>:<Explain label="Tracked estimators and outcome counts">
      <div className="sr-scroll-table"><table><thead><tr><th>Estimator</th><th>Rows scored</th><th>Matched outcomes</th><th>Missing outcomes</th><th>Settled windows</th></tr></thead>
       <tbody>{Object.entries(payload.modules).filter(([name])=>!['gap_1d','gap_21d','beta_60d','beta_126d'].includes(name)).map(([name,status])=>{
        const latest=payload.receipts.at(-1)
        const item=latest?.modules[name]
        return <tr key={name}><th scope="row">{moduleNames[name]??name}<small>{item?.status.replaceAll('_',' ')??latest?.unavailable[name]??'Awaiting capture'}</small></th>
        <td>{count(item?.scored_rows)}</td><td>{count(item?.matched_rows)}</td><td>{count(item?.missing_outcomes)}</td>
        <td>{count(status.non_overlapping_matured_windows)}</td></tr>
       })}</tbody></table></div>
       <p className="sr-helper">Pending outcomes and missing observations are reported separately. Deferred beta and gap experiments appear in the research audit.</p>
      </Explain>}
   </>}
 </Panel>
}
const moduleNames:Record<string,string>={delivery_churn:'Settlement Delivery Share',liquidity_regime:'Frozen liquidity probability',pairwise_risk_ranking:'Frozen volatility ranking',raw_downside_floor:'Raw downside floor',liquidity_challenger:'Liquidity challenger',volatility_huber_range:'Range + Huber challenger',volatility_yz:'Yang–Zhang target challenger'}

export function RiskDossier({symbol}:{symbol:string}){
 const request=useScreener(true)
 const row=request.value?.data.rows.find(r=>r.symbol===symbol)
 return <section className="rf-dossier" aria-label="Risk dossier">
    <div className="rf-inline"><h2>Risk dossier</h2>{request.value&&<SessionNote label="Risk snapshot" asOf={request.value.as_of}/>}</div>
    {request.error?<ErrorState message={request.error} retry={request.retry}/>:!request.value?<Loading/>:<>
      <div className="sr-kpi-grid rf-kpis">
        <Kpi label="21-session downside floor" value={<Floor row={row}/>} sub={<><Pill>Forward validation</Pill> · 90% target</>}/>
        <Kpi label="Volatility rank" value={<Volatility row={row}/>} sub="1 calmest · 100 most turbulent"/>
        <Kpi label="Liquidity impact probability" value={<Impact value={row?.liquidity_probability}/>} sub="Continuous 21-session estimate"/>
        <Kpi label="Settlement Delivery Share" value={number(row?.settlement_delivery_probability,pct)}
          sub={row?.breakout_watch?<Pill>Breakout watch</Pill>:row?.settlement_delivery_probability!=null?'No breakout flag':'No verified estimate'}/>
      </div>
      <p className="sr-helper">Settlement delivery share describes delivered versus intraday-netted turnover. The probability is for average delivery reaching the training cutoff.</p>
      {row?.volatility_warning&&<p className="rf-notice"><strong>Volatility input anomaly.</strong> {row.volatility_warning.reason} Affected return {day(row.volatility_warning.date)} · recorded split {day(row.volatility_warning.action_date)}.</p>}
    </>}
 </section>
}

const presets=['All stocks','Delivery breakout watch','High liquidity impact','Turbulent volatility','Tight downside floor','Q5 + calm'] as const
type Preset=typeof presets[number]
function matchesPreset(row:RiskStock,preset:Preset){
 switch(preset){
  case 'Delivery breakout watch':return row.breakout_watch===true
  case 'High liquidity impact':return elevatedImpact(row.liquidity_probability)
  case 'Turbulent volatility':return !row.volatility_warning&&row.volatility_percentile!==null&&row.volatility_percentile>=80
  case 'Tight downside floor':return row.raw_return_floor!==null&&row.raw_return_floor>-.10
  case 'Q5 + calm':return row.quintile===5&&!row.volatility_warning&&calm(row.volatility_percentile)
  default:return true
 }
}
function csvCell(value:unknown){
 if(value===null||value===undefined)return ''
 const input=String(value)
 const safe=typeof value==='string'&&/^[=+\-@\t\r]/.test(input)?"'"+input:input
 return '"'+safe.replaceAll('"','""')+'"'
}
function exportRows(name:string, rows:RiskStock[], asOf:string){
 const fields=['symbol','name','raw_return_floor','volatility_percentile','daily_rms_return','liquidity_probability','settlement_delivery_probability','volume_ratio','breakout_watch','quintile','instrument'] as const
 const lines=[['as_of',...fields,'volatility_anomaly'].join(','),...rows.map(row=>[asOf,...fields.map(k=>row[k]),row.volatility_warning?.reason].map(csvCell).join(','))]
 const url=URL.createObjectURL(new Blob([lines.join('\r\n')],{type:'text/csv;charset=utf-8'}))
 const anchor=document.createElement('a')
 anchor.href=url;anchor.download=name+'-'+asOf+'.csv';anchor.click()
 window.setTimeout(()=>URL.revokeObjectURL(url),1000)
}
const fields=[
 ['symbol','Symbol & Company'],['raw_return_floor','21d downside floor'],['volatility_percentile','Volatility rank'],
 ['liquidity_probability','Liquidity impact'],['settlement_delivery_probability','Settlement Delivery Share'],['quintile','Return quintile'],
] as const
type SortKey=typeof fields[number][0]
export function ScreenerTable({data,asOf}:{data:Screener;asOf:string}){
 const [preset,setPreset]=useState<Preset>('All stocks')
 const [query,setQuery]=useState('')
 const [hide,setHide]=useState(true)
 const [sort,setSort]=useState<SortKey>('symbol')
 const [descending,setDescending]=useState(false)
 const [page,setPage]=useState(0)
 const hidden=data.rows.filter(r=>!etfVisible(r.instrument,true)).length
 const eligibility='Insufficient trailing lookback history ('+count(data.lookback_count)+' of '+count(data.breadth_count)+' tickers).'
 const rows=useMemo(()=> {
   const needle=query.trim().toLowerCase()
   return data.rows.filter(r=>etfVisible(r.instrument,hide)&&matchesPreset(r,preset)&&
       (!needle||[r.symbol,r.name].some(v=>v?.toLowerCase().includes(needle))))
     .sort((a,b)=>{
       const x=a[sort],y=b[sort]
       if(x===null)return y===null?0:1
       if(y===null)return -1
       return (descending?-1:1)*(typeof x==='string'&&typeof y==='string'?x.localeCompare(y):Number(x)-Number(y))
     })
 },[data,hide,preset,query,sort,descending])
 const pages=Math.ceil(rows.length/30)
 const active=Math.min(page,Math.max(0,pages-1))
 return <Panel title="Stock risk estimates" sub="Presets use the saved scores. Volatility ranks run from 1 calmest to 100 most turbulent." tools={<Pill>Forward validation · raw floor</Pill>}>
   <div className="rf-inline rf-filters">
     <input aria-label="Filter symbol or company" placeholder="Filter symbol or company" value={query} onChange={e=>{setQuery(e.target.value);setPage(0)}}/>
     <label><input type="checkbox" checked={hide} onChange={e=>{setHide(e.target.checked);setPage(0)}}/> Hide liquid/debt ETFs {hide&&'('+count(hidden)+' hidden)'}</label>
     <button className="rf-button" onClick={()=>exportRows('stockreason-risk',rows,asOf)} disabled={!rows.length}><Download size={14}/> CSV export</button>
   </div>
   <div className="rf-presets" role="group" aria-label="Risk presets">{presets.map(p=>
     <button key={p} aria-pressed={p===preset} title={presetDetail[p]} onClick={()=>{setPreset(p);setPage(0)}}>{p}</button>)}</div>
   <p className="sr-helper">{presetDetail[preset]} · {count(rows.length)} matching stocks</p>
   {!rows.length?<Empty title="No matching stocks" detail="Try a different preset or search."/>:
   <div className="sr-scroll-table"><table className="rf-table">
     <thead><tr>{fields.map(([key,label])=><th scope="col" key={key} aria-sort={sort===key?(descending?'descending':'ascending'):'none'}>
       <button className="sr-risk-sort" title={key==='raw_return_floor'?'90% target · Forward validation':undefined} onClick={()=>{setSort(key);setDescending(key===sort?!descending:false);setPage(0)}}>{label}{sort===key?(descending?' ↓':' ↑'):''}</button></th>)}</tr></thead>
     <tbody>{rows.slice(active*30,(active+1)*30).map(row=><tr key={row.symbol}><th scope="row"><Ticker row={row}/></th>
       <td><Floor row={row} eligibility={eligibility}/></td><td><Volatility row={row} eligibility={eligibility}/></td>
       <td><Impact value={row.liquidity_probability}/></td><td>{number(row.settlement_delivery_probability,pct)}
       {row.breakout_watch&&<small><Pill>Breakout watch</Pill></small>}</td><td><Quintile value={row.quintile}/></td></tr>)}</tbody>
   </table></div>}
   {pages>1&&<div className="rf-inline rf-pager"><button className="rf-button" disabled={active===0} onClick={()=>setPage(active-1)}>Previous</button>
    <span>Page {count(active+1)} of {count(pages)}</span><button className="rf-button" disabled={active+1>=pages} onClick={()=>setPage(active+1)}>Next</button></div>}
   <Explain label="Definitions and eligibility"><p>Settlement delivery share measures delivered versus intraday-netted turnover. Breakout watch uses volume at least twice its baseline and probability below 50% of meeting the training-derived delivery cutoff.</p>
     <p>Liquidity tiers use the continuous probability: Low below 30%, Watch from 30% through 60%, High above 60%. Fund identification uses the archived security ISIN and listed name or ticker. {eligibility}</p></Explain>
 </Panel>
}
const presetDetail:Record<Preset,string>={
 'All stocks':'Saved 21-session estimates', 'Delivery breakout watch':'Volume at least 2× and lower forecast settlement delivery',
 'High liquidity impact':'Continuous impact probability above 60%', 'Turbulent volatility':'Top 20% of scored volatility ranks',
 'Tight downside floor':'Raw floor above −10%', 'Q5 + calm':'Top return quintile and bottom volatility quartile',
}
type Band={label:string;n:number}
export function Distribution({title,bands}:{title:string;bands:Band[]}){
 const sum=bands.reduce((n,b)=>n+b.n,0)
 return <div className="rf-distribution"><strong>{title}</strong>
   {sum>0?<div className="rf-stacked" aria-label={bands.map(b=>b.label+' '+b.n).join(', ')}>
     {bands.map((b,i)=><span key={b.label} className={'rf-band-'+i} style={{width:100*b.n/sum+'%'}}/>)}
   </div>:<p className="sr-helper">No verified values in this cohort.</p>}
   <div className="rf-distribution-key">{bands.map((b,i)=><span key={b.label}><i className={'rf-band-'+i}/>{b.label} <b>{count(b.n)}</b></span>)}</div>
 </div>
}
export function Posture({rows}:{rows:RiskStock[]}){
 const liq=['Low','Watch','High'].map(label=>({label,n:rows.filter(r=>tier(r.liquidity_probability)===label).length}))
 const vol=['Calm','Normal','Turbulent'].map(label=>({label,n:rows.filter(r=>!r.volatility_warning&&r.volatility_percentile!==null&&volatilityTier(r.volatility_percentile)===label).length}))
 return <Panel title="Market risk breakdown">
  <Distribution title="Liquidity impact tiers" bands={liq}/><Distribution title="Expected volatility tiers" bands={vol}/>
  <p className="sr-helper">{count(rows.filter(r=>r.breakout_watch).length)} settlement delivery breakout flags · {count(rows.length-vol.reduce((n,b)=>n+b.n,0))} volatility observations unavailable or flagged</p>
 </Panel>
}
export function Showcase({rows,delivery=false}:{rows:RiskStock[];delivery?:boolean}){
 const [hide,setHide]=useState(true)
 const filtered=delivery?rows.filter(r=>r.breakout_watch).sort((a,b)=>(a.settlement_delivery_probability??1)-(b.settlement_delivery_probability??1)):
   rows.filter(r=>etfVisible(r.instrument,hide)&&r.quintile===5&&controlledRisk(r)).sort((a,b)=>a.return_rank-b.return_rank)
 return <Panel title={delivery?'Settlement delivery breakout watch':'Controlled-risk basket screen'}
  sub={delivery?'Volume ≥2× and lower forecast settlement delivery.':'Return Q5, low liquidity impact and lower-half expected volatility.'}>
   {!delivery&&<label className="rf-inline"><input type="checkbox" checked={hide} onChange={e=>setHide(e.target.checked)}/> Hide liquid/debt ETFs</label>}
   {!filtered.length?<Empty title="No stocks meet this screen"/>:<div className="sr-scroll-table"><table className="rf-table">
    <thead><tr><th>Symbol</th>{delivery?<><th>Delivery probability</th><th>Volume ratio</th></>:<><th>Return rank</th><th>Volatility rank</th></>}
    <th>Downside floor<br/><small>Forward validation</small></th><th>Liquidity impact</th></tr></thead>
    <tbody>{filtered.slice(0,8).map(row=><tr key={row.symbol}><th scope="row"><Link href={stockPath(row.symbol)} className="sr-ticker">{row.symbol}</Link></th>
    {delivery?<><td>{number(row.settlement_delivery_probability,pct)}</td><td>{number(row.volume_ratio,n=>fixed(n,2)+'×')}</td></>:
    <><td>{count(row.return_rank)}</td><td>{number(row.volatility_percentile,n=>count(1+.99*n))}</td></>}
    <td><Floor row={row}/></td><td><Impact value={row.liquidity_probability}/></td></tr>)}</tbody></table></div>}
 </Panel>
}
export function ProofCharts({data}:{data:RiskProof}){
 const v=data.volatility.data,f=data.floor.data
 return <div className="sr-grid-two">
    <Panel title="Volatility vs. return ordering" sub="Matched stocks, model family and 21-session horizon. The saved comparison measures relative ordering of pairs.">
      <Bars mode="percent" label="Matched volatility and return ordering" names={['Pair ordering accuracy']}
        rows={[{label:'Volatility',values:[v.model_accuracy]},{label:'Return',values:[v.matched_return_accuracy]}]}/>
      <p className="sr-helper">Hard volatility pairs {pct(v.model_hard_accuracy)} versus {pct(v.trailing_hard_accuracy)} for trailing 60-session volatility. In this experiment the model ordered volatility pairs more reliably than return pairs.</p>
    </Panel>
    <Panel title="Raw floor coverage by volatility quartile" sub="Retrospective historical diagnostic" tools={<Pill>Forward validation</Pill>}>
      <Bars mode="percent" label="Historical downside coverage by quartile" names={['Historical coverage']} mean={f.target_coverage}
        rows={f.quartile_coverage.map((v,i)=>({label:'Q'+(i+1),values:[v]}))}/>
      <p className="sr-helper">{count(f.rows)} observations · mean width {pct(f.mean_width)} raw floor, {pct(f.har_width)} HAR Normal, {pct(f.vol60_width)} Vol60 Normal.</p>
    </Panel>
 </div>
}
