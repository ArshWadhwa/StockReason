import {Impact,Volatility} from './RiskFirst'
import {controlledRisk,etfVisible,useScreener,type RiskStock} from './risk_first_data'
import {useEffect, useMemo, useRef, useState, type ReactNode} from 'react'
import {ArrowDown, ArrowUp, ArrowUpRight, Columns3, Download, Search} from 'lucide-react'
import {useData} from './client'
import {Strip} from './charts'
import {cohortName, count, day, inr, signed} from './format'
import {Empty, ErrorState, InfoTip, Link, Loading, Missing, NumberValue, Percentile, Pill, Quintile, RankChange} from './ui'
import {stockPath, useDashboard} from './context'
import type {RankRow, Rankings as RankingResponse} from './types'

type Joined=RankRow & {risk?:RiskStock; downside_floor:number|null; volatility_rank:number|null; liquidity_risk:number|null; fund?:RiskStock['instrument']}
type Field=Exclude<keyof Joined,'risk'|'fund'>
type Column={key:Field; label:string; width:number; cell:(row:Joined,prior:string)=>ReactNode}
const columns:Column[]=[
  {key:'rank',label:'Rank',width:64,cell:row=>count(row.rank)},
  {key:'symbol',label:'Symbol',width:135,cell:row=><Link href={stockPath(row.symbol)} className="sr-ticker">{row.symbol}<ArrowUpRight size={12}/>{row.fund&&<small>Fund</small>}</Link>},
  {key:'name',label:'Company',width:248,cell:row=><span className="sr-cell-name" title={row.name??undefined}>{row.name??<Missing reason="The matched vendor quote has no company name."/>}</span>},
  {key:'percentile',label:'Percentile',width:130,cell:row=><Percentile value={row.percentile}/>},
  {key:'quintile',label:'Quintile',width:100,cell:row=><Quintile value={row.quintile}/>},
  {key:'liquid',label:'Liquid',width:100,cell:row=>row.liquid?<Pill>Liquid</Pill>:<span className="sr-muted">Outside</span>},
  {key:'close',label:'Last close',width:150,cell:row=><><NumberValue value={row.close} format={inr} reason="No unambiguous exact-session vendor close."/><small>{day(row.close_date)}</small></>},
  {key:'ret_21d',label:'21S return',width:117,cell:row=><NumberValue value={row.ret_21d} format={signed}/>},
  {key:'ret_63d',label:'63S return',width:117,cell:row=><NumberValue value={row.ret_63d} format={signed}/>},
  {key:'downside_floor',label:'Downside floor · Forward validation',width:182,cell:row=><NumberValue value={row.downside_floor} format={signed} reason={row.risk?.missing_lookback?'Insufficient trailing lookback history.':undefined}/>},
  {key:'volatility_rank',label:'Volatility rank',width:150,cell:row=><Volatility row={row.risk}/>},
  {key:'liquidity_risk',label:'Liquidity impact',width:127,cell:row=><Impact value={row.liquidity_risk}/>},
  {key:'rank_change',label:'21S rank Δ',width:125,cell:(row,prior)=><RankChange value={row.rank_change} priorDate={prior}/>},
]
type Filters={query:string; quintiles:number[]; sort:Field; reverse:boolean; hidden:string[]; hideFunds:boolean;gated:boolean}
const SIZE=54

function readFilters():Filters {
  const q=new URLSearchParams(location.search)
  const sort=columns.find(c=>c.key===q.get('sort'))?.key ?? 'rank'
  return {query:q.get('q') ?? '',quintiles:(q.get('quintiles')??'').split(',').map(Number).filter(n=>n>=1&&n<=5),
    sort,reverse:q.get('order')==='desc',gated:q.get('gate')==='top',hideFunds:q.get('funds')!=='show',hidden:(q.get('hide')??'').split(',').filter(key=>key!=='symbol'&&columns.some(c=>c.key===key))}
}
function csvCell(value:unknown) {
  if(value===null||value===undefined)return ''
  const raw=String(value)
  const safe=typeof value==='string'&&/^[=+\-@\t\r]/.test(raw)?"'"+raw:raw
  return '"'+safe.replaceAll('"','""')+'"'
}
function sortedRows(rows:Joined[],filters:Filters) {
  const search=filters.query.toLowerCase().trim()
  return rows.filter(row=>etfVisible(row.fund,filters.hideFunds)&&(!filters.gated||!!row.risk&&row.rank<=Math.ceil(row.size/10)&&controlledRisk(row.risk))&&(!search||row.symbol.toLowerCase().includes(search)||row.name?.toLowerCase().includes(search))&&
    (!filters.quintiles.length||filters.quintiles.includes(row.quintile))).sort((a,b)=>{
    const va=a[filters.sort],vb=b[filters.sort]
    if(va===null||vb===null)return va===vb?a.rank-b.rank:va===null?1:-1
    const difference=typeof va==='string'&&typeof vb==='string'?va.localeCompare(vb):Number(va)-Number(vb)
    return (filters.reverse?-difference:difference)||a.rank-b.rank
  })
}

export default function Rankings() {
  const {cohort, navigate, notify}=useDashboard()
  const resource=useData<RankingResponse>('/rankings?cohort='+cohort)
  const riskRequest=useScreener()
  const risk=riskRequest.value?.data
  const [filters,setFilters]=useState<Filters>(readFilters)
  const [offset,setOffset]=useState(0)
  const viewport=useRef<HTMLDivElement>(null)
  const visible=useMemo(()=>columns.filter(c=>!filters.hidden.includes(c.key)),[filters.hidden])
  const data=resource.value?.data
  const joined=useMemo(()=>{
    const lookup=new Map(risk?.rows.map(r=>[r.symbol,r])??[])
    return (data?.rows??[]).map(row=>{
      const detail=lookup.get(row.symbol)
      return {...row,risk:detail,downside_floor:detail?.raw_return_floor??null,
        volatility_rank:detail?.volatility_warning?null:detail?.volatility_percentile??null,
        liquidity_risk:detail?.liquidity_probability??null,fund:risk?.instruments[row.symbol]}
    })
  },[data,risk])
  const hiddenFunds=joined.filter(r=>r.fund==='liquid_debt').length
  const rows=useMemo(()=>sortedRows(joined,filters),[joined,filters])
  const start=Math.max(0,Math.floor(offset/SIZE)-4)
  const end=Math.min(rows.length,start+28)
  useEffect(()=>{
    const pop=()=>setFilters(readFilters())
    window.addEventListener('popstate',pop)
    return ()=>window.removeEventListener('popstate',pop)
  },[])
  function change(patch:Partial<Filters>) {
    const updated={...filters,...patch}
    const url=new URL(location.href)
    url.searchParams.set('universe',cohort)
    const params={q:updated.query,quintiles:updated.quintiles.join(','),sort:updated.sort==='rank'?'':updated.sort,
      order:updated.reverse?'desc':'',funds:updated.hideFunds?'':'show',gate:updated.gated?'top':'',hide:updated.hidden.join(',')}
    Object.entries(params).forEach(([k,v])=>v?url.searchParams.set(k,v):url.searchParams.delete(k))
    history.replaceState({},'',url)
    setFilters(updated)
    if(viewport.current)viewport.current.scrollTop=0
    setOffset(0)
  }
  function moveFocus(i:number) {
    if(i<0||i>=rows.length)return
    const pane=viewport.current
    if(!pane)return
    if(i*SIZE< pane.scrollTop || (i+1)*SIZE>pane.scrollTop+pane.clientHeight-46) {
      const top=Math.max(0,i*SIZE-2*SIZE)
      pane.scrollTop=top
      setOffset(top)
    }
    requestAnimationFrame(()=>pane.querySelector<HTMLAnchorElement>('[data-index="'+i+'"] .sr-ticker')?.focus({preventScroll:true}))
  }
  function exportCsv() {
    const fields=[...visible.map(c=>c.key),'date',...(visible.some(c=>c.key==='close')?['close_date']:[])] as (Field)[]
    const csv=[fields.join(','),...rows.map(row=>fields.map(key=>csvCell(row[key])).join(','))].join('\r\n')
    const url=URL.createObjectURL(new Blob(['\uFEFF',csv],{type:'text/csv;charset=utf-8'}))
    const anchor=document.createElement('a')
    anchor.href=url;anchor.download='stockreason-'+cohort+'-'+resource.value?.as_of+'.csv'
    anchor.click()
    window.setTimeout(()=>URL.revokeObjectURL(url),1000)
    notify(count(rows.length)+' rows exported')
  }
  async function copyView() {
    try {
      const url=new URL(location.href);url.searchParams.set('universe',cohort)
      await navigator.clipboard.writeText(url.href)
      notify('View link copied')
    } catch {
      notify('Copy the view from the address bar')
    }
  }

  return <>
    <h2>Full basket rankings</h2>
    {resource.error?<ErrorState message={resource.error} retry={resource.retry}/>:!data?<Loading/>:<section className="sr-panel sr-ranked-panel" aria-label="Stock ranking table">
      <div className="sr-filter-row">
        <label className="sr-filter-search"><Search size={16}/><input value={filters.query} onChange={event=>change({query:event.target.value})} placeholder="Filter symbol or company" aria-label="Filter symbol or company"/></label>
        <div className="sr-filter-quints" role="group" aria-label="Filter by quintile">
          {[1,2,3,4,5].map(n=><button key={n} onClick={()=>change({quintiles:filters.quintiles.includes(n)?filters.quintiles.filter(q=>q!==n):[...filters.quintiles,n]})} aria-pressed={filters.quintiles.includes(n)}>Q{n}</button>)}
        </div>
        <label><input type="checkbox" checked={filters.hideFunds} onChange={e=>change({hideFunds:e.target.checked})}/> Hide liquid/debt ETFs{filters.hideFunds&&risk?" ("+count(hiddenFunds)+" hidden)":""}</label>
        <label title="Current top tenth, liquidity probability below 30%, and lower-half volatility rank"><input type="checkbox" checked={filters.gated} onChange={e=>change({gated:e.target.checked})}/> Risk-gated top decile</label>
        <div className="sr-filter-actions">
          <details className="sr-column-menu"><summary><Columns3 size={16}/>Columns</summary><div className="sr-popover">
            {columns.filter(c=>c.key!=='symbol').map(c=><label key={c.key}><input type="checkbox" checked={!filters.hidden.includes(c.key)} onChange={()=>change({hidden:filters.hidden.includes(c.key)?filters.hidden.filter(k=>k!==c.key):[...filters.hidden,c.key]})}/>{c.label}</label>)}
          </div></details>
          <button onClick={copyView}>Copy view</button><button disabled={!rows.length} onClick={exportCsv}><Download size={15}/>CSV</button>
        </div>
      </div>
      <div className="sr-rank-summary">
        <div><strong>{count(rows.length)}</strong> of {count(data.rows.length)} stocks <span>· {cohortName(cohort)} · {day(resource.value?.as_of)}</span>
          {(filters.query||filters.quintiles.length>0)&&<button className="sr-inline-button" onClick={()=>change({query:'',quintiles:[]})}>Clear filters</button>}</div>
        <div className="sr-strip-wrap"><span>Percentile distribution</span><Strip values={rows.map(r=>r.percentile)}/><InfoTip field="percentile" label="Percentile distribution"/></div>
      </div>
      {!rows.length?<Empty title="No stocks match these filters" detail="Change the search or quintile filters."/>:<div className="sr-table-viewport" ref={viewport} onScroll={event=>setOffset(event.currentTarget.scrollTop)}>
        <table className="sr-virtual-table" aria-rowcount={rows.length+1}>
          <colgroup>{visible.map(c=><col key={c.key} style={{width:c.width}}/>)}</colgroup>
          <thead><tr aria-rowindex={1}>{visible.map(c=><th key={c.key} scope="col" className={c.key==='symbol'?'sr-sticky-symbol':''} aria-sort={filters.sort===c.key?(filters.reverse?'descending':'ascending'):'none'}>
            <button onClick={()=>change({sort:c.key,reverse:filters.sort===c.key?!filters.reverse:false})}>{c.label}{filters.sort===c.key?(filters.reverse?<ArrowDown size={13}/>:<ArrowUp size={13}/>):null}</button>
            {['rank','percentile','quintile','liquid','close','ret_21d','ret_63d','vol_20d','rank_change'].includes(c.key)&&<InfoTip field={c.key} label={c.label+' definition'} asOf={resource.value?.as_of}/>}
          </th>)}</tr></thead>
          <tbody>
            {start>0&&<tr aria-hidden="true" className="sr-spacer"><td colSpan={visible.length} style={{height:start*SIZE}}/></tr>}
            {rows.slice(start,end).map((row,i)=><tr key={row.symbol} data-index={start+i} aria-rowindex={start+i+2}
              onClick={event=>{if(!(event.target as HTMLElement).closest('a,button,summary'))navigate(stockPath(row.symbol))}}
              onKeyDown={event=>{if(event.key==='ArrowDown'||event.key==='ArrowUp'){event.preventDefault();moveFocus(start+i+(event.key==='ArrowDown'?1:-1))}}}>
              {visible.map(column=><td className={column.key==='symbol'?'sr-sticky-symbol':''} key={column.key}>{column.cell(row,data.prior_date)}</td>)}
            </tr>)}
            {end<rows.length&&<tr aria-hidden="true" className="sr-spacer"><td colSpan={visible.length} style={{height:(rows.length-end)*SIZE}}/></tr>}
          </tbody>
        </table>
      </div>}
      <div className="sr-table-foot">Arrow keys move through visible rows. Enter opens the focused stock. Rank changes compare with {day(data.prior_date)}.</div>
    </section>}
  </>
}
