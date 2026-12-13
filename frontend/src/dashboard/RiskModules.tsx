import {useState} from 'react'
import './risk_modules.css'
import {Bars} from './charts'
import {useData} from './client'
import {cohortName, count, fixed, indiaTime, pct, signed} from './format'
import {stockPath, useDashboard} from './context'
import {Empty, ErrorState, Explain, Link, Loading, Missing, NumberValue, Panel, Pill, SessionNote} from './ui'

type Scores = {
  symbol:string
  settlement_delivery_probability:number|null
  liquidity_probability:number|null
  daily_rms_return:number|null
  raw_return_floor:number|null
  volatility_rank:number|null
  volume_ratio:number|null
  breakout_watch:boolean|null
  missing_lookback:boolean
}
type LiveRisk = {
  rows:Scores[]
  badges:Record<string,string>
  lookback_count:number
  breadth_count:number
  joint_risk_count:number
  module_availability:Record<string,boolean>
  forward:{first_receipt_at_ist:string|null; sessions_matured:number|null; horizon_sessions:number|null;
    non_overlapping_matured_windows:number;minimum_windows_for_review:number;available_through:string}
}
type Dated<T> = {data:T;source:string;first:string;last:string}
type Probability = {brier_skill:number;skill_interval:[number,number];roc_auc:number;accuracy:number;
  persistence_accuracy:number;breakout_precision?:number;breakout_recall?:number;delivery_cutoff?:number}
type Evidence = {
  badges:Record<string,string>
  delivery:Dated<Probability>
  liquidity:Dated<Probability>
  volatility:Dated<{model_accuracy:number;tau:number;trailing_accuracy:number;model_hard_accuracy:number;
    trailing_hard_accuracy:number;matched_return_accuracy:number}>
  floor:Dated<{coverage:number;quartile_coverage:number[];pinball:number;mean_width:number;rows:number}>
  portfolio:Dated<{group:string;windows:number;single_mae:number;sample_mae:number;model_mae:number}[]>
  deferred:{module:string;reason:string;source:string;reference:string}[]
  probability_source:string
}
const unavailable='No verified estimate for this snapshot.'
const history='This ticker lacks the required consecutive trading history for volatility ranking and the downside floor.'
const pageSize=35

function LiquidityMeter({probability}:{probability:number|null}) {
  if(probability===null)return <Missing reason={unavailable}/>
  const label=probability<1/3?'Low':probability<2/3?'Watch':'High'
  return <span className="sr-risk-meter" title="Equal-width probability bands for display">
    <meter min="0" max="1" value={probability} aria-label="Probability of high-impact liquidity"/>
    <span>{pct(probability)} · {label}</span>
  </span>
}
const sortBy={
  symbol:'Symbol',
  settlement_delivery_probability:'Settlement delivery share probability',
  liquidity_probability:'Liquidity impact probability',
  volatility_rank:'Volatility rank',
  daily_rms_return:'Daily RMS volatility',
  raw_return_floor:'Raw downside floor',
} as const
type SortKey=keyof typeof sortBy
function ScoresTable({data}:{data:LiveRisk}) {
  const [query,setQuery]=useState('')
  const [page,setPage]=useState(0)
  const [sort,setSort]=useState<SortKey>('symbol')
  const [descending,setDescending]=useState(false)
  const matches=data.rows.filter(row=>row.symbol.includes(query.trim().toUpperCase()))
  const direction=descending?-1:1
  const rows=[...matches].sort((a,b)=>{
    const x=a[sort],y=b[sort]
    if(x===null)return y===null?0:1
    if(y===null)return -1
    return direction*(typeof x==='string'&&typeof y==='string'?x.localeCompare(y):Number(x)-Number(y))
  })
  const pageCount=Math.ceil(matches.length/pageSize)
  const active=Math.min(page,Math.max(0,pageCount-1))
  const setOrder=(key:SortKey)=>{
    setDescending(key===sort?!descending:false)
    setSort(key)
    setPage(0)
  }
  return <>
    <div className="sr-risk-table-tools"><label>Filter by symbol <input value={query}
      onChange={event=>{setQuery(event.target.value);setPage(0)}} /></label><span>{count(matches.length)} matching stocks</span></div>
    {rows.length?<div className="sr-scroll-table"><table>
      <thead><tr>{(Object.entries(sortBy) as [SortKey,string][]).map(([key,label])=><th key={key} scope="col"
        aria-sort={key===sort?(descending?'descending':'ascending'):'none'}>
        <button type="button" className="sr-risk-sort" onClick={()=>setOrder(key)}>{label}{key===sort?(descending?' ↓':' ↑'):''}</button>
      </th>)}</tr></thead>
      <tbody>{rows.slice(active*pageSize,(active+1)*pageSize).map(row=>{
        const reason=row.missing_lookback?history:unavailable
        return <tr key={row.symbol}>
          <th scope="row"><Link href={stockPath(row.symbol)} className="sr-ticker">{row.symbol}</Link></th>
          <td><NumberValue value={row.settlement_delivery_probability} format={pct} reason={unavailable}/>
            {row.breakout_watch&&<small title={'Current volume ratio '+fixed(row.volume_ratio)+'× · lower delivery-share outlook'}>Breakout watch</small>}</td>
          <td><LiquidityMeter probability={row.liquidity_probability}/></td>
          <td><NumberValue value={row.volatility_rank} format={count} reason={reason}/></td>
          <td><NumberValue value={row.daily_rms_return} format={pct} reason={reason}/></td>
          <td><NumberValue value={row.raw_return_floor} format={signed} reason={reason}/></td>
        </tr>
      })}</tbody>
    </table></div>:<Empty title="No matching stocks"/>}
    {pageCount>1&&<div className="sr-risk-table-tools"><button disabled={active===0}
      onClick={()=>setPage(active-1)}>Previous</button><span>Page {count(active+1)} of {count(pageCount)}</span>
      <button disabled={active+1===pageCount} onClick={()=>setPage(active+1)}>Next</button></div>}
  </>
}

export function RiskModules() {
  const {cohort}=useDashboard()
  const {value,error,retry}=useData<LiveRisk>('/risk-modules?cohort='+cohort)
  const {value:research}=useData<Evidence>('/risk-evidence')
  const data=value?.data
  const forward=data?.forward
  const deliveryCutoff=research?.data.delivery.data.delivery_cutoff
  return <Panel title="Stock risk estimates" sub="Frozen estimates over the next 21 trading sessions. Volatility ranks compare the full eligible universe.">
    {error?<ErrorState message={error} retry={retry}/>:!data||!value||!forward?<Loading/>:<>
      <div className="sr-risk-table-tools"><SessionNote asOf={value.as_of} label={cohortName(cohort)}/>
        <Pill>{data.badges.raw_downside_floor}</Pill></div>
      <p className="sr-helper">
        First raw floor receipt {indiaTime(forward.first_receipt_at_ist)} · {count(forward.sessions_matured)}/{count(forward.horizon_sessions)} sessions observed · {count(forward.non_overlapping_matured_windows)}/{count(forward.minimum_windows_for_review)} non-overlapping windows
      </p>
      {Object.values(data.module_availability).includes(false)&&<p className="sr-helper">Some frozen module estimates are unavailable for this snapshot.</p>}
      <ScoresTable key={cohort} data={data}/>
      {data.lookback_count>0&&<p className="sr-helper">
        {count(data.breadth_count)} stocks have delivery and liquidity estimates. {count(data.joint_risk_count)} also have a volatility rank and raw floor. {count(data.lookback_count)} lack the required trading history.
      </p>}
      <Explain label="Definitions and eligibility">
        <p><Pill>{data.badges.delivery_churn}</Pill> Settlement delivery share refers to delivered versus intraday-netted turnover. The estimate is the chance that average delivery share reaches the training cutoff{deliveryCutoff!==undefined?' of '+pct(deliveryCutoff,1):''}. Breakout watch requires a current volume ratio of at least 2× and a model probability below 50% for reaching that cutoff.</p>
        <p><Pill>{data.badges.liquidity_regime}</Pill> P(High-impact liquidity) measures the chance that the future price-impact and spread composite reaches its training cutoff. Low, Watch and High divide the probability scale into equal thirds.</p>
        <p><Pill>{data.badges.pairwise_risk_ranking}</Pill> Expected volatility is daily root-mean-square return over the next 21 trading sessions. Rank 1 denotes the highest estimated variability. The raw floor estimates the 10th percentile of a 21-session return and remains in forward validation.</p>
      </Explain>
    </>}
  </Panel>
}

function Reference<T>({value,extra}:{value:Dated<T>;extra?:string}) {
  return <div className="sr-risk-source"><SessionNote asOf={value.last} start={value.first} label="Historical test"/>
    <code>{value.source}</code>{extra&&<code>{extra}</code>}</div>
}
function ProbabilityEvidence({title,value,extra}:{title:string;value:Dated<Probability>;extra:string}) {
  const v=value.data
  return <tr><th scope="row">{title}<Reference value={value} extra={extra}/></th>
    <td>{signed(v.brier_skill)} Brier skill versus calibrated persistence
      <small>95% interval {signed(v.skill_interval[0])} to {signed(v.skill_interval[1])} · ROC-AUC {fixed(v.roc_auc,4)}</small></td>
    <td>{pct(v.accuracy)} accuracy versus {pct(v.persistence_accuracy)} persistence
      {v.breakout_precision!==undefined&&<small>Breakout watch precision {pct(v.breakout_precision)} · recall {pct(v.breakout_recall)}</small>}</td>
  </tr>
}
export function RiskEvidence({mode}:{mode:'evidence'|'methodology'|'portfolio'}) {
  const {value,error,retry}=useData<Evidence>('/risk-evidence')
  const d=value?.data
  if(error)return <Panel title="Risk evidence"><ErrorState message={error} retry={retry}/></Panel>
  if(!d)return <Loading/>
  if(mode==='methodology')return <Panel title="Risk research transparency">
    <Explain label="Deferred and rejected modules">
      <div className="sr-scroll-table"><table>
        <thead><tr><th>Research module</th><th>Decision evidence</th></tr></thead>
        <tbody>{d.deferred.map(row=><tr key={row.module}><th scope="row">{row.module}</th>
          <td>{row.reason}<small><code>{row.source}</code> · {row.reference}</small></td></tr>)}</tbody>
      </table></div>
    </Explain>
  </Panel>
  if(mode==='portfolio'){
    const g=d.portfolio.data
    const range=(values:number[])=>pct(Math.min(...values))+'–'+pct(Math.max(...values))
    return <Panel title="Portfolio diversification" sub={d.badges.portfolio_risk_budget}>
      <Reference value={d.portfolio}/>
      <p>Daily volatility forecast MAE was {range(g.map(r=>r.single_mae))} at single-stock scale and {range(g.map(r=>r.sample_mae))} for 10–25 stock portfolios using sample covariance.
        Each portfolio group contains {count(Math.min(...g.map(r=>r.windows)))}–{count(Math.max(...g.map(r=>r.windows)))} complete windows.
        This illustrates lower errors at portfolio scale. The results provide no evidence of model superiority over sample covariance.</p>
      <Bars label="Descriptive daily volatility MAE by portfolio formation and size" mode="percent"
        names={['Mean single-stock error','Portfolio sample covariance']}
        rows={g.map(row=>({label:row.group.replace('random_equal_weight_','Random ').replace('top_ranked_','Top-ranked '),
                         values:[row.single_mae,row.sample_mae]}))}/>
    </Panel>
  }
  const vol=d.volatility.data
  const floor=d.floor.data
  return <Panel title="Risk module evidence" sub="Retrospective comparisons on the saved evaluation samples.">
    <div className="sr-scroll-table"><table className="sr-risk-evidence">
      <thead><tr><th>Module and source</th><th>Lead result</th><th>Comparison</th></tr></thead>
      <tbody>
        <ProbabilityEvidence title="Settlement delivery share" value={d.delivery} extra={d.probability_source}/>
        <ProbabilityEvidence title="Liquidity impact probability" value={d.liquidity} extra={d.probability_source}/>
        <tr><th scope="row">Pairwise volatility ranking<Reference value={d.volatility}/></th>
          <td>{pct(vol.model_accuracy)} pair ordering · τ {fixed(vol.tau,4)}
            <small>Hard pairs {pct(vol.model_hard_accuracy)} versus {pct(vol.trailing_hard_accuracy)} ({signed(vol.model_hard_accuracy-vol.trailing_hard_accuracy,' pp')})</small></td>
          <td>{pct(vol.trailing_accuracy)} trailing 60-session volatility · {pct(vol.matched_return_accuracy)} matched return model</td>
        </tr>
        <tr><th scope="row">Raw 10% downside return floor <Pill>{d.badges.raw_downside_floor}</Pill><Reference value={d.floor}/></th>
          <td><strong>Retrospective historical diagnostic</strong>
            <small>{pct(floor.coverage)} coverage across {count(floor.rows)} rows · pinball loss {fixed(floor.pinball,6)}</small></td>
          <td>Volatility quartiles {pct(Math.min(...floor.quartile_coverage))}–{pct(Math.max(...floor.quartile_coverage))} coverage
            <small>Mean floor width {pct(floor.mean_width)}</small></td>
        </tr>
      </tbody>
    </table></div>
  </Panel>
}
