import {ArrowRight} from 'lucide-react'
import {useData} from './client'
import {cohortName, count, day, fixed, indiaTime, pct, signed} from './format'
import {useDashboard} from './context'
import {ErrorState, Kpi, Link, Loading, Pill, SessionNote} from './ui'
import {ForwardPanel, Posture, Showcase} from './RiskFirst'
import {useScreener, type RiskProof} from './risk_first_data'

export default function Overview(){
 const {cohort,meta}=useDashboard()
 const scores=useScreener()
 const proof=useData<RiskProof>('/risk-evidence')
 const risk=scores.value?.data, evidence=proof.value?.data
 const sources=meta?.sources.filter(s=>['Saved rankings','Feature snapshot','Adjusted price history','Walk-forward evidence'].includes(s.label))??[]
 const p=(v:number|undefined)=>v===undefined?'—':(100*v).toFixed(1)+'%'
 const lead=evidence?.delivery.data
 const breakout=lead?.breakout_precision&&lead.breakout_recall?2*lead.breakout_precision*lead.breakout_recall/(lead.breakout_precision+lead.breakout_recall):undefined
 return <>
   <section className="rf-hero">
    <div>{scores.value&&<SessionNote label={cohortName(cohort)+' · Accepted risk snapshot'} asOf={scores.value.as_of}/>}
      <h1>NSE Risk &amp; Basket Intelligence</h1>
      <p>21-session out-of-sample risk forecasting{risk?' across '+count(risk.breadth_count)+' '+(cohort==='liquid'?'Liquid 400 stocks':'NSE instruments'):''}, paired with diversified basket ranking.</p>
      <div className="rf-inline"><Link href="/risk" className="rf-button rf-primary">Open Risk Screener <ArrowRight size={17}/></Link>
        <Link href="/evidence" className="rf-button">View Proof &amp; Benchmarks</Link></div>
    </div>
   </section>
   {proof.error?<ErrorState message={proof.error} retry={proof.retry}/>:!evidence?<Loading/>:<div className="sr-kpi-grid rf-kpis">
    <Kpi label="Settlement Delivery Share" value={p(lead?.accuracy)} sub={<><b>{signed(lead?.brier_skill)} Brier skill</b> vs. calibrated persistence
     <small>{fixed(lead?.roc_auc,3)} ROC-AUC · {p(breakout)} breakout F1{risk?' · '+count(risk.breadth_count)+' scored':''}</small></>}/>
    <Kpi label="Liquidity Impact Risk" value={p(evidence.liquidity.data.accuracy)} sub={<><b>{signed(evidence.liquidity.data.brier_skill)} Brier skill</b> vs. calibrated persistence
     <small>{fixed(evidence.liquidity.data.roc_auc,3)} ROC-AUC · Continuous probability gauge</small></>}/>
    <Kpi label="21-session downside floor" value={p(evidence.floor.data.coverage)} sub={<><Pill>Forward validation</Pill>
     <small>Retrospective historical diagnostic · {fixed(evidence.floor.data.pinball,5)} pinball · {p(evidence.floor.data.mean_width)} width</small>{risk?.forward.first_receipt_at_ist&&<small>First receipt {day(risk.forward.first_receipt_at_ist)}</small>}</>}/>
    <Kpi label="Risk vs. return ordering" value={<>{p(evidence.volatility.data.model_accuracy)} <em>vs</em> {p(evidence.volatility.data.matched_return_accuracy)}</>}
     sub="Same stocks and horizon · Pairwise volatility versus return ordering"/>
   </div>}
   <div className="sr-grid-two rf-grid">
     {scores.error?<ErrorState message={scores.error} retry={scores.retry}/>:risk?<Posture rows={risk.rows}/>:<Loading/>}
     <ForwardPanel/>
   </div>
   {risk&&<div className="sr-grid-two rf-grid"><Showcase rows={risk.rows}/><Showcase rows={risk.rows} delivery/></div>}
   <section className="rf-freshness" aria-label="Sources used on this page">
     {scores.value&&<div><strong>Risk snapshot</strong><small>{day(scores.value.as_of)} · Ledger through {day(risk?.forward.available_through)}</small></div>}
     {sources.map(s=><div key={s.path}><strong>{s.label}</strong><small>{day(s.as_of)} · {s.label==='Walk-forward evidence'?'Historical benchmark':s.status}</small></div>)}
     {risk?.forward.first_receipt_at_ist&&<div><strong>First floor receipt</strong><small>{indiaTime(risk.forward.first_receipt_at_ist)}</small></div>}
   </section>
   {evidence&&<p className="sr-helper">Headline figures use saved historical tests through {day(evidence.floor.last)}. Historical coverage {pct(evidence.floor.data.coverage)} is a retrospective diagnostic.</p>}
 </>
}
