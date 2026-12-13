import {RiskEvidence} from './RiskModules'
import {ScreenerTable} from './RiskFirst'
import {useScreener} from './risk_first_data'
import {useData} from './client'
import {count, day, pct} from './format'
import {ErrorState, Explain, Link, Loading, PageTitle, Panel, SessionNote} from './ui'
import {stockPath, useDashboard} from './context'
import type {Risk as ArchivedData} from './types'
import {useState} from 'react'

function Archive(){
 const {cohort}=useDashboard()
 const saved=useData<ArchivedData>('/risk?cohort='+cohort)
 const intervals=saved.value?.data.intervals??[]
 return saved.error?<ErrorState message={saved.error} retry={saved.retry}/>:!saved.value?<Loading/>:<div className="sr-scroll-table"><table>
  <thead><tr><th>Symbol</th><th>Reference date</th><th>Saved interval</th><th>Observed coverage</th></tr></thead>
  <tbody>{intervals.map(row=><tr key={row.symbol}><th><Link href={stockPath(row.symbol)}>{row.symbol}</Link></th><td>{day(row.as_of)}</td>
   <td>{pct(row.lower)} to {pct(row.upper)}</td><td>{pct(row.observed_coverage)}</td></tr>)}</tbody>
 </table></div>
}
export default function Risk(){
 const scores=useScreener()
 const {meta}=useDashboard()
 const [archive,setArchive]=useState(false)
 const d=scores.value?.data
 const date=scores.value?.as_of
 return <>
   <PageTitle title="Full-Universe Risk Screener" sub={d?count(d.breadth_count)+' scored · '+count(d.joint_risk_count)+' with volatility and downside coverage':'Browse the accepted 21-session risk snapshot.'}>
    {date&&<SessionNote asOf={date} label="Risk snapshot"/>}
   </PageTitle>
   {scores.error?<ErrorState message={scores.error} retry={scores.retry}/>:d&&date?<ScreenerTable data={d} asOf={date}/>:<Loading/>}
   <RiskEvidence mode="portfolio"/>
   <Panel title="Historical pilot">
     <details className="sr-explain" onToggle={e=>setArchive(e.currentTarget.open)}><summary>Legacy 16-stock pilot archive · {day(meta?.sources.find(s=>s.label==='Pilot prices')?.as_of)}</summary>
       {archive&&<><Explain label="Archive scope"><p>Each saved pilot interval carries its original reference date.</p></Explain><Archive/></>}
     </details>
   </Panel>
 </>
}
