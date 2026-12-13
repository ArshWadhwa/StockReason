import {useData} from './client'
import {count,indiaTime,pct} from './format'
import {State} from './shared'
import {LiveTestCard} from './Results'
import {CopyHash} from './hash'
import {Bars} from './charts'
import type {RiskProof,Summary} from './risk_first_data'
type LedgerRow={status:string;scored_rows:number;sessions_matured:number;horizon_sessions:number;matched_rows:number|null;missing_outcomes:number|null}
export type ForwardData={
 summary:Summary; current_receipt_sha256:string; snapshot_sha256:string; snapshot_matched:boolean;
 modules:Record<string,{non_overlapping_matured_windows:number;first_receipt_at_ist:string|null;reusable_frozen_weights:boolean;horizon_sessions:number|null}>
 receipts:{snapshot_date:string;modules:Record<string,LedgerRow>;unavailable:Record<string,string>}[]
}
export function ForwardPanel({expanded=false}:{expanded?:boolean}){
 const request=useData<ForwardData>('/risk-forward')
 const data=request.value?.data, latest=data?.receipts.at(-1)
 if(!data)return <State request={request}/>
 return <section><LiveTestCard/>
    <p>Current receipt <CopyHash value={data.current_receipt_sha256}/> · Snapshot hash verification {data.snapshot_matched?'Matched ✓':'Unavailable'}</p>
    {expanded&&<><h3>Tracked estimators and outcome counts</h3><p>Delivery and pairwise volatility have archived scores. Reusable frozen weights are unavailable for new dates.</p>
     <div className="structuredTable"><table><thead><tr><th>Estimator</th><th>Scored rows</th><th>Horizon</th><th>Status</th><th>Sessions observed</th><th>Matched / missing</th><th>Settled windows</th><th>Reusable weights</th><th>Unavailable reason</th></tr></thead><tbody>
       {Object.entries(data.modules).map(([name,meta])=>{
        const x=latest?.modules[name]
        return <tr key={name}><th scope="row">{name}<small>{meta.first_receipt_at_ist&&indiaTime(meta.first_receipt_at_ist)}</small></th>
          <td>{count(x?.scored_rows)}</td><td>{count(x?.horizon_sessions??meta.horizon_sessions)}</td><td>{x?.status.replaceAll('_',' ')??'Unavailable'}</td>
          <td>{count(x?.sessions_matured)}</td><td>{count(x?.matched_rows)} / {count(x?.missing_outcomes)}</td>
          <td>{count(meta.non_overlapping_matured_windows)}</td><td>{meta.reusable_frozen_weights?'Yes':x?'Archived receipt only':'No frozen weights'}</td>
          <td>{latest?.unavailable[name]??'—'}</td>
        </tr>
       })}
     </tbody></table></div></>}
 </section>
}
export function ProofCharts({data}:{data:RiskProof}){
 return <div className="riskDossier">
  <section><h2>Matched volatility and return ordering</h2><Bars label="Pair ordering accuracy" mode="percent" names={['Pair accuracy']}
    rows={[{label:'Volatility',values:[data.volatility.data.model_accuracy]},{label:'Return',values:[data.volatility.data.matched_return_accuracy]}]}/></section>
  <section><h2>Retrospective downside coverage</h2><p>Target {pct(data.floor.data.target_coverage)}.</p>
    <Bars label="Coverage by volatility quartile" mode="percent" mean={data.floor.data.target_coverage} names={['Coverage']} rows={data.floor.data.quartile_coverage.map((v,i)=>({label:'Q'+(i+1),values:[v]}))}/></section>
 </div>
}
