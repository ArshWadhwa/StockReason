import {RiskEvidence} from './RiskModules'
import {ArrowRight} from 'lucide-react'
import {useData} from './client'
import {count, day, fixed, indiaTime, inr, pct, signed} from './format'
import {ErrorState, Explain, InfoTip, Kpi, Loading, PageTitle, Panel, Pill} from './ui'
import {useDashboard} from './context'
import type {Limits as LimitsData} from './types'

const glossary=[
  ['Rank IC','Daily correlation between model order and realized return order. The reported figure averages dates.'],
  ['Quintile','One of five groups formed by relative rank. Q5 is the highest group.'],
  ['Percentile','Relative position on a scale from 0 to 100 within the displayed reference cohort.'],
  ['Walk-forward','Train on earlier observations, then score a later held-out period. Repeat with a growing training window.'],
  ['Embargo','A gap before the split that reduces overlap between training outcomes and evaluation dates.'],
  ['Base rate','The fraction of observations where the measured event occurred.'],
  ['Nominal return','Change between saved close observations before costs or economic adjustments.'],
  ['Realized volatility','Past return variability over a stated observation window, annualized on this screen.'],
] as const
const steps=[['Data','Dated exchange and ownership snapshots'],['Features','Trailing measures and documented availability'],['Walk-forward','Purged historical folds and fixed evaluation years'],['Score','Separate full and liquid models'],['Rank','Compare names within each selected date']]
export default function Limits() {
  const {meta}=useDashboard()
  const {value,error,retry}=useData<LimitsData>('/limits')
  const d=value?.data
  const r=d?.unsuccessful
  const walk='results/ranking_upgrade/ranking_walk_forward.json'
  const archive='results/ranking_upgrade/legacy_replay.json'
  return <>
    <PageTitle title="Methodology & limits" sub="Trace the research process, available inputs and results that fell short."/>
    {error?<ErrorState message={error} retry={retry}/>:!d||!r?<Loading/>:<>
      <Panel title="How the ranking is built" tools={<InfoTip source={walk} label="Walk-forward lineage" definition="Expanding annual folds with a 21-session embargo and realization-date label purging."/>}>
        <ol className="sr-flow">{steps.map(([name,note],i)=><li key={name}><strong>{name}</strong><small>{note}</small>{i<steps.length-1&&<ArrowRight size={15}/>}</li>)}</ol>
        <p>Evaluation advances by year. Training targets must be realized before each fold, with a 21-session embargo. Market volatility and ownership inputs use rebuilt dated joins. Extra-data trials include permutations within the same score date.</p>
        {meta&&<p className="sr-helper">Model built {indiaTime(meta.lineage.model_built_at)} · latest fitted observation {day(meta.lineage.last_fit_observation)} · training cutoff {day(meta.lineage.calendar_training_end)}</p>}
      </Panel>
      <Panel title="Feature coverage" sub="Physical columns, populated columns and actual model inputs describe different things."
        tools={<InfoTip source="feature_registry.json" label="Feature registry" definition="Registered names from the registry, physical columns and non-null counts from the canonical parquet."/>}>
        <div className="sr-kpi-grid sr-mini-kpis">
          <Kpi label="Registered features" value={count(d.registry.registered)} sub="Unique registry names" info={<InfoTip source="feature_registry.json" definition="Unique registry names."/>}/>
          <Kpi label="Present in schema" value={count(d.registry.present_in_schema)} sub="Canonical panel columns" info={<InfoTip source="data/processed/canonical_panel.parquet" definition="Intersection of registry names and the canonical schema."/>}/>
          <Kpi label="Selected model inputs" value={count(d.registry.model_inputs)} sub="Walk-forward T1 inputs" info={<InfoTip source={walk} definition="Base features plus extras in the selected T1 walk-forward."/>}/>
        </div>
        <div className="sr-scroll-table"><table><thead><tr><th>Family</th><th>Registered</th><th>Physical</th><th>Populated</th></tr></thead>
          <tbody>{d.registry.families.map(f=><tr key={f.name}><td><details><summary>{f.name}</summary><ul className="sr-coverage-list">{f.fields.map(field=><li key={field.name}><code>{field.name}</code> <span>{field.coverage===null?'Absent':pct(field.coverage)}</span></li>)}</ul></details></td><td>{f.registered}</td><td>{f.physical}</td><td>{f.populated}</td></tr>)}</tbody>
        </table></div>
        <p className="sr-helper">Excluded or unwired sources include {d.registry.unwired_sources.join(', ')}. Fields with incomplete timing and source provenance do not qualify as verified inputs.</p>
      </Panel>
      <Panel title="Dataset trials" sub="Decisions, availability and paired changes from the offline unused-data investigation."
        tools={<InfoTip source="DATASET_VALUE_REPORT.md" label="Unused-data research verdicts" definition="Source coverage, decisions and paired change in daily Rank IC. The primary screen uses 2020–2023; announcements use a separate short-history comparison."/>}>
        <div className="sr-scroll-table sr-verdicts"><table><thead><tr><th>Dataset</th><th>Decision and coverage</th><th>Full IC change</th><th>Liquid change</th><th>Positive years</th></tr></thead>
          <tbody>{d.verdicts.map(item=><tr key={item.dataset}><td>{item.dataset}</td><td>{item.decision}<small>{item.coverage}</small></td><td>{item.full}</td><td>{item.liquid}</td><td>{item.years}</td></tr>)}</tbody>
        </table></div>
      </Panel>
      <div className="sr-grid-two">
        <Panel title="What did not work">
          <ul className="sr-findings">
            <li>In the archived replay, No-Change averaged {inr(r.reference_mae)} absolute rupee error. The lowest model error was {inr(r.lowest_model_mae)}. <InfoTip source={archive} label="Archived rupee error" definition="Mean absolute difference from saved realized close, 2024–2026 replay." asOf="2026"/></li>
            <li>T1 single-stock direction matched {pct(r.direction_score)} of outcomes versus a {pct(r.direction_base)} base rate, a gap of {signed(r.direction_score-r.direction_base,' pp')}. <InfoTip source={walk} label="Direction comparison" definition="Saved pooled full-universe direction result and base rate, 2020–2026."/></li>
            <li>Excess-event calibration skill was {fixed(r.calibration_skill,3)}. A negative score means worse squared error than the constant reference. <InfoTip source={walk} label="Calibration skill" definition="One minus the ratio of model to constant-reference squared probability error."/></li>
            <li>{r.early_configurations} candidate and control configurations were evaluated. {r.late_choice ? 'The early screen advanced one configuration.' : 'No configuration earned a late comparison or adoption.'} <InfoTip source="results/dataset_experiments/early_selection.json" label="Unused-data selection" definition="Preregistered early comparison with shuffled controls and two cohorts." asOf="2023"/></li>
          </ul>
        </Panel>
        <Panel title="Audit and repairs" tools={<InfoTip source="FIX_REPORT.md" label="Repair verdicts" definition="Fixed and partial counts from the completed repair report."/>}>
          <div className="sr-audit-totals"><Pill>{d.audit.findings} findings</Pill><Pill>{d.audit.fixed} fixed</Pill><Pill>{d.audit.partial} partial</Pill></div>
          <ul className="sr-findings">{d.audit.open_items.map(item=><li key={item}>{item}</li>)}</ul>
          <div className="sr-info-prose">{count(d.actions.total)} extreme nominal outcomes were catalogued. The vendor and panel liquid lists were compared on {count(d.liquidity.vendor_comparison_days)} sessions. <InfoTip source="results/dataset_experiments/diagnostic_actions.json" definition="Nominal outcome outliers in the canonical label audit."/></div>
        </Panel>
      </div>
      {d.refresh&&<Panel title="Refresh log" sub="Recent attempts and published sessions">
        {d.refresh.attempts.length?<div className="sr-scroll-table"><table>
          <thead><tr><th>Date</th><th>Status</th><th>Sessions added</th><th>Notes</th></tr></thead>
          <tbody>{d.refresh.attempts.map((run,i)=><tr key={(run.time??'')+i}><td>{day(run.time)}</td>
            <td>{run.status.replaceAll('_',' ')}</td><td>{count(run.sessions_added)}</td>
            <td>{run.reason??'—'}{run.rejected.map(row=><small key={row.date}>{day(row.date)} · {row.reasons.join('. ')}</small>)}</td></tr>)}</tbody>
        </table></div>:<p>No saved refresh attempts.</p>}
      </Panel>}
      <Panel title="Known limits">
        <ul className="sr-findings">
          <li>The application reads dated local snapshots. The observation date and freshness state are displayed together.</li>
          <li>Nominal basket comparisons use saved closes without execution costs or verified fills. Adjusted-open studies also lack verified fills.</li>
          <li>Liquid membership varies by session. Research coverage begins at the first saved score date. The archived prediction tape has separate eligibility limits.</li>
          <li>Risk intervals use the much smaller pilot price history and appear with their actual reference dates.</li>
        </ul>
        <Explain label="Glossary"><dl className="sr-glossary">{glossary.map(([term,definition])=><div key={term}><dt>{term}</dt><dd>{definition}</dd></div>)}</dl></Explain>
      </Panel>
    </>}
    <RiskEvidence mode="methodology"/>
  </>
}
