import {RiskModules, RiskEvidence} from './RiskModules'
import {Bars} from './charts'
import {useData} from './client'
import {cohortName, count, day, pct} from './format'
import {Empty, ErrorState, InfoTip, Kpi, Link, Loading, PageTitle, Panel, SessionNote} from './ui'
import {stockPath, useDashboard} from './context'
import type {Risk as RiskData,RiskRow} from './types'

function VolNames({title,rows}:{title:string;rows:RiskRow[]}) {
  return <Panel title={title} tools={<InfoTip field="vol_20d" label="Current realized volatility"/>}>
    {!rows.length?<Empty title="No saved volatility observations"/>:<div className="sr-scroll-table"><table>
      <thead><tr><th>Symbol</th><th>Current realized vol.</th><th>Percentile</th></tr></thead><tbody>
        {rows.map(p=><tr key={p.symbol}><td><Link className="sr-ticker" href={stockPath(p.symbol)} title={p.name??undefined}>{p.symbol}</Link></td><td>{pct(p.vol_20d)}</td><td>{pct(p.vol_20d_percentile,1)}</td></tr>)}
      </tbody>
    </table></div>}
  </Panel>
}
export default function Risk() {
  const {cohort}=useDashboard()
  const {value,error,retry}=useData<RiskData>('/risk?cohort='+cohort)
  const data=value?.data
  const top=data?.values[Math.floor((data.values.length-1)*.95)] ?? 0
  const bins=Array.from({length:9},(_,i)=>({label:i===8?'≥'+Math.round(top*100)+'%':Math.round(i*top*100/8)+'%',values:[0]}))
  if(top>0)for(const n of data?.values??[])bins[Math.min(8,Math.floor(n/top*8))].values[0]++
  return <>
    <PageTitle title="Risk profile" sub="Trailing variability in the selected universe, with separately dated pilot intervals.">{value&&<SessionNote asOf={value.as_of} label={cohortName(cohort)}/>}</PageTitle>
    {error?<ErrorState message={error} retry={retry}/>:!data?<Loading/>:<>
      <div className="sr-kpi-grid">
        <Kpi label="Calm" value={count(data.bands.calm)} sub={'At or below the '+data.thresholds[0]+'th percentile'} info={<InfoTip field="vol_20d" label="Calm realized volatility band"/>}/>
        <Kpi label="Normal" value={count(data.bands.normal)} sub={'Above '+data.thresholds[0]+'th through '+data.thresholds[1]+'th percentile'} info={<InfoTip field="vol_20d" label="Normal realized volatility band"/>}/>
        <Kpi label="High" value={count(data.bands.high)} sub={'Above the '+data.thresholds[1]+'th percentile'} info={<InfoTip field="vol_20d" label="High realized volatility band"/>}/>
        <Kpi label="No observation" value={count(data.bands.unavailable)} sub="Excluded from the distribution" info={<InfoTip field="vol_20d" label="Unavailable volatility values"/>}/>
      </div>
      <Panel title="Current realized volatility" sub="Stock counts by annualized trailing 20-day volatility. The last bin groups observations at or above the 95th percentile of the displayed values."
        tools={<InfoTip field="vol_20d" label="Trailing realized volatility distribution"/>}>
        {data.values.length&&top>0?<Bars rows={bins} label="Distribution of annualized trailing realized volatility" names={['Scored stocks']} mode="count"/>:<Empty title="No comparable distribution"/>}
      </Panel>
      <div className="sr-grid-two"><VolNames title="Lowest realized volatility" rows={data.lowest}/><VolNames title="Highest realized volatility" rows={data.highest}/></div>
      <Panel title="Pilot 21-session intervals" sub={count(data.intervals.length)+' of '+count(data.pilot_size)+' pilot symbols have a saved eligible interval. Each row carries its reference date.'}
        tools={<InfoTip field="interval" label="Archived pilot interval" asOf={data.intervals[0]?.as_of}/>}>
        {!data.intervals.length?<Empty title="Intervals unavailable" detail="No eligible calibrated intervals in the saved pilot."/>:<div className="sr-scroll-table"><table>
          <thead><tr><th>Symbol</th><th>Reference date</th><th>Horizon</th><th>Return interval</th><th>Nominal coverage</th><th>Observed coverage</th></tr></thead>
          <tbody>{data.intervals.map(v=><tr key={v.symbol}><td><Link href={stockPath(v.symbol)} className="sr-ticker">{v.symbol}</Link></td><td>{day(v.as_of)}</td><td>{v.horizon} sessions</td><td>{pct(v.lower)} to {pct(v.upper)}</td><td>{pct(v.nominal_coverage)}</td><td>{pct(v.observed_coverage)}</td></tr>)}</tbody>
        </table></div>}
      </Panel>
    </>}
    <RiskModules/>
    <RiskEvidence mode="portfolio"/>
  </>
}
