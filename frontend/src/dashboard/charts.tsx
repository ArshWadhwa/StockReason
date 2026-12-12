import {useId, useMemo, useState} from 'react'
import {count, day, fixed, inr, pct, valid} from './format'
import {Empty, Missing} from './ui'
import type {Price, RankHistory, Value} from './types'

export type BarEntry={label:string; values:Value[]}
export function Bars({rows, names, label, mode='decimal', mean}:{
  rows:BarEntry[]; names:string[]; label:string; mode?:'count'|'percent'|'decimal'; mean?:Value
}) {
  const id=useId().replaceAll(':','')
  const [selected,setSelected]=useState<{key:string;text:string}|null>(null)
  const values=rows.flatMap(r=>r.values).filter(valid)
  if (!values.length) return <Empty title="No chart values" detail="The selected series has no comparable observations."/>
  const metrics=valid(mean)?[...values,mean]:values
  const lo=Math.min(0,...metrics)
  const hi=Math.max(0,...metrics)
  const step=(hi-lo || 1)/4
  const bottom=204, top=24, left=54, right=674
  const y=(value:number)=>bottom-(value-lo)/(hi-lo||1)*(bottom-top)
  const group=(right-left)/rows.length
  const thickness=Math.min(38,group/(names.length+1))
  const format=mode==='percent'?pct:mode==='count'?count:(a:number)=>fixed(a,3)
  return <div className="sr-chart">
    <svg className="sr-bars" viewBox="0 0 704 247" role="img" aria-label={label}>
      <defs><pattern id={id} width="6" height="6" patternUnits="userSpaceOnUse"><path d="M-2 2L2 -2M0 6L6 0M4 8L8 4" className="sr-hatch"/></pattern></defs>
      {[0,1,2,3,4].map(i=>{
        const v=lo+step*i
        return <g key={i}><line x1={left} x2={right} y1={y(v)} y2={y(v)} className="sr-grid"/><text x={left-9} y={y(v)+4} textAnchor="end">{format(v)}</text></g>
      })}
      <line x1={left} x2={right} y1={y(0)} y2={y(0)} className="sr-zero"/>
      {rows.map(({label:groupLabel,values:series},index)=><g key={groupLabel}>
        {series.map((value,j)=>{
          const x=left+group*(index+.5)+(j-(names.length-1)/2)*thickness-(thickness-3)/2
          const key=groupLabel+j
          const message=groupLabel+' · '+names[j]+' · '+(valid(value)?format(value):'Unavailable')
          return valid(value) && <g key={key} tabIndex={0} role="img" aria-label={message}
            onMouseEnter={()=>setSelected({key,text:message})} onMouseLeave={()=>setSelected(null)}
            onFocus={()=>setSelected({key,text:message})} onBlur={()=>setSelected(null)}>
            <title>{message}</title>
            <rect x={x} y={Math.min(y(value),y(0))} width={thickness-3} height={Math.max(1,Math.abs(y(value)-y(0)))} className={j===0?'sr-bar-primary':'sr-bar-secondary'}/>
            {j>0&&<rect x={x} y={Math.min(y(value),y(0))} width={thickness-3} height={Math.max(1,Math.abs(y(value)-y(0)))} fill={'url(#'+id+')'}/>}
          </g>
        })}
        <text x={left+group*(index+.5)} y={bottom+22} textAnchor="middle">{groupLabel}</text>
      </g>)}
      {valid(mean)&&<line x1={left} x2={right} y1={y(mean)} y2={y(mean)} className="sr-mean"><title>Selected cohort mean {format(mean)}</title></line>}
    </svg>
    <div className="sr-chart-key">{names.map((name,i)=><span key={name}><i className={i?'sr-swatch striped':'sr-swatch'}/>{name}</span>)}{valid(mean)&&<span><i className="sr-mean-key"/>Selected cohort mean {format(mean)}</span>}
      <output aria-live="polite">{selected?.text}</output></div>
  </div>
}

export function QuintileDistribution({counts}:{counts:number[]}) {
  const total=counts.reduce((a,b)=>a+b,0)
  if(!total)return <Empty title="No scored names in this cohort"/>
  return <div className="sr-quint-distribution" role="img" aria-label={counts.map((n,i)=>'Q'+(i+1)+' '+n+' names').join(', ')}>
    <div className="sr-stacked" aria-hidden="true">{counts.map((n,i)=><span className={'q'+(i+1)} key={i} style={{width:100*n/total+'%'}}/>)}</div>
    <div className="sr-quint-labels">{counts.map((n,i)=><div key={i}><span>Q{i+1}</span><b>{count(n)}</b></div>)}</div>
  </div>
}

export function Strip({values,bins=20}:{values:number[];bins?:number}) {
  const counts=Array.from({length:bins},()=>0)
  for(const value of values) counts[Math.min(bins-1, Math.max(0,Math.ceil(value/100*bins)-1))]++
  if(!values.length) return <Missing reason="No percentile values match the active filters."/>
  const max=Math.max(1,...counts)
  return <div className="sr-strip" role="img" aria-label="Histogram of ranked percentiles from lowest to highest">
    {counts.map((n,i)=><span key={i} title={Math.floor(i*100/bins)+'–'+Math.floor((i+1)*100/bins)+': '+count(n)} style={{height:100*n/max+'%'}}/>)}
  </div>
}

function timestamp(value:string) {return Date.parse(value+'T00:00:00Z')}
export function PriceRankChart({prices, ranks, label}:{prices:Price[];ranks:RankHistory[];label:string}) {
  const [active,setActive]=useState<number|null>(null)
  const dates=useMemo(()=>[...new Set([...prices.map(p=>p.date),...ranks.map(p=>p.date)])].sort(),[prices,ranks])
  if(!dates.length)return <Empty title="No saved series for this window"/>
  const first=timestamp(dates[0]), last=timestamp(dates[dates.length-1])
  const x=(s:string)=>58+610*(timestamp(s)-first)/Math.max(1,last-first)
  const lo=Math.min(...prices.map(p=>p.close)),hi=Math.max(...prices.map(p=>p.close))
  const priceY=(n:number)=>160-126*(hi===lo?.5:(n-lo)/(hi-lo))
  const rankY=(n:number)=>230-.48*n
  const current=dates[Math.min(active??dates.length-1,dates.length-1)]
  const focusPrice=prices.find(p=>p.date===current)
  const focusRank=ranks.find(p=>p.date===current)
  const axis=dates.filter((_,i)=>i===0||i===dates.length-1||i===Math.floor(dates.length/2))
  return <div className="sr-chart sr-series">
    <div className="sr-series-readout"><b>{day(current)}</b><span>Adjusted close <strong>{focusPrice?inr(focusPrice.close):<Missing reason="No price observation on this date."/>}</strong></span><span>Rank percentile <strong>{focusRank?fixed(focusRank.percentile,1):<Missing reason="No saved rebalance rank on this date."/>}</strong></span></div>
    <svg viewBox="0 0 704 264" role="img" aria-label={label} onPointerMove={event=>{
      const rect=event.currentTarget.getBoundingClientRect()
      const fraction=Math.max(0,Math.min(1,((event.clientX-rect.left)/rect.width*704-58)/610))
      const requested=first+fraction*(last-first)
      let lo=0, hi=dates.length-1
      while(lo<hi){const mid=(lo+hi)>>1;if(timestamp(dates[mid])<requested)lo=mid+1;else hi=mid}
      if(lo && requested-timestamp(dates[lo-1])<timestamp(dates[lo])-requested)lo--
      setActive(lo)
    }}>
      {prices.length>0&&[0,.5,1].map(t=><g key={t}><line x1={58} x2={668} y1={160-126*t} y2={160-126*t} className="sr-grid"/><text x={50} y={164-126*t} textAnchor="end">{count(lo+(hi-lo)*t)}</text></g>)}
      <line x1={58} x2={668} y1={181} y2={181} className="sr-grid"/><line x1={58} x2={668} y1={230} y2={230} className="sr-grid"/>
      <text x={50} y={186} textAnchor="end">100</text><text x={50} y={233} textAnchor="end">0</text>
      {prices.length>0&&<polyline className="sr-price-line" points={prices.map(p=>x(p.date)+','+priceY(p.close)).join(' ')}/>}
      {ranks.length>0&&<><polyline className="sr-rank-line" points={ranks.map(p=>x(p.date)+','+rankY(p.percentile)).join(' ')}/>{ranks.map(p=><circle key={p.date} cx={x(p.date)} cy={rankY(p.percentile)} r={2.3} className="sr-rank-marker"/>)}</>}
      <line x1={x(current)} x2={x(current)} y1={24} y2={231} className="sr-mean"/>
      {focusPrice&&<circle cx={x(current)} cy={priceY(focusPrice.close)} r={4} className="sr-rank-marker"/>}
      {axis.map(s=><text key={s} x={x(s)} y={251} textAnchor={s===dates[0]?'start':s===dates[dates.length-1]?'end':'middle'}>{day(s)}</text>)}
    </svg>
    <label className="sr-scrubber"><span>Inspect date</span><input type="range" min={0} max={dates.length-1} value={Math.min(active??dates.length-1,dates.length-1)} onChange={e=>setActive(Number(e.target.value))} aria-valuetext={day(current)}/></label>
  </div>
}

export function RankTrace({points}:{points:RankHistory[]}) {
  if(!points.length)return <Empty title="No comparable rank history" detail="The selected cohort has no observations for this symbol."/>
  const first=timestamp(points[0].date),last=timestamp(points[points.length-1].date)
  const x=(d:string)=>42+612*(timestamp(d)-first)/Math.max(1,last-first)
  const y=(n:number)=>138-n*1.08
  return <svg className="sr-trace" viewBox="0 0 704 174" role="img" aria-label="Rank percentile at saved observation dates">
    {[0,25,50,75,100].map(n=><g key={n}><line className="sr-grid" x1={42} x2={654} y1={y(n)} y2={y(n)}/><text x={35} y={y(n)+4} textAnchor="end">{n}</text></g>)}
    <polyline className="sr-rank-line" points={points.map(p=>x(p.date)+','+y(p.percentile)).join(' ')}/>
    {points.map(p=><circle key={p.date} cx={x(p.date)} cy={y(p.percentile)} r={2.5} className="sr-rank-marker"><title>{day(p.date)} · rank {p.rank} of {p.size} · {fixed(p.percentile,1)}</title></circle>)}
    <text x={42} y={161}>{day(points[0].date)}</text><text x={654} y={161} textAnchor="end">{day(points[points.length-1].date)}</text>
  </svg>
}
