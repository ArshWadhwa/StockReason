import { count } from '../format'
import type { FunnelStage } from './screenerFilters'

interface FilterImpactStripProps {
  stages: FunnelStage[]
  visible: boolean
}

export function FilterImpactStrip({ stages, visible }: FilterImpactStripProps) {
  if (!visible || stages.length === 0) return null
  const maxCount = Math.max(1, stages[0]?.count ?? 1)

  return (
    <section className="sc-funnel-card" aria-label="Screening Results Funnel">
      <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 12, flexWrap: 'wrap' }}>
        <h2 className="sc-whead-title" style={{ flexDirection: 'row', gap: 6, fontSize: 12.5 }}>
          <span className="sc-whead-l1">SCREENING</span>
          <span className="sc-whead-l2">RESULTS</span>
        </h2>
        <span style={{ fontSize: 11.5, color: 'var(--sc-muted-white)' }}>
          Sequential filter impact (criteria can overlap; evaluated left to right)
        </span>
      </div>

      <div className="sc-funnel-stages">
        {stages.map((st, idx) => {
          const pct = Math.max(2, Math.round((st.count / maxCount) * 100))
          return (
            <div key={st.id} className="sc-funnel-stage" title={st.description}>
              <div style={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', gap: 6 }}>
                <span style={{ fontSize: 11, color: 'var(--sc-muted-white)', fontWeight: 600 }}>
                  {idx + 1}. {st.label}
                </span>
                <span style={{ fontSize: 14, fontWeight: 700, fontVariantNumeric: 'tabular-nums' }}>
                  {count(st.count)}
                </span>
              </div>
              <div className="sc-funnel-bar-bg">
                <div
                  className="sc-funnel-bar-fill"
                  style={{ width: `${pct}%`, background: st.color }}
                />
              </div>
            </div>
          )
        })}
      </div>
    </section>
  )
}
