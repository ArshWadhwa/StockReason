import { useMemo } from 'react'
import { ArrowUpRight } from 'lucide-react'
import { Link } from '../ui'
import { count, rank, valid, volumeMultiple } from '../format'
import { median } from '../quantMetrics'
import { href } from '../paths'
import type { Row } from '../selectors'
import type { Cohort } from '../types'
import { WidgetHeading } from './WidgetHeading'

export function DeliveryActivityWidget({
  cohort,
  rows,
  onSelectStock,
}: {
  cohort: Cohort
  rows: Row[]
  onSelectStock: (symbol: string) => void
}) {
  const { flagged, medianDelivProb, covered } = useMemo(() => {
    const validDeliv = rows.filter((r) => !r.volatility_warning && valid(r.settlement_delivery_probability))
    const med = median(validDeliv.map((r) => r.settlement_delivery_probability!))
    const covered = validDeliv.filter((r) => r.breakout_watch != null).length
    const watchList = rows
      .filter((r) => r.breakout_watch && !r.volatility_warning)
      .sort((a, b) => (b.volume_ratio ?? 0) - (a.volume_ratio ?? 0))
    return { flagged: watchList, medianDelivProb: med, covered }
  }, [rows])

  return (
    <article className="sr-card sr-delivery-card" aria-label="Delivery and Trading Activity">
      <WidgetHeading
        line1="DELIVERY & TRADING"
        line2="ACTIVITY"
        right={
          <Link href={href('/stocks', { universe: cohort, view: 'Activity' })} className="sr-icon-btn" aria-label="Open Activity Screener">
            <ArrowUpRight size={15} />
          </Link>
        }
      />

      <div style={{ display: 'flex', alignItems: 'baseline', gap: 12, flexWrap: 'wrap' }}>
        <span className="sr-hero-num">{covered ? count(flagged.length) : '—'}</span>
        <div className="sr-ed-subline">
          volume alerts
          {medianDelivProb !== null && ` · ${(medianDelivProb * 100).toFixed(0)}% cohort median`}
        </div>
      </div>

      <div className="sr-delivery-rows">
        {flagged.slice(0, 4).map((r) => {
          const delivProb = valid(r.settlement_delivery_probability)
            ? `${(r.settlement_delivery_probability * 100).toFixed(0)}%`
            : '—'
          const obsDeliv = valid(r.delivery_pct) ? `Observed ${r.delivery_pct.toFixed(0)}% deliv` : ''
          return (
            <button
              key={r.symbol}
              type="button"
              className="sr-delivery-row"
              onClick={() => onSelectStock(r.symbol)}
            >
              <div style={{ minWidth: 0 }}>
                <strong style={{ fontSize: 13 }}>{r.symbol}</strong>
                <span className="sr-ed-subline" style={{ marginLeft: 8 }} title="Observed NSE settlement delivery share">
                  {rank(r.rank)} {obsDeliv && `· ${obsDeliv}`}
                </span>
              </div>
              <span className="sr-tabular" style={{ fontSize: 12.5, fontWeight: 700 }} title="Volume multiple vs 20-day average">
                {valid(r.volume_ratio) ? `${volumeMultiple(r.volume_ratio, 1)} vol` : '—'}
              </span>
              <span
                className="sr-tabular"
                style={{ fontSize: 12, color: 'var(--sr-muted-delivery)' }}
                title="Predicted probability of high settlement delivery share (next 21 trading days)"
              >
                {delivProb} high-deliv prob
              </span>
            </button>
          )
        })}
        {flagged.length === 0 && (
          <div className="sr-ed-subline">{covered
            ? `No volume alerts among ${count(covered)} covered listings.`
            : 'Verified volume and delivery forecasts are required to calculate alerts.'}</div>
        )}
      </div>

      <div className="sr-foot-action">
        <span className="sr-foot-meta">Descriptive settlement metric · not institutional flow</span>
        <Link href={href('/stocks', { universe: cohort, view: 'Activity' })} className="sr-foot-link">
          Activity <ArrowUpRight size={12} />
        </Link>
      </div>
    </article>
  )
}
