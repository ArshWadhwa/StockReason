import { useState } from 'react'
import { ArrowRight } from 'lucide-react'
import { cleanName, count, fixed, pct, rank, valid } from '../format'
import { href } from '../paths'
import { median } from '../quantMetrics'
import type { Row } from '../selectors'
import type { Cohort } from '../types'
import { Link } from '../ui'
import { ForecastMetric } from './ForecastMetric'
import { WidgetHeading } from './WidgetHeading'

type Props = {
  cohort: Cohort
  rows: Row[]
  onSelectStock: (symbol: string) => void
}

type Forecast = { row: Row; value: number }
type Band = { label: string; min: number; max: number }

const overnightBands: Band[] = [
  { label: '<0.5%', min: 0, max: 0.005 },
  { label: '0.5–0.75', min: 0.005, max: 0.0075 },
  { label: '0.75–1', min: 0.0075, max: 0.01 },
  { label: '1–1.25', min: 0.01, max: 0.0125 },
  { label: '1.25–1.5', min: 0.0125, max: 0.015 },
  { label: '≥1.5%', min: 0.015, max: Infinity },
]
const deliveryBands: Band[] = [
  { label: '<25%', min: 0, max: 0.25 },
  { label: '25–<50%', min: 0.25, max: 0.5 },
  { label: '≥50%', min: 0.5, max: Infinity },
]

function distribution(forecasts: Forecast[], bands: Band[]) {
  return bands.map(({ label, min, max }) => {
    const matches = forecasts.filter(({ value }) => value >= min && value < max)
    return { label, matches, share: forecasts.length ? matches.length / forecasts.length * 100 : 0 }
  })
}

function ForecastSelection({
  band,
  format,
  onSelectStock,
}: {
  band: ReturnType<typeof distribution>[number]
  format: (value: number) => string
  onSelectStock: Props['onSelectStock']
}) {
  const [open, setOpen] = useState(false)
  return (
    <div className="sr-popover-wrap">
      <button type="button" className="sr-foot-link" onClick={() => setOpen((value) => !value)}
        disabled={!band.matches.length} aria-expanded={open && band.matches.length > 0}>
        {count(band.matches.length)} listings
      </button>
      {open && band.matches.length > 0 && (
        <div className="sr-popover-panel sr-forecast-popover" role="group" aria-label="Stocks in selected forecast range"
          onKeyDown={(event) => { if (event.key === 'Escape') setOpen(false) }}>
          <strong>{band.label}</strong>
          {band.matches.slice(0, 5).map(({ row, value }) => (
            <button key={row.symbol} type="button" className="sr-delivery-row"
              aria-label={`Inspect ${row.symbol} forecasts`} onClick={() => {
                onSelectStock(row.symbol)
                setOpen(false)
              }}>
              <strong>{row.symbol}</strong>
              <span className="sr-tabular">{format(value)}</span>
            </button>
          ))}
        </div>
      )}
    </div>
  )
}

const overnightValue = (value: number) => `±${fixed(value * 100, 2)}%/day`

export function PredictionCoverageCards({ cohort, rows, onSelectStock }: Props) {
  const [overnightSelection, selectOvernight] = useState<number>()
  const [deliverySelection, selectDelivery] = useState(2)
  const eligible = rows.filter((row) => !row.volatility_warning)
  const overnight = eligible.flatMap((row) =>
    valid(row.overnight_volatility) ? [{ row, value: row.overnight_volatility }] : [],
  )
  const delivery = eligible.flatMap((row) =>
    valid(row.settlement_delivery_probability) ? [{ row, value: row.settlement_delivery_probability }] : [],
  )
  const ranked = eligible.filter((row) => valid(row.rank)).sort((a, b) => a.rank - b.rank)
  const leader = ranked[0]
  const overnightMedian = median(overnight.map(({ value }) => value))
  const deliveryMedian = median(delivery.map(({ value }) => value))
  const overnightDistribution = distribution(overnight, overnightBands)
  const activeOvernight = overnightSelection ?? overnightDistribution.reduce(
    (largest, band, index) => band.matches.length > overnightDistribution[largest].matches.length ? index : largest,
    0,
  )
  const maxOvernightShare = Math.max(1, ...overnightDistribution.map((band) => band.share))
  const deliveryDistribution = distribution(delivery, deliveryBands)

  return (
    <>
      <article className="sr-ed-card sr-ed-overnight" aria-label="Overnight Swing Volatility">
        <WidgetHeading line1="OVERNIGHT SWING" line2="VOLATILITY" right={<span className="sr-ed-subline">21D</span>} />
        <div className="sr-ed-metric-band">
          <ForecastMetric value={overnightMedian === null ? null : overnightValue(overnightMedian)} />
          <div className="sr-ed-subline">Median expected overnight move · {count(overnight.length)} listings</div>
        </div>
        <div className="sr-ed-chart-area">
          {overnight.length ? (
            <div className="sr-vol-bars" role="group" aria-label="Predicted overnight volatility distribution">
              {overnightDistribution.map((band, index) => {
                const active = activeOvernight === index
                return (
                  <button key={band.label} type="button" className={`sr-vol-col${active ? ' active' : ''}`}
                    aria-pressed={active}
                    aria-label={`${band.label} overnight volatility: ${count(band.matches.length)} listings`}
                    onClick={() => selectOvernight(index)}>
                    <span className="sr-vol-pct">{Math.round(band.share)}%</span>
                    <span className="sr-vol-track">
                      <span className="sr-vol-bar" style={{ height: `${band.share / maxOvernightShare * 100}%` }} />
                    </span>
                    <span className="sr-vol-lbl">{band.label}</span>
                  </button>
                )
              })}
            </div>
          ) : <div className="sr-ed-subline">No overnight forecasts in this snapshot.</div>}
        </div>
        <div className="sr-foot-action">
          <ForecastSelection key={activeOvernight} band={overnightDistribution[activeOvernight]}
            format={overnightValue} onSelectStock={onSelectStock} />
          <Link href={href('/stocks', { universe: cohort, view: 'Risk' })} className="sr-foot-link">
            Screener <ArrowRight size={12} />
          </Link>
        </div>
      </article>

      <article className="sr-ed-card sr-ed-settlement" aria-label="Settlement Delivery">
        <WidgetHeading line1="SETTLEMENT" line2="DELIVERY" right={<span className="sr-ed-subline">21D probability</span>} />
        <div className="sr-ed-metric-band">
          <ForecastMetric value={deliveryMedian === null ? null : `${fixed(deliveryMedian * 100, 1)}%`} />
          <div className="sr-ed-subline">Median probability of high delivery share · {count(delivery.length)} listings</div>
        </div>
        <div className="sr-ed-chart-area">
          {delivery.length ? (
            <div className="sr-delivery-forecast-bands" role="group" aria-label="High-delivery probability distribution">
              {deliveryDistribution.map((band, index) => (
                <button key={band.label} type="button" className="sr-delivery-forecast-band"
                  aria-pressed={index === deliverySelection}
                  aria-label={`${band.label} predicted high-delivery probability: ${count(band.matches.length)} listings`}
                  onClick={() => selectDelivery(index)}>
                  <span>{band.label}</span>
                  <span className="sr-delivery-forecast-track" aria-hidden="true">
                    <span style={{ width: `${band.share}%` }} />
                  </span>
                  <strong className="sr-tabular">{fixed(band.share, 1)}%</strong>
                </button>
              ))}
            </div>
          ) : <div className="sr-ed-subline">No settlement delivery forecasts in this snapshot.</div>}
        </div>
        <div className="sr-foot-action">
          <ForecastSelection key={deliverySelection} band={deliveryDistribution[deliverySelection]}
            format={(value) => pct(value)} onSelectStock={onSelectStock} />
          <Link href={href('/stocks', { universe: cohort, view: 'Activity', minDelProb: '0.5' })} className="sr-foot-link">
            ≥50% in Screener <ArrowRight size={12} />
          </Link>
        </div>
      </article>

      <article className="sr-ed-card sr-ed-ranking" aria-label="Broad Return Ranking">
        <WidgetHeading line1="BROAD RETURN" line2="RANKING" right={<span className="sr-ed-subline">21D</span>} />
        <div className="sr-ed-metric-band">
          <span className="sr-hero-num sr-rank-leader">{leader?.symbol ?? '—'}</span>
          <div className="sr-ed-subline">{leader ? `${rank(leader.rank)} in this universe · ${count(ranked.length)} ranked listings` : 'No eligible model ranks in this snapshot'}</div>
        </div>
        <div className="sr-ed-chart-area">
          <div className="sr-forecast-leaders" aria-label="Highest model-ranked stocks">
            {ranked.slice(0, 4).map((row) => (
              <button key={row.symbol} type="button" className="sr-delivery-row"
                title={row.name ? cleanName(row.name) : row.symbol}
                aria-label={`Inspect ${row.symbol} forecasts`}
                onClick={() => onSelectStock(row.symbol)}>
                <span className="sr-ed-subline sr-tabular">{rank(row.rank)}</span>
                <strong>{row.symbol}</strong>
                <ArrowRight size={14} aria-hidden="true" />
              </button>
            ))}
          </div>
        </div>
        <div className="sr-foot-action">
          <span className="sr-foot-meta">Relative return rank</span>
          <Link href={href('/stocks', { universe: cohort })} className="sr-foot-link">
            Rankings <ArrowRight size={12} />
          </Link>
        </div>
      </article>
    </>
  )
}
