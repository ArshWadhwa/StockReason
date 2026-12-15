import { ArrowUpRight } from 'lucide-react'
import { Link } from '../ui'
import { InfoPopover } from '../shared'
import { change, count, valid } from '../format'
import { percent } from '../quantMetrics'
import { href } from '../paths'
import type { Cohort } from '../types'

type MarketRiskOutlookProps = {
  cohort: Cohort
  medianDailyRms: number | null
  medianDownside: number | null
  severeFloorCount: number
  coverage: number | null | undefined
  lowCostCount: number
  midCostCount: number
  highCostCount: number
  totalCount: number
  breakoutCount: number
}

export function MarketRiskOutlookWidget({
  cohort,
  medianDailyRms,
  medianDownside,
  severeFloorCount,
  coverage,
  lowCostCount,
  midCostCount,
  highCostCount,
  totalCount,
  breakoutCount,
}: MarketRiskOutlookProps) {
  const scoredCost = Math.max(1, lowCostCount + midCostCount + highCostCount)
  const elevatedLiquidityCount = midCostCount + highCostCount
  const elevatedLiquidityPct = ((elevatedLiquidityCount / scoredCost) * 100).toFixed(1)

  return (
    <article className="sr-widget sr-span-7 sr-outlook-widget" aria-label="Market Risk Outlook">
      <div className="sr-widget-head">
        <div>
          <h2 className="sr-widget-title">Market Risk Outlook</h2>
          <p className="sr-widget-sub">
            21-session cross-sectional risk posture across {count(totalCount)} eligible listings
          </p>
        </div>
        <Link
          href={href('/stocks', { universe: cohort, view: 'Risk' })}
          className="sr-icon-link"
          aria-label="Open Risk Screener"
        >
          <ArrowUpRight size={15} />
        </Link>
      </div>

      <div className="sr-outlook-hero-row">
        <div className="sr-outlook-primary">
          <div className="sr-metric-label">
            <span>Median expected daily RMS variability</span>
            <InfoPopover term="daily_rms_return" />
          </div>
          <div className="sr-metric-xl">
            {medianDailyRms === null ? '—' : `±${percent(medianDailyRms * 100)}`}
          </div>
          <p className="sr-metric-note">
            Root-mean-square daily variability scale; not a guaranteed symmetric daily range.
          </p>
        </div>

        <div className="sr-outlook-secondary">
          <div className="sr-metric-label">
            <span>Median 21-session downside (10th pct)</span>
            <InfoPopover term="raw_return_floor" />
          </div>
          <div className="sr-metric-lg" style={{ color: 'var(--danger)' }}>
            {change(medianDownside) ?? '—'}
          </div>
          <p className="sr-metric-note">
            {count(severeFloorCount)} listings worse than −15%
            {valid(coverage) ? ` · ${percent(coverage * 100)} historical coverage (forward-validated)` : ''}
          </p>
        </div>
      </div>

      <div className="sr-outlook-bottom-grid">
        <div className="sr-outlook-subblock">
          <div className="sr-subblock-head">
            <span>Elevated liquidity-impact probability</span>
            <strong className="sr-tabular">
              {count(elevatedLiquidityCount)} ({elevatedLiquidityPct}%)
            </strong>
          </div>
          <div className="sr-seg-bar" role="img" aria-label="Liquidity-impact probability distribution">
            <span
              className="sr-seg-low"
              style={{ flex: lowCostCount || 1 }}
              title={`Low liquidity impact: ${count(lowCostCount)}`}
            />
            <span
              className="sr-seg-mid"
              style={{ flex: midCostCount || 0.2 }}
              title={`Medium liquidity impact: ${count(midCostCount)}`}
            />
            <span
              className="sr-seg-high"
              style={{ flex: highCostCount || 0.1 }}
              title={`High liquidity impact: ${count(highCostCount)}`}
            />
          </div>
          <div className="sr-seg-legend">
            <span>
              <i className="dot low" /> Low {count(lowCostCount)}
            </span>
            <span>
              <i className="dot mid" /> Medium {count(midCostCount)}
            </span>
            <span>
              <i className="dot high" /> High {count(highCostCount)}
            </span>
          </div>
        </div>

        <Link
          href={href('/stocks', { universe: cohort, preset: 'volume', view: 'Activity' })}
          className="sr-outlook-action-box"
        >
          <div className="sr-subblock-head">
            <span>Delivery breakout watch</span>
            <ArrowUpRight size={14} />
          </div>
          <div className="sr-breakout-row">
            <strong className="sr-tabular">{count(breakoutCount)}</strong>
            <span className="sr-status-pill warn">High vol · Low delivery prob</span>
          </div>
        </Link>
      </div>
    </article>
  )
}
