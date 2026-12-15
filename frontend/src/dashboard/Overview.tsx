import { useState } from 'react'
import { ArrowRight } from 'lucide-react'
import { useData } from './client'
import { useDashboard } from './context'
import { count, valid } from './format'
import { href } from './paths'
import { usePortfolioExposure } from './portfolioExposure'
import type { Pulse } from './predictionTypes'
import { median } from './quantMetrics'
import { filterRows } from './selectors'
import { State } from './shared'
import { Link } from './ui'
import { useRows } from './useRows'
import './overview/overview.css'
import { BenchmarkDottedCardsWidget } from './overview/BenchmarkDottedCardsWidget'
import { DeliveryActivityWidget } from './overview/DeliveryActivityWidget'
import { EditorialAnalyticsPanels } from './overview/EditorialAnalyticsPanels'
import { ModelTrackRecordWidget } from './overview/ModelTrackRecordWidget'
import { MyStocksWidget } from './overview/MyStocksWidget'
import { NeedsAttentionWidget } from './overview/NeedsAttentionWidget'
import { PositionExposureWidget } from './overview/PositionExposureWidget'
import { RiskFlowerNavigator } from './overview/RiskFlowerNavigator'
import { RiskReturnExplorerWidget } from './overview/RiskReturnExplorerWidget'
import { SelectedStockIntelligenceWidget } from './overview/SelectedStockIntelligenceWidget'
import { StockDiscoveryFunnelWidget } from './overview/StockDiscoveryFunnelWidget'

export default function Home() {
  const { cohort } = useDashboard()
  const { rows, state, summary } = useRows()
  const full = useRows('full')
  const exposure = usePortfolioExposure()
  const [selectedSymbol, setSelectedSymbol] = useState<string | null>(null)
  const [hoveredSymbol, setHoveredSymbol] = useState<string | null>(null)

  const pulse = useData<Pulse>('/market-pulse?cohort=' + cohort)
  const list = rows && filterRows(rows, new URLSearchParams())
  const missing = rows ? filterRows(rows, new URLSearchParams({ universe: cohort, preset: 'missing' })) : []

  const reliable = list?.filter((r) => !r.volatility_warning && valid(r.daily_rms_return)) ?? []
  const medianDailyRms =
    summary?.median_daily_rms ??
    median(reliable.flatMap((r) => (valid(r.daily_rms_return) ? [r.daily_rms_return] : [])))
  const medianDownside =
    summary?.median_raw_return_floor ??
    median(reliable.flatMap((r) => (valid(r.raw_return_floor) ? [r.raw_return_floor] : [])))

  const rowMap = new Map((list ?? []).map((r) => [r.symbol, r]))
  const activeRow =
    (selectedSymbol && rowMap.get(selectedSymbol)) ||
    list?.find((r) => !r.volatility_warning && r.quintile === 5) ||
    list?.[0] ||
    null

  return (
    <div className="sr-overview-page">
      <div className="sr-overview-header">
        <div>
          <div className="sr-overview-kicker">21-session risk and return outlook · NSE</div>
          <h1 className="sr-overview-title">Market Intelligence</h1>
          {list && (
            <div className="sr-overview-coverage">
              <span
                title={`Universe denominator: ${count(rows?.length ?? 0)} total scored listings in ${cohort === 'liquid' ? 'Liquid 400' : 'All scored'}, minus ${count((rows?.length ?? 0) - list.length)} funds/ETFs = ${count(list.length)} eligible equities.`}
              >
                {cohort === 'liquid' ? 'Liquid 400' : 'All scored stocks'}: {count(list.length)} eligible
                listings (of {count(rows?.length ?? 0)} scored)
              </span>
              <span aria-hidden="true">·</span>
              <Link href={href('/stocks', { universe: cohort, funds: 'show' })}>
                {count(rows!.length - list.length)} funds/ETFs hidden
              </Link>
              {missing.length > 0 && (
                <>
                  <span aria-hidden="true">·</span>
                  <Link
                    href={href('/stocks', { universe: cohort, preset: 'missing', view: 'Risk' })}
                    data-expected={missing.length}
                    className="sr-coverage-warn"
                  >
                    {count(missing.length)} missing or flagged
                  </Link>
                </>
              )}
              <span aria-hidden="true">·</span>
              <span title="Quantitative research intelligence only — not investment advice or buy/sell recommendations.">
                Research only · Not investment advice
              </span>
            </div>
          )}
        </div>

        <div className="sr-overview-actions">
          <Link href={href('/stocks', { universe: cohort })} className="sr-btn-primary">
            Explore Stocks <ArrowRight size={15} />
          </Link>
          <a href="#risk-engines" className="sr-btn-secondary">
            Explore Models
          </a>
        </div>
      </div>

      {!list || !rows ? (
        <State request={state} />
      ) : (
        <div className="sr-bento-flow">
          {/* Row 1: Aligned Top-4 Analytical Cards (Yellow / Lavender / Mint + Powder-Blue Risk Intelligence) */}
          <div className="sr-row-top4">
            <EditorialAnalyticsPanels
              cohort={cohort}
              rows={list}
              medianDailyRms={medianDailyRms}
              medianDownside={medianDownside}
              onSelectStock={setSelectedSymbol}
            />
            <RiskFlowerNavigator />
          </div>

          {/* Row 2: Misty-Lavender Risk-Return Explorer (7) + Soft-Mint Selected Stock Profile (5) */}
          <div className="sr-row-7-5">
            <RiskReturnExplorerWidget
              rows={list}
              selectedSymbol={activeRow?.symbol ?? null}
              hoveredSymbol={hoveredSymbol}
              onSelectStock={setSelectedSymbol}
            />
            <SelectedStockIntelligenceWidget cohort={cohort} rows={list} row={activeRow} />
          </div>

          {/* Row 3: Stock Discovery Funnel (7.6) + Warm-Cream Delivery & Trading Activity (4.4) */}
          <div className="sr-row-8-4">
            <StockDiscoveryFunnelWidget cohort={cohort} rows={rows} onSelectStock={setSelectedSymbol} />
            <DeliveryActivityWidget cohort={cohort} rows={list} onSelectStock={setSelectedSymbol} />
          </div>

          {/* Row 4: Market Observations (6) + My Stocks (6) */}
          <div className="sr-row-6-6">
            <NeedsAttentionWidget cohort={cohort} rows={list} onSelectStock={setSelectedSymbol} />
            <MyStocksWidget
              cohort={cohort}
              rows={list}
              fullRows={full.rows}
              selectedSymbol={activeRow?.symbol ?? null}
              onSelectStock={setSelectedSymbol}
              onHoverStock={setHoveredSymbol}
            />
          </div>

          {/* Row 5: NIFTY 50 Performance (6) + Soft-Peach Model Track Record (6) */}
          <div className="sr-row-6-6">
            <BenchmarkDottedCardsWidget pulse={pulse.value?.data} />
            <ModelTrackRecordWidget cohort={cohort} />
          </div>

          {/* Conditional Position Exposure (only when positions are sized) */}
          {exposure.sizedCount > 0 && <PositionExposureWidget />}
        </div>
      )}
    </div>
  )
}
