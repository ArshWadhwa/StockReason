import { useMemo } from 'react'
import type { WatchlistEntry } from './useWatchlistData'
import { getRiskDistribution, watchlistRegime, watchedRisk, type PeriodSessions, type PricePoint } from './watchlistMetrics'
import type { PortfolioExposure } from '../portfolioExposure'
import { valid } from '../format'
import { WatchlistOverviewCard } from './widgets/WatchlistOverviewCard'
import { RiskDistributionCard } from './widgets/RiskDistributionCard'
import { PerformanceTreemapCard } from './widgets/PerformanceTreemapCard'
import { WatchlistTableCard } from './widgets/WatchlistTableCard'
import { RelativePerformanceCard } from './widgets/RelativePerformanceCard'
import { RankMovementCard } from './widgets/RankMovementCard'

export type RiskFilter = 'all' | 'calm' | 'normal' | 'turbulent' | 'unavailable'

type Props = {
  entries: WatchlistEntry[]
  niftySeries: PricePoint[]
  exposure: PortfolioExposure
  asOf: string | null
  selectedSymbol: string | null
  onSelectSymbol: (symbol: string) => void
  riskFilter: RiskFilter
  onChangeRiskFilter: (next: RiskFilter) => void
  period: PeriodSessions
  onChangePeriod: (p: PeriodSessions) => void
  compare: string[]
  onRemoveStock: (symbol: string) => void
  onGoToPositions: () => void
}

export function OverviewWorkspace({
  entries,
  niftySeries,
  exposure,
  asOf,
  selectedSymbol,
  onSelectSymbol,
  riskFilter,
  onChangeRiskFilter,
  period,
  onChangePeriod,
  compare,
  onRemoveStock,
  onGoToPositions,
}: Props) {
  const posValueBySymbol = useMemo(
    () => new Map(exposure.positions.map((p) => [p.symbol, p])),
    [exposure.positions],
  )

  const dist = useMemo(() => getRiskDistribution(entries.map((e) => watchedRisk(e.row, e.analytics)), entries.length), [entries])
  const availableAnalyticsCount = entries.filter((e) => {
    const risk = watchedRisk(e.row, e.analytics)
    return !risk.volatility_warning && [
      risk.daily_rms_return, risk.raw_return_floor, risk.liquidity_probability, risk.settlement_delivery_probability,
    ].some(valid)
  }).length
  const filteredEntries = riskFilter === 'all'
    ? entries
    : entries.filter((e) => watchlistRegime(e.row, e.analytics) === riskFilter)
  const filteredSelection = filteredEntries.some((entry) => entry.holding.symbol === selectedSymbol)
    ? selectedSymbol
    : null

  return (
    <div className="wl-bento wl-bento--even">
      <WatchlistOverviewCard
        entries={entries}
        asOf={asOf}
        availableAnalyticsCount={availableAnalyticsCount}
        exposure={exposure}
        selectedSymbol={selectedSymbol}
        onSelectSymbol={onSelectSymbol}
        onGoToPositions={onGoToPositions}
      />

      <RiskDistributionCard
        dist={dist}
        riskFilter={riskFilter}
        onChangeRiskFilter={onChangeRiskFilter}
      />

      <WatchlistTableCard
        entries={filteredEntries}
        watch={entries}
        posValueBySymbol={posValueBySymbol}
        exposureSizedCount={exposure.sizedCount}
        riskFilter={riskFilter}
        onChangeRiskFilter={onChangeRiskFilter}
        period={period}
        selectedSymbol={selectedSymbol}
        onSelectSymbol={onSelectSymbol}
        compare={compare}
        onRemoveStock={onRemoveStock}
      />

      <PerformanceTreemapCard
        entries={filteredEntries}
        posValueBySymbol={posValueBySymbol}
        asOf={asOf}
        selectedSymbol={selectedSymbol}
        onSelectSymbol={onSelectSymbol}
        period={period}
        onChangePeriod={onChangePeriod}
        riskFilter={riskFilter}
      />

      <RelativePerformanceCard
        entries={filteredEntries}
        niftySeries={niftySeries}
        exposure={exposure}
        selectedSymbol={filteredSelection}
        riskFilter={riskFilter}
      />

      <RankMovementCard
        entries={filteredEntries}
        selectedSymbol={filteredSelection}
        onSelectSymbol={onSelectSymbol}
      />
    </div>
  )
}
