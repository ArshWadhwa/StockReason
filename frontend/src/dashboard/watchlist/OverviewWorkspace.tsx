import { useMemo } from 'react'
import type { WatchlistEntry } from './useWatchlistData'
import { buildPersonalObservations, getRiskDistribution, type PeriodSessions, type PricePoint } from './watchlistMetrics'
import type { PortfolioExposure } from '../portfolioExposure'
import { WatchlistOverviewCard } from './widgets/WatchlistOverviewCard'
import { RiskDistributionCard } from './widgets/RiskDistributionCard'
import { PerformanceTreemapCard } from './widgets/PerformanceTreemapCard'
import { PersonalObservationsCard } from './widgets/PersonalObservationsCard'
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
  onOpenAddModal: () => void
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
  onOpenAddModal,
  onGoToPositions,
}: Props) {
  const analyticsBySymbol = useMemo(
    () => new Map(entries.filter((e) => e.analytics).map((e) => [e.holding.symbol, e.analytics!])),
    [entries],
  )
  const posValueBySymbol = useMemo(
    () => new Map(exposure.positions.map((p) => [p.symbol, p])),
    [exposure.positions],
  )

  const dist = useMemo(() => getRiskDistribution(entries.map((e) => e.row), entries.length), [entries])
  const availableAnalyticsCount = useMemo(
    () => entries.filter((e) => e.analytics && !e.row?.volatility_warning).length,
    [entries],
  )

  const observations = useMemo(
    () =>
      buildPersonalObservations(
        entries.map((e) => e.row).filter((r): r is NonNullable<typeof r> => Boolean(r)),
        analyticsBySymbol,
        asOf,
      ),
    [entries, analyticsBySymbol, asOf],
  )
  const obsSymbols = useMemo(() => new Set(observations.map((o) => o.symbol)), [observations])

  return (
    <div className="wl-bento wl-bento--even">
      <WatchlistOverviewCard
        entries={entries}
        availableAnalyticsCount={availableAnalyticsCount}
        exposure={exposure}
        selectedSymbol={selectedSymbol}
        onSelectSymbol={onSelectSymbol}
        onOpenAddModal={onOpenAddModal}
        onGoToPositions={onGoToPositions}
      />

      <RiskDistributionCard
        dist={dist}
        riskFilter={riskFilter}
        onChangeRiskFilter={onChangeRiskFilter}
      />

      <PerformanceTreemapCard
        entries={entries}
        exposure={exposure}
        posValueBySymbol={posValueBySymbol}
        asOf={asOf}
        selectedSymbol={selectedSymbol}
        onSelectSymbol={onSelectSymbol}
        period={period}
        onChangePeriod={onChangePeriod}
      />

      <PersonalObservationsCard
        observations={observations}
        selectedSymbol={selectedSymbol}
        onSelectSymbol={onSelectSymbol}
      />

      <WatchlistTableCard
        entries={entries}
        obsSymbols={obsSymbols}
        posValueBySymbol={posValueBySymbol}
        exposureSizedCount={exposure.sizedCount}
        riskFilter={riskFilter}
        period={period}
        selectedSymbol={selectedSymbol}
        onSelectSymbol={onSelectSymbol}
        compare={compare}
        onRemoveStock={onRemoveStock}
      />

      <RelativePerformanceCard
        entries={entries}
        niftySeries={niftySeries}
        exposure={exposure}
        selectedSymbol={selectedSymbol}
      />

      <RankMovementCard
        entries={entries}
        selectedSymbol={selectedSymbol}
        onSelectSymbol={onSelectSymbol}
      />
    </div>
  )
}
