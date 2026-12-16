import { useMemo } from 'react'
import { usePersonal } from './personalStore'
import { useRows } from './useRows'
import { useData } from './client'
import { useDashboard } from './context'
import { getPeriodReturn, watchedRisk, watchlistAnalyticsPath } from './watchlist/watchlistMetrics'
import type { WatchlistAnalyticsPayload } from './watchlist/useWatchlistData'
import { valid } from './format'
import type { Row } from './selectors'

export type SizedPosition = {
  symbol: string
  row: Row | undefined
  value: number
  weight: number
  ret21d: number | null
  dailyRms: number | null
  downsideFloor: number | null
  dailyRiskAmount: number | null
  downsideAmount: number | null
}

export type PortfolioExposure = {
  totalValue: number
  watchCount: number
  sizedCount: number
  coveredRiskCount: number
  missingCoverageCount: number
  weightedRet21d: number | null
  weightedDailyRms: number | null
  weightedDailyAmount: number | null
  simultaneousDownsideAmount: number | null
  simultaneousDownsidePct: number | null
  positions: SizedPosition[]
  ready: boolean
}

/**
 * Shared personal portfolio exposure derivation across Sidebar, Overview, and My Stocks.
 * Always evaluates against the full NSE universe so non-Liquid-400 holdings are never dropped.
 */
export function usePortfolioExposure(): PortfolioExposure {
  const { watch } = usePersonal()
  const { rows } = useRows('full')
  const { cohort } = useDashboard()
  const needsAnalytics = watch.some((h) => h.quantity != null && !rows?.some((r) => r.symbol === h.symbol))
  const { value: analytics } = useData<WatchlistAnalyticsPayload>(
    needsAnalytics ? watchlistAnalyticsPath(watch.map((h) => h.symbol), cohort) : '',
  )

  return useMemo(() => {
    const rowMap = new Map((rows ?? []).map((r) => [r.symbol, r]))
    const bySymbol = new Map(analytics?.data.items.map((item) => [item.symbol, item]))
    let totalValue = 0
    let sizedCount = 0
    let coveredRiskCount = 0
    let missingCoverageCount = 0
    let retWeight = 0
    let retSum = 0
    let rmsWeight = 0
    let rmsSum = 0
    let downsideSum = 0

    const rawPositions: Omit<SizedPosition, 'weight'>[] = []

    for (const h of watch) {
      const r = rowMap.get(h.symbol)
      if (h.quantity == null) continue
      const item = bySymbol.get(h.symbol)
      const close = r?.close ?? item?.close
      const val =
        h.mode === 'amount'
          ? h.quantity
          : valid(close)
            ? h.quantity * close
            : 0
      if (val <= 0) continue

      sizedCount += 1
      totalValue += val

      const risk = watchedRisk(r, item)
      const ret21d = getPeriodReturn(r, item, 21)
      const dailyRms = !risk.volatility_warning && valid(risk.daily_rms_return) ? risk.daily_rms_return : null
      const downsideFloor = !risk.volatility_warning && valid(risk.raw_return_floor) ? risk.raw_return_floor : null

      if (ret21d !== null) {
        retWeight += val
        retSum += val * ret21d
      }
      if (dailyRms !== null) {
        rmsWeight += val
        rmsSum += val * dailyRms
      }
      if (downsideFloor !== null) {
        coveredRiskCount += 1
        downsideSum += val * downsideFloor
      } else {
        missingCoverageCount += 1
      }

      rawPositions.push({
        symbol: h.symbol,
        row: r,
        value: val,
        ret21d,
        dailyRms,
        downsideFloor,
        dailyRiskAmount: dailyRms !== null ? val * dailyRms : null,
        downsideAmount: downsideFloor !== null ? val * downsideFloor : null,
      })
    }

    const positions: SizedPosition[] = rawPositions
      .map((p) => ({
        ...p,
        weight: totalValue > 0 ? p.value / totalValue : 0,
      }))
      .sort((a, b) => b.value - a.value)

    return {
      totalValue,
      watchCount: watch.length,
      sizedCount,
      coveredRiskCount,
      missingCoverageCount,
      weightedRet21d: retWeight > 0 ? retSum / retWeight : null,
      weightedDailyRms: rmsWeight > 0 ? rmsSum / rmsWeight : null,
      weightedDailyAmount: rmsWeight > 0 ? rmsSum : null,
      simultaneousDownsideAmount: coveredRiskCount > 0 ? downsideSum : null,
      simultaneousDownsidePct: totalValue > 0 && coveredRiskCount > 0 ? downsideSum / totalValue : null,
      positions,
      ready: Boolean(rows) && (!needsAnalytics || Boolean(analytics)),
    }
  }, [watch, rows, analytics, needsAnalytics])
}
