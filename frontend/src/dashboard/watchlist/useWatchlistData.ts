import { useMemo } from 'react'
import { usePersonal, type Holding } from '../personalStore'
import { useRows } from '../useRows'
import { useData } from '../client'
import { useDashboard } from '../context'
import { usePortfolioExposure } from '../portfolioExposure'
import type { Row } from '../selectors'
import { watchlistAnalyticsPath, type PricePoint, type WatchlistAnalyticsItem } from './watchlistMetrics'

export type WatchlistAnalyticsPayload = {
  items: WatchlistAnalyticsItem[]
  missing: string[]
}

export type WatchlistEntry = {
  holding: Holding
  row: Row | undefined
  analytics: WatchlistAnalyticsItem | undefined
}

export function useWatchlistData() {
  const { cohort, asOf } = useDashboard()
  const { watch, compare } = usePersonal()
  const { rows, state: rowsState } = useRows('full')
  const exposure = usePortfolioExposure()

  const analyticsReq = useData<WatchlistAnalyticsPayload>(
    watchlistAnalyticsPath(watch.map((h) => h.symbol), cohort),
  )

  const niftyReq = useData<{ series: PricePoint[] }>(watch.length > 0 ? '/benchmark/nifty50' : '')

  const rowMap = useMemo(() => new Map((rows ?? []).map((r) => [r.symbol, r])), [rows])
  const analyticsMap = useMemo(
    () => new Map((analyticsReq.value?.data.items ?? []).map((it) => [it.symbol, it])),
    [analyticsReq.value],
  )

  const entries: WatchlistEntry[] = useMemo(
    () =>
      watch.map((holding) => ({
        holding,
        row: rowMap.get(holding.symbol),
        analytics: analyticsMap.get(holding.symbol),
      })),
    [watch, rowMap, analyticsMap],
  )

  return {
    cohort,
    asOf: asOf ?? analyticsReq.value?.as_of ?? null,
    watch,
    compare,
    entries,
    niftySeries: niftyReq.value?.data.series ?? [],
    exposure,
    loading: !rows && !analyticsReq.value && !rowsState.error && !analyticsReq.error,
    error: analyticsReq.error ?? niftyReq.error ?? (!rows ? rowsState.error : null),
    retry: analyticsReq.retry,
  }
}
