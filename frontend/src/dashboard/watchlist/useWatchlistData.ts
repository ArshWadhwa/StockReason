import { useMemo } from 'react'
import { usePersonal, type Holding } from '../personalStore'
import { useRows } from '../useRows'
import { useData } from '../client'
import { useDashboard } from '../context'
import { usePortfolioExposure } from '../portfolioExposure'
import type { Row } from '../selectors'
import type { PricePoint, WatchlistAnalyticsItem } from './watchlistMetrics'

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
  const { rows, state: rowsState } = useRows('full', true)
  const exposure = usePortfolioExposure()

  const symbolsCsv = useMemo(
    () =>
      watch
        .map((h) => h.symbol)
        .slice(0, 100)
        .join(','),
    [watch],
  )

  const analyticsReq = useData<WatchlistAnalyticsPayload>(
    symbolsCsv
      ? `/watchlist-analytics?symbols=${encodeURIComponent(symbolsCsv)}&cohort=${cohort}&points=260`
      : '',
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
    rowMap,
    analyticsMap,
    analyticsItems: analyticsReq.value?.data.items ?? [],
    missingSymbols: analyticsReq.value?.data.missing ?? [],
    niftySeries: niftyReq.value?.data.series ?? [],
    exposure,
    loading: !rows || (Boolean(symbolsCsv) && !analyticsReq.value && !analyticsReq.error),
    error: analyticsReq.error ?? (!rows && rowsState && 'error' in rowsState ? rowsState.error : null),
    retry: () => {
      analyticsReq.retry()
      niftyReq.retry()
    },
  }
}
