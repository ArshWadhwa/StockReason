import type { shadow } from './predictionTypes'
import { useData } from './client'
import { useDashboard } from './context'

export type RiskStock = {
  symbol: string
  name: string | null
  return_rank: number
  quintile: number
  settlement_delivery_probability: number | null
  liquidity_probability: number | null
  raw_return_floor: number | null
  daily_rms_return: number | null
  volatility_rank: number | null
  volatility_percentile: number | null
  volume_ratio: number | null
  breakout_watch: boolean | null
  missing_lookback: boolean
  is_fund?: boolean | null
  instrument: 'fund' | 'liquid_debt' | null
  volatility_warning: {
    date: string
    action_date: string
    reason: string
    affected_modules?: string[]
  } | null
}
export type Summary = {
  first_receipt_at_ist: string | null
  sessions_matured: number | null
  horizon_sessions: number | null
  non_overlapping_matured_windows: number
  minimum_windows_for_review: number
  available_through: string
}
export type Screener = {
  rows: RiskStock[]
  research?: Record<string, Record<(typeof shadow)[number], number | null>>
  summary_stats?: {
    median_daily_rms: number | null
    median_raw_return_floor: number | null
    severe_floor_count_lt_15pct: number
  }
  median_raw_return_floor: number | null
  hidden_liquid_debt_count: number
  all_fund_count: number
  breadth_count: number
  joint_risk_count: number
  lookback_count: number
  instruments: Record<string, RiskStock['instrument']>
  forward: Summary
}
type Dated<T> = { data: T; first: string; last: string; source: string }
type Probability = {
  persistence_accuracy: number
  accuracy: number
  brier_skill: number
  skill_interval: [number, number]
  roc_auc: number
  breakout_precision?: number
  breakout_recall?: number
  delivery_cutoff?: number
}
export type RiskProof = {
  deferred: { module: string; reason: string; source: string; reference: string }[]
  portfolio: Dated<
    { group: string; single_mae: number; model_mae: number; sample_mae: number; windows: number }[]
  >
  delivery: Dated<Probability>
  liquidity: Dated<Probability>
  volatility: Dated<{
    model_accuracy: number
    tau: number
    matched_return_accuracy: number
    model_hard_accuracy: number
    trailing_hard_accuracy: number
    trailing_accuracy: number
  }>
  floor: Dated<{
    coverage: number
    pinball: number
    mean_width: number
    rows: number
    quartile_coverage: number[]
    target_coverage: number
    har_width: number
    vol60_width: number
    har_pinball: number
    vol60_pinball: number
  }>
  research: {
    liquidity_challenger: { brier_skill: number; roc_auc: number }
    volatility_huber: { metrics: { pairwise_accuracy: number } }
    volatility_yz: { metrics: { pairwise_accuracy: number } }
  }
}
export function useScreener(full = false, research = false) {
  const { cohort } = useDashboard()
  return useData<Screener>(
    '/risk-screener?cohort=' + (full ? 'full' : cohort) + (research ? '&research=true' : ''),
  )
}
