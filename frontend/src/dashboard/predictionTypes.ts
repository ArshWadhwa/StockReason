export const primary = [
  'pairwise_risk_ranking',
  'raw_downside_floor',
  'liquidity_regime',
  'delivery_churn',
  'volatility_yz',
] as const
export type Estimator = (typeof primary)[number]
export const estimatorLabels: Record<Estimator, string> = {
  pairwise_risk_ranking: 'Overall Volatility (Yang–Zhang)',
  raw_downside_floor: 'Downside Floor (10th percentile)',
  liquidity_regime: 'Liquidity Risk',
  delivery_churn: 'Settlement Delivery',
  volatility_yz: 'Overnight Swing Volatility',
}
export const primaryDaily = ['pairwise_risk_ranking', 'volatility_yz'] as const
export type Estimate = {
  status: 'available' | 'under_review' | 'unavailable'
  reason: string | null
  prediction: number | null
  baselines: Record<string, number | null>
  threshold: number | null
  horizon_sessions: number
  breakout_watch: boolean | null
}
export type Prediction = {
  symbol: string
  modules: Record<Estimator, Estimate>
  ownership: {
    promoter_pct: number | null
    fii_pct: number | null
    dii_pct: number | null
    other_pct: number | null
    promoter_change_qoq?: number | null
    fii_change_qoq?: number | null
    dii_change_qoq?: number | null
  }
  extras?: Record<string, number | null>
  anomaly_date: string | null
  rank: { rank: number; size: number; quintile: number; percentile: number } | null
}
export type Mover = { symbol: string; name: string | null; value: number }
export type Pulse = {
  macro: {
    nifty_close: number | null
    nifty50_ret_1d: number | null
    nifty50_ret_5d: number | null
    nifty50_ret_21d: number | null
    nifty50_vol_20d: number | null
    india_vix_level: number | null
    india_vix_change_5d: number | null
    market_breadth_pct_up: number | null
  }
  movers: Record<string, Mover[]>
}
export type NiftySeries = { series: { date: string; close: number }[] }
