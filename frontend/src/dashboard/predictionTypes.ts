export const primary = [
  'pairwise_risk_ranking',
  'raw_downside_floor',
  'liquidity_regime',
  'delivery_churn',
] as const
export const shadow = [
  'volatility_huber_range',
  'volatility_yz',
  'liquidity_challenger',
  'gap_1d',
  'gap_21d',
] as const
export const beta = ['beta_60d', 'beta_126d'] as const
export type Estimator = (typeof primary)[number] | (typeof shadow)[number] | (typeof beta)[number]
export const estimatorLabels: Record<Estimator, string> = {
  pairwise_risk_ranking: 'Expected daily move',
  raw_downside_floor: 'Bad-case 1-month return',
  liquidity_regime: 'Trading cost risk',
  delivery_churn: 'Chance of high delivery',
  volatility_huber_range: 'Huber + range',
  volatility_yz: 'Yang–Zhang volatility',
  liquidity_challenger: 'Liquidity challenger',
  gap_1d: 'Next-session gap risk',
  gap_21d: '21-session gap regime',
  beta_60d: 'Forward beta · 60 sessions',
  beta_126d: 'Forward beta · 126 sessions',
}
export const primaryDaily = ['pairwise_risk_ranking', 'volatility_yz', 'volatility_huber_range'] as const
export type Estimate = {
  status: 'available' | 'under_review' | 'unavailable'
  reason: string | null
  prediction: number | null
  baselines: Record<string, number | null>
  threshold: number | null
  horizon_sessions: number
  breakout_watch: boolean | null
}
export type Agreement = { spread: number; level: 'close' | 'divergent'; tolerance: number }
export type Prediction = {
  symbol: string
  modules: Record<Estimator, Estimate>
  agreement: { volatility: Agreement | null; liquidity: Agreement | null }
  beta_60: number | null
  beta_reason: string | null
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
  research_status: Record<string, string>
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
