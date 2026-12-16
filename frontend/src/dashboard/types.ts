export type Cohort = 'full' | 'liquid'
export type Value = number | null
export type SourceAge = { label: string; path: string; as_of: string | null; age: Value; status: string }
export type Field = { source: string; definition: string }
export type RefreshAttempt = {
  time: string | null
  status: string
  sessions_added: number
  reason: string | null
  rejected: { date: string; reasons: string[] }[]
}
export type RefreshStatus = {
  paused_until?: string
  warning?: string | null
  status: string
  sessions_behind: number | null
  last_completed_session: string | null
  last_successful_refresh: string | null
  attempts: RefreshAttempt[]
}
export type Meta = {
  market_archive?: { as_of: string; sha256: string }
  artifacts?: {label:string;path:string;as_of?:string;rows?:number;bytes?:number;sha256?:string}[]
  sources: SourceAge[]
  counts: Record<string, number>
  fields: Record<string, Field>
  build_commit: string
  manifest_hash: string
  built_at: string
  thresholds: { fresh: number; aging: number }
  lineage: {
    model: string
    model_built_at?: string | null
    year: number
    calendar_training_end: string
    last_fit_observation: string
    embargo_starts: string
    horizon: number
  }
  prices: { first: string; last: string; rows: number }
  refresh?: RefreshStatus
}
export type RankRow = {
  date: string
  symbol: string
  name: string | null
  liquid: boolean
  rank: number
  size: number
  percentile: number
  quintile: number
  rank_change: Value
  prior_rank: Value
  close: Value
  close_date: string | null
  turnover_value: Value
  ret_21d: Value
  ret_63d: Value
  vol_20d: Value
  vol_60d: Value
  delivery_pct: Value
  promoter_pct: Value
  fii_pct: Value
  promoter_change_qoq?: Value
  fii_change_qoq?: Value
  dii_change_qoq?: Value
  turnover_percentile: Value
  ret_21d_percentile: Value
  ret_63d_percentile: Value
  vol_20d_percentile: Value
  vol_60d_percentile: Value
  delivery_pct_percentile: Value
  promoter_pct_percentile: Value
  fii_pct_percentile: Value
}
export type Rankings = { cohort: Cohort; rows: RankRow[]; prior_date: string }
export type Price = { date: string; close: number }
export type NiftySeries = { series: Price[] }
export type RankHistory = { date: string; percentile: number; rank: number; size: number }
export type Interval = {
  as_of: string
  horizon: number
  lower: number
  upper: number
  nominal_coverage: number
  observed_coverage: number
}
export type Pilot = {
  news_end: string
  sentiment_end: string
  headlines: { title: string; source: string; date: string }[]
  sentiment: { date: string; news_count: Value; sentiment_mean: Value }[]
  interval: Interval | null
  interval_reason: string | null
}
export type Stock = {
  volatility_warning?: import("./risk_first_data").RiskStock["volatility_warning"]
  rank_history_warning_from?: string | null
  institutional_pct?: number | null
  price_activity?: Record<string, {open:number|null;high:number|null;low:number|null;volume:number|null}>
  corporate_actions?: {date:string;type:string}[]
  cohort: Cohort
  identity: Pick<RankRow, 'symbol' | 'name' | 'liquid'>
  quote?: Pick<RankRow, 'close' | 'close_date' | 'ret_21d' | 'delivery_pct' | 'vol_20d' | 'vol_60d'>
  ranked: RankRow | null
  prior_date: string
  prices: Price[]
  history: RankHistory[]
  pilot: Pilot | null
  pilot_news_end: string | null
}
export type IC = { ic: Value; nonoverlap: Value; spread: Value; trees?: number }
export type Buckets = {
  bins: { bin: number; mean: Value; sessions: number }[]
  spread: Value
  start: string
  end: string
}
export type Win = { wins: number; periods: number; win_rate: Value }
export type WinLine = { long_short_positive: Win; beat_nifty_50: Win; beat_universe_median: Win }
export type Basket = { start: string; end: string; strategy: WinLine; random_equal_weight: WinLine }
export type BasketPolicy = {
  source: string
  definition: string
  random: { seed: number; method: string }
  cohorts: Record<Cohort, Basket>
}
export type Comparison = {
  model: string
  cohort: Cohort
  selected: boolean
  start: string
  end: string
  source: string
  ic: Value
  nonoverlap_ic: Value
  spread: Value
}
export type Evidence = {
  start: string
  end: string
  baseline: Record<Cohort, Record<string, IC>>
  bins: Record<Cohort, Record<'5' | '10', Buckets>>
  baskets: Record<'observed' | 'complete', BasketPolicy>
  comparison: Comparison[]
  maturity?: { dates_matured: number; rows_matured: number; end: string; last_realized_session: string }
}
export type RiskRow = Pick<RankRow, 'symbol' | 'name' | 'vol_20d' | 'vol_20d_percentile'>
export type Risk = {
  cohort: Cohort
  thresholds: [number, number]
  values: number[]
  bands: { calm: number; normal: number; high: number; unavailable: number }
  lowest: RiskRow[]
  highest: RiskRow[]
  intervals: (Interval & { symbol: string })[]
  pilot_size: number
}
export type Limits = {
  registry: {
    registered: number
    present_in_schema: number
    model_inputs: number
    unwired_sources: string[]
    families: {
      name: string
      registered: number
      physical: number
      populated: number
      fields: { name: string; coverage: Value }[]
    }[]
  }
  verdicts: {
    dataset: string
    decision: string
    coverage: string
    full: string
    liquid: string
    years: string
  }[]
  audit: { findings: number; fixed: number; partial: number; entirely_blocked: number; open_items: string[] }
  unsuccessful: {
    reference_mae: number
    lowest_model_mae: number
    direction_score: number
    direction_base: number
    calibration_skill: number
    early_configurations: number
    late_choice: string | null
  }
  actions: { total: number; up: number; down: number }
  refresh?: RefreshStatus
  liquidity: {
    vendor_comparison_days: number
    mean_intersection: number
    mean_jaccard: number
    inactive_symbols: number
  }
}
export type Envelope<T> = {
  qualification?: string
  snapshot_sha256?: string
  current_receipt_sha256?: string
  status: string; as_of: string; source: string[]; definition: string; data: T }
