export type MetricId =
  | 'expected_daily_volatility'
  | 'downside_q10_21d'
  | 'trading_impact_risk'
  | 'relative_return_rank'
  | 'return_rank_percentile'
  | 'settlement_delivery_share'
  | 'high_delivery_probability'
  | 'volume_multiple'
  | 'quantile_coverage'
  | 'prospective_validation'

export type MetricNature = 'predictive' | 'historical' | 'ranking' | 'validation'

export type MetricSpec = {
  id: MetricId
  label: string
  shortLabel: string
  nature: MetricNature
  unit: string
  horizon: string
  definition: string
  caveat: string
  bands?: readonly { label: string; range: string; tone: 'low' | 'watch' | 'high' }[]
  benchmark?: string
}

export const METRIC_REGISTRY: Record<MetricId, MetricSpec> = {
  expected_daily_volatility: {
    id: 'expected_daily_volatility',
    label: 'Overall Volatility (Yang–Zhang Daily)',
    shortLabel: 'Overall Vol',
    nature: 'predictive',
    unit: '%/day',
    horizon: '21 trading days',
    definition:
      'Predicted daily Yang–Zhang volatility magnitude over the next 21 trading days (incorporating overnight, open-to-close, and intraday OHLC range).',
    caveat: 'Measures expected daily price swing amplitude, not return direction.',
  },
  downside_q10_21d: {
    id: 'downside_q10_21d',
    label: '21-Session Downside Estimate (10th Percentile)',
    shortLabel: 'Downside q10',
    nature: 'predictive',
    unit: '%',
    horizon: '21 trading days',
    definition:
      'Estimated 10th-percentile adverse 21-trading-day return (1-in-10 bad-case outcome).',
    caveat: 'Statistical quantile estimate — not a loss cap or maximum-loss guarantee.',
  },
  trading_impact_risk: {
    id: 'trading_impact_risk',
    label: 'Trading Impact Risk',
    shortLabel: 'Impact risk',
    nature: 'predictive',
    unit: '%',
    horizon: '21 trading days',
    definition:
      'Predicted probability of an elevated trading-cost or liquidity-impact regime over the next 21 trading days.',
    caveat: 'Reflects execution/liquidity friction risk, not fundamental credit quality.',
    bands: [
      { label: 'Low', range: '<30%', tone: 'low' },
      { label: 'Watch', range: '30–60%', tone: 'watch' },
      { label: 'High', range: '>60%', tone: 'high' },
    ],
  },
  relative_return_rank: {
    id: 'relative_return_rank',
    label: 'Relative Return Rank',
    shortLabel: 'Return rank',
    nature: 'ranking',
    unit: 'rank',
    horizon: '21 trading days',
    definition:
      'Ordinal cross-sectional rank (#1 = highest) within the active scored universe based on 58-input relative return ordering.',
    caveat: 'Ordinal rank within universe — NOT a forecasted return % and NOT a purchase recommendation.',
  },
  return_rank_percentile: {
    id: 'return_rank_percentile',
    label: 'Return Rank Percentile',
    shortLabel: 'Rank pct',
    nature: 'ranking',
    unit: 'percentile',
    horizon: '21 trading days',
    definition:
      'Cross-sectional percentile (0–99.9th) derived from relative return rank within the selected cohort.',
    caveat: 'Relative standing within universe only — not an absolute return forecast.',
  },
  settlement_delivery_share: {
    id: 'settlement_delivery_share',
    label: 'Observed Settlement Delivery Share',
    shortLabel: 'Observed delivery',
    nature: 'historical',
    unit: '%',
    horizon: 'Last observed NSE session',
    definition:
      'Observed percentage of traded shares marked for physical/demat settlement delivery on NSE.',
    caveat: 'Historical descriptive settlement metric — does not directly identify institutional flow.',
  },
  high_delivery_probability: {
    id: 'high_delivery_probability',
    label: 'Predicted High-Delivery Probability',
    shortLabel: 'High-deliv prob',
    nature: 'predictive',
    unit: '%',
    horizon: '21 trading days',
    definition:
      'Predicted probability that settlement delivery share will sit in the high-delivery regime over the next 21 trading days.',
    caveat: 'Descriptive regime forecast — not an institutional accumulation signal.',
  },
  volume_multiple: {
    id: 'volume_multiple',
    label: 'Volume Multiple',
    shortLabel: 'Volume ×',
    nature: 'historical',
    unit: '×',
    horizon: 'vs 20-day/usual average',
    definition:
      'Ratio of recent session traded volume to the stock’s trailing 20-day usual average volume.',
    caveat: 'Captures unusual activity relative to trailing baseline; interpret alongside delivery share.',
  },
  quantile_coverage: {
    id: 'quantile_coverage',
    label: 'Historical 10th-Percentile Quantile Coverage',
    shortLabel: 'Quantile coverage',
    nature: 'historical',
    unit: '%',
    horizon: 'Retrospective backtest window',
    definition:
      'Share of historical 21-day realized returns that remained above the 10th-percentile downside estimate (89.62% retrospective vs 90.00% target).',
    caveat: 'Historical retrospective backtest calibration — NOT prospective forward validation.',
    benchmark: '89.62% retrospective vs 90.00% target (−0.38 pts)',
  },
  prospective_validation: {
    id: 'prospective_validation',
    label: 'Prospective Forward Validation',
    shortLabel: 'Prospective val.',
    nature: 'validation',
    unit: 'windows',
    horizon: 'Non-overlapping 21-trading-day windows',
    definition:
      'Count of non-overlapping 21-session forward windows matured since forward receipt logging began (0/6 matured windows).',
    caveat: 'Forward validation is pending until at least 6 non-overlapping 21-session windows mature.',
    benchmark: '0/6 matured windows',
  },
}

export function getMetricSpec(id: MetricId): MetricSpec {
  return METRIC_REGISTRY[id]
}
