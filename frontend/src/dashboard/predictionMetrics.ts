import { valid } from './format'
import { primaryDaily, type Estimator } from './predictionTypes'
export function estimateText(key: Estimator, v: number | null | undefined) {
  if (!valid(v)) return '—'
  if (key === 'raw_downside_floor')
    return (v < 0 ? '−' : v > 0 ? '+' : '') + (Math.abs(v) * 100).toFixed(2) + '%'
  if (key === 'beta_60d' || key === 'beta_126d') return v.toFixed(2) + '×'
  return primaryDaily.some((x) => x === key)
    ? '±' + (v * 100).toFixed(2) + '%/day'
    : (v * 100).toFixed(2) + '%'
}
