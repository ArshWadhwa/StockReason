import { copy, universe, missing, none, review, flag, swings, costs, groups, type Field } from './copy'
import {
  share,
  dateText,
  compactInr,
  probability,
  dailyMove,
  scale,
  signed,
  change,
  count,
  money,
} from './format'
import { swing, cost, type Row } from './selectors'
export function display(r: Row, k: Field, prior?: string) {
  const value = r[k === 'company' ? 'name' : k],
    warn = !!r.volatility_warning
  if (
    warn &&
    [
      'ret_21d',
      'ret_63d',
      'volatility_percentile',
      'vol_20d',
      'vol_60d',
      'daily_rms_return',
      'raw_return_floor',
      'liquidity_probability',
      'quintile',
      'rank',
      'rank_change',
      'percentile',
    ].includes(k)
  )
    return review
  if (k === 'company') return r.name || r.symbol
  if (value == null)
    return ['volatility_percentile', 'daily_rms_return', 'raw_return_floor'].includes(k)
      ? r.missing_lookback
        ? 'Insufficient trailing lookback history'
        : none
      : ['liquidity_probability', 'settlement_delivery_probability'].includes(k)
        ? none
        : missing
  switch (k) {
    case 'close':
      return money(r.close)
    case 'turnover_value':
      return compactInr(r.turnover_value!)
    case 'quintile':
      return groups[r.quintile - 1]
    case 'rank':
      return '#' + count(r.rank) + copy.of + count(r.size)
    case 'rank_change':
      return (
        (r.rank_change === 0
          ? copy.unchanged
          : copy.moved +
            (r.rank_change! > 0 ? copy.up : copy.down) +
            count(Math.abs(r.rank_change!)) +
            (Math.abs(r.rank_change!) === 1 ? copy.place : copy.places)) +
        (prior ? copy.since + dateText(prior) : '')
      )
    case 'liquidity_probability':
      return costs[cost(r)!] + ' · ' + probability(r.liquidity_probability)
    case 'volatility_percentile':
      return swings[swing(r)!] + ' · ' + scale(r.volatility_percentile!) + '/100'
    case 'daily_rms_return':
      return dailyMove(r.daily_rms_return)
    case 'vol_20d':
      return dailyMove(r.vol_20d! / Math.sqrt(252))
    case 'vol_60d':
      return dailyMove(r.vol_60d! / Math.sqrt(252))
    case 'volume_ratio':
      return r.volume_ratio!.toFixed(2) + '×'
    case 'settlement_delivery_probability':
      return probability(r[k])
    case 'raw_return_floor':
      return signed(r.raw_return_floor)
    case 'percentile':
      return share(r.percentile)
    case 'delivery_pct':
      return share(r[k])
    case 'breakout_watch':
      return r[k] ? flag : copy.none
    case 'liquid':
      return r.liquid ? universe.liquid : universe.full
    default:
      return change(r[k])
  }
}
