import type { RankRow } from './types'
import type { RiskStock, Screener } from './risk_first_data'
import { bands as b } from './constants.ts'
import { signed, valid } from './format.ts'
import { summaryText as t, type Field } from './copy.ts'
export type Row = RankRow & Partial<RiskStock>
export function join(rank: RankRow, risk?: RiskStock, instruments?: Screener['instruments']): Row {
  return { ...risk, ...rank, is_fund: risk?.is_fund ?? (instruments?.[rank.symbol] ? true : null) }
}
export function swing(r: Partial<RiskStock>) {
  const v = r.volatility_percentile
  return !valid(v) || r.volatility_warning ? null : v <= b.calm ? 0 : v >= b.turbulent ? 2 : 1
}
export function cost(r: Partial<RiskStock>) {
  const v = r.liquidity_probability
  return !valid(v) || r.volatility_warning ? null : v < b.low ? 0 : v > b.high ? 2 : 1
}
export function calmer(r: Partial<RiskStock>) {
  return (
    r.is_fund === false &&
    r.quintile === b.top &&
    cost(r) === 0 &&
    swing(r) !== null &&
    r.volatility_percentile! <= b.lowerHalf &&
    r.missing_lookback === false &&
    valid(r.raw_return_floor)
  )
}
export function summary(r: Partial<RiskStock>, n: number) {
  if (r.volatility_warning)
    return 'Split boundary under review. The affected estimates and current model rank are withheld here.'
  const a = swing(r),
    c = cost(r),
    f = valid(r.raw_return_floor) ? signed(r.raw_return_floor) : null
  return [
    a !== null && t.swing(a, n),
    f && t.bad(f),
    c !== null && t.cost(c),
    r.quintile && !r.volatility_warning && t.rank(r.quintile),
    r.breakout_watch && t.flag,
  ]
    .filter(Boolean)
    .join(' ')
}
export function matches(r: Row, key: string) {
  switch (key) {
    case 'calm':
      return swing(r) === 0
    case 'turbulent':
      return swing(r) === 2
    case 'high':
      return cost(r) === 2
    case 'top':
      return !r.volatility_warning && r.quintile === b.top
    case 'calmer':
      return calmer(r)
    case 'volume':
      return r.breakout_watch === true
    case 'missing':
      return missingRisk(r) || !!r.volatility_warning
    default:
      return true
  }
}
export const missingRisk = (r: Row) =>
  !valid(r.volatility_percentile) ||
  !valid(r.liquidity_probability) ||
  !valid(r.raw_return_floor) ||
  !valid(r.settlement_delivery_probability)
export const hideFund = (r: Row) =>
  r.is_fund === true || r.instrument === 'fund' || r.instrument === 'liquid_debt'
export function filterRows(rows: Row[], q: URLSearchParams) {
  const groups = q.get('group')?.split(',').filter(Boolean),
    text = q.get('q')?.trim().toLowerCase()
  return rows.filter(
    (r) =>
      (!q.has('floorBand') ||
        (!r.volatility_warning &&
          valid(r.raw_return_floor) &&
          (r.raw_return_floor > -0.1 ? 'mild' : r.raw_return_floor < -0.15 ? 'tail' : 'mid') ===
            q.get('floorBand'))) &&
      (q.has('funds') || !hideFund(r)) &&
      (!groups?.length || (!r.volatility_warning && groups.includes(String(r.quintile)))) &&
      (!text || [r.symbol, r.name].some((v) => v?.toLowerCase().includes(text))) &&
      (!q.has('swing') ||
        (q.get('swing') === 'missing' ? swing(r) === null : swing(r) === Number(q.get('swing')))) &&
      (!q.has('cost') ||
        (q.get('cost') === 'missing' ? cost(r) === null : cost(r) === Number(q.get('cost')))) &&
      (!q.has('delivery') ||
        (q.get('delivery') === 'missing'
          ? r.breakout_watch == null
          : r.breakout_watch === (q.get('delivery') === 'watch'))) &&
      (!q.has('bad') ||
        (!r.volatility_warning && valid(r.raw_return_floor) && r.raw_return_floor > Number(q.get('bad')))) &&
      (!q.has('review') || !!r.volatility_warning) &&
      (q.get('missing') === 'only' ? missingRisk(r) : q.get('missing') !== 'hide' || !missingRisk(r)) &&
      matches(r, q.get('preset') || 'all'),
  )
}
export function sortRows(rows: Row[], key: Field, desc: boolean) {
  function value(r: Row) {
    if (key === 'company') return r.name || r.symbol
    if (key === 'quintile') return r.volatility_warning ? null : -r.rank
    if (
      r.volatility_warning &&
      [
        'ret_21d',
        'ret_63d',
        'volatility_percentile',
        'vol_20d',
        'vol_60d',
        'daily_rms_return',
        'liquidity_probability',
        'raw_return_floor',
        'rank',
        'rank_change',
        'percentile',
      ].includes(key)
    )
      return null
    return r[key]
  }
  return [...rows].sort((a, b) => {
    const x = value(a),
      y = value(b)
    if (x == null || y == null) return x == y ? a.rank - b.rank : x == null ? 1 : -1
    return (
      (desc ? -1 : 1) * (typeof x === 'string' ? x.localeCompare(String(y)) : Number(x) - Number(y)) ||
      a.rank - b.rank
    )
  })
}
