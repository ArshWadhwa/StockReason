import { bands } from '../constants.ts'
import { valid } from '../format.ts'
import type { Prediction } from '../predictionTypes.ts'
import type { Row } from '../selectors.ts'
import type { Price, Stock } from '../types.ts'

export type OhlcBar = {
  date: string
  time: number
  open: number
  high: number
  low: number
  close: number
  volume: number | null
  retPrev: number | null
  nifty: number | null
  rank: Stock['history'][number] | null
}

export function buildOhlcBars(
  prices: Price[],
  activity: Stock['price_activity'],
  rankByDate: Map<string, Stock['history'][number]>,
  niftyByDate: Map<string, number>,
): { bars: OhlcBar[]; hasCoherentOhlc: boolean } {
  let hasCoherentOhlc = prices.length > 0
  const bars: OhlcBar[] = []

  for (let i = 0; i < prices.length; i++) {
    const p = prices[i]
    if (!valid(p.close) || p.close <= 0) continue
    const act = activity?.[p.date]
    const prev = i > 0 ? prices[i - 1]?.close : null
    const retPrev = valid(prev) && prev > 0 ? p.close / prev - 1 : null

    const o = act?.open
    const h = act?.high
    const l = act?.low
    const coherent =
      valid(o) &&
      valid(h) &&
      valid(l) &&
      o > 0 &&
      h > 0 &&
      l > 0 &&
      l <= Math.min(o, p.close) + 1e-6 &&
      Math.max(o, p.close) <= h + 1e-6

    if (!coherent) hasCoherentOhlc = false

    bars.push({
      date: p.date,
      time: Date.parse(p.date),
      open: coherent ? o! : p.close,
      high: coherent ? h! : p.close,
      low: coherent ? l! : p.close,
      close: p.close,
      volume: valid(act?.volume) ? act!.volume : null,
      retPrev,
      nifty: niftyByDate.get(p.date) ?? null,
      rank: rankByDate.get(p.date) ?? null,
    })
  }

  return { bars, hasCoherentOhlc }
}

export function computePeriodStats(bars: OhlcBar[]) {
  if (!bars.length) {
    return {
      first: null,
      last: null,
      high: null,
      low: null,
      periodReturn: null,
      fromHigh: null,
      rangePositionPct: null,
      sessions: 0,
    }
  }
  const first = bars[0].close
  const last = bars[bars.length - 1].close
  const high = Math.max(...bars.map((b) => b.high))
  const low = Math.min(...bars.map((b) => b.low))
  const periodReturn = first > 0 ? last / first - 1 : null
  const fromHigh = high > 0 ? last / high - 1 : null
  const rangePositionPct =
    high > low ? Math.max(0, Math.min(100, ((last - low) / (high - low)) * 100)) : 50

  return {
    first,
    last,
    high,
    low,
    periodReturn,
    fromHigh,
    rangePositionPct,
    sessions: bars.length,
  }
}

export function computeDownsideHorizon(close: number | null | undefined, rawFloor: number | null | undefined, quarantined: boolean) {
  if (quarantined || !valid(close) || close <= 0 || !valid(rawFloor)) return null
  const impliedPrice = close * (1 + rawFloor)
  if (!Number.isFinite(impliedPrice) || impliedPrice < 0) return null
  return {
    quantileReturn: rawFloor,
    impliedPrice,
    horizonSessions: 21,
  }
}

export type PositionSimulation = {
  mode: 'Amount' | 'Shares'
  requestedAmount: number | null
  wholeShares: number
  effectiveValue: number | null
  unallocatedCash: number | null
  dailyRmsInr: number | null
  downsideInr: number | null
  impliedValueInr: number | null
}

export function computePositionSimulation({
  mode,
  rawInput,
  close,
  dailyRms,
  rawFloor,
  quarantined,
}: {
  mode: 'Amount' | 'Shares'
  rawInput: string
  close: number | null | undefined
  dailyRms: number | null | undefined
  rawFloor: number | null | undefined
  quarantined: boolean
}): PositionSimulation {
  const parsed = Number(rawInput)
  const validInput = Number.isFinite(parsed) && parsed > 0 ? parsed : 0
  const hasPrice = valid(close) && close > 0

  let wholeShares = 0
  let requestedAmount: number | null = null
  let effectiveValue: number | null = null
  let unallocatedCash: number | null = null

  if (mode === 'Amount') {
    requestedAmount = validInput > 0 ? validInput : null
    if (hasPrice && validInput > 0) {
      wholeShares = Math.floor(validInput / close)
      effectiveValue = wholeShares * close
      unallocatedCash = Math.max(0, validInput - effectiveValue)
    }
  } else {
    wholeShares = validInput > 0 ? Math.floor(validInput) : 0
    if (hasPrice && wholeShares > 0) {
      effectiveValue = wholeShares * close
    }
  }

  const base = effectiveValue !== null && effectiveValue > 0 ? effectiveValue : null
  const dailyRmsInr = !quarantined && base !== null && valid(dailyRms) ? base * dailyRms : null
  const downsideInr = !quarantined && base !== null && valid(rawFloor) ? base * rawFloor : null
  const impliedValueInr =
    downsideInr !== null && base !== null ? Math.max(0, base + downsideInr) : null

  return {
    mode,
    requestedAmount,
    wholeShares,
    effectiveValue,
    unallocatedCash,
    dailyRmsInr,
    downsideInr,
    impliedValueInr,
  }
}

export function classifyLiquidityRisk(prob: number | null | undefined, quarantined: boolean) {
  if (quarantined || !valid(prob)) return null
  if (prob < bands.low) return { band: 0 as const, label: 'Low', range: '< 30%' }
  if (prob > bands.high) return { band: 2 as const, label: 'High', range: '> 60%' }
  return { band: 1 as const, label: 'Watch', range: '30% – 60%' }
}

export function percentileOf(val: number | null | undefined, sortedAsc: number[]): number | null {
  if (!valid(val) || sortedAsc.length === 0) return null
  let idx = 0
  for (let i = 0; i < sortedAsc.length; i++) {
    if (sortedAsc[i] <= val) idx = i + 1
  }
  return Number(((idx / sortedAsc.length) * 100).toFixed(1))
}

export function computeBetaScale(beta: number | null | undefined) {
  const min = valid(beta) ? Math.min(0, Math.floor((beta - 0.25) * 4) / 4) : 0
  const max = valid(beta) ? Math.max(2, Math.ceil((beta + 0.25) * 4) / 4) : 2
  const span = Math.max(0.5, max - min)
  const clampPct = (v: number) => Math.max(0, Math.min(100, ((v - min) / span) * 100))
  const regime = !valid(beta)
    ? null
    : beta < 0
      ? 'Inverse / negative'
      : beta < 0.8
        ? 'Defensive (< 0.8×)'
        : beta <= 1.2
          ? 'Market-like (0.8–1.2×)'
          : 'Aggressive (> 1.2×)'
  return {
    min,
    max,
    refPct: clampPct(1),
    zeroPct: min < 0 ? clampPct(0) : null,
    markerPct: valid(beta) ? clampPct(beta) : null,
    regime,
  }
}

export function computeRiskProfileAxes(row: Row, cohortRows: Row[]) {
  const eligible = cohortRows.filter((r) => !r.volatility_warning)
  const floors = eligible.flatMap((r) => (valid(r.raw_return_floor) ? [r.raw_return_floor] : [])).sort((a, b) => a - b)
  const liqEase = eligible
    .flatMap((r) => (valid(r.liquidity_probability) ? [1 - r.liquidity_probability] : []))
    .sort((a, b) => a - b)
  const deliv = eligible
    .flatMap((r) => (valid(r.settlement_delivery_probability) ? [r.settlement_delivery_probability] : []))
    .sort((a, b) => a - b)

  const exactPct = !row.volatility_warning && valid(row.percentile) ? Number(row.percentile.toFixed(1)) : null
  const axes = [
    {
      id: 'rank',
      label: 'Return rank',
      pct: exactPct,
      raw: row.volatility_warning ? 'Withheld' : `#${row.rank} (${exactPct ?? '—'} pct)`,
      desc: '58-input relative return rank percentile within comparison cohort.',
    },
    {
      id: 'volatility',
      label: 'Vol calmness',
      pct:
        row.volatility_warning || !valid(row.volatility_percentile)
          ? null
          : Number((100 - row.volatility_percentile).toFixed(1)),
      raw: valid(row.daily_rms_return) ? `±${(row.daily_rms_return * 100).toFixed(2)}%/day` : '—',
      desc: 'Inverted volatility percentile (100 = calmest expected daily RMS).',
    },
    {
      id: 'downside',
      label: 'Downside res.',
      pct: row.volatility_warning ? null : percentileOf(row.raw_return_floor, floors),
      raw: valid(row.raw_return_floor) ? `${(row.raw_return_floor * 100).toFixed(2)}%` : '—',
      desc: 'Percentile of 21-session 10th-percentile return quantile (higher = milder floor).',
    },
    {
      id: 'liquidity',
      label: 'Liquidity ease',
      pct:
        row.volatility_warning || !valid(row.liquidity_probability)
          ? null
          : percentileOf(1 - row.liquidity_probability, liqEase),
      raw: valid(row.liquidity_probability) ? `${(row.liquidity_probability * 100).toFixed(2)}% prob` : '—',
      desc: 'Inverted liquidity-impact probability percentile (100 = lowest impact risk).',
    },
    {
      id: 'delivery',
      label: 'Delivery prob',
      pct: row.volatility_warning ? null : percentileOf(row.settlement_delivery_probability, deliv),
      raw: valid(row.settlement_delivery_probability)
        ? `${(row.settlement_delivery_probability * 100).toFixed(2)}%`
        : '—',
      desc: 'Cohort percentile of predicted high-delivery-share probability (descriptive).',
    },
  ]

  return {
    axes,
    incomplete: Boolean(row.volatility_warning) || axes.some((a) => a.pct === null),
  }
}

export function selectSimilarPeers(row: Row, peerRows: Row[], limit = 5): Row[] {
  if (row.volatility_warning || !valid(row.volatility_percentile)) return []
  return peerRows
    .filter(
      (x) =>
        x.symbol !== row.symbol &&
        x.is_fund === false &&
        !x.volatility_warning &&
        valid(x.volatility_percentile),
    )
    .sort(
      (a, b) =>
        Math.abs(a.volatility_percentile! - row.volatility_percentile!) +
        25 * Math.abs(a.quintile - row.quintile) -
        Math.abs(b.volatility_percentile! - row.volatility_percentile!) -
        25 * Math.abs(b.quintile - row.quintile),
    )
    .slice(0, limit)
}

export function countAvailableModules(pred: Prediction | undefined): number {
  if (!pred) return 0
  return Object.values(pred.modules).filter((m) => m.status === 'available').length
}
