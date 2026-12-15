import type { Row } from '../selectors.ts'
import { bands } from '../constants.ts'
import { valid } from '../format.ts'
import type { Prediction } from '../predictionTypes.ts'

export type PeriodSessions = 1 | 5 | 21 | 63 | 126

export type PricePoint = { date: string; close: number }
export type RankPoint = { date: string; rank: number; percentile: number; size: number }

export type WatchlistAnalyticsItem = {
  symbol: string
  name: string | null
  close: number | null
  cohort: 'liquid' | 'full'
  modules: Prediction['modules']
  agreement: Prediction['agreement']
  beta_60: number | null
  beta_reason: string | null
  ownership: Prediction['ownership'] & {
    promoter_change_yoy?: number | null
    institutional_change_qoq?: number | null
    public_pct?: number | null
    public_change_qoq?: number | null
  }
  extras: Record<string, number | boolean | null>
  volatility_warning: { date: string; reason: string } | null
  anomaly_date: string | null
  rank: { rank: number; size: number; quintile: number; percentile: number } | null
  ranked_summary: {
    rank: number | null
    prior_rank: number | null
    rank_change: number | null
    size: number | null
    percentile: number | null
    quintile: number | null
    ret_21d: number | null
    ret_63d: number | null
    vol_20d: number | null
    vol_60d: number | null
    delivery_pct: number | null
    turnover_value: number | null
    close_date: string | null
  }
  prices: PricePoint[]
  rank_history: RankPoint[]
}

export const MIN_CORR_SAMPLES = 30

export function getPeriodReturn(
  row: Row | undefined,
  item: WatchlistAnalyticsItem | undefined,
  period: PeriodSessions,
): number | null {
  if (row?.volatility_warning || item?.volatility_warning) return null
  const ex = item?.extras
  if (period === 1 && valid(ex?.ret_1d as number)) return ex!.ret_1d as number
  if (period === 5 && valid(ex?.ret_5d as number)) return ex!.ret_5d as number
  if (period === 21 && valid(row?.ret_21d)) return row!.ret_21d as number
  if (period === 63 && valid(row?.ret_63d)) return row!.ret_63d as number
  if (period === 126 && valid(ex?.ret_126d as number)) return ex!.ret_126d as number

  const prices = item?.prices
  if (prices && prices.length >= period + 1) {
    const end = prices[prices.length - 1]?.close
    const start = prices[prices.length - 1 - period]?.close
    if (valid(end) && valid(start) && start > 0) {
      return end / start - 1
    }
  }
  return null
}

function swingTier(r: Partial<Row>): 0 | 1 | 2 | null {
  const v = r.volatility_percentile
  return !valid(v) || r.volatility_warning ? null : v <= bands.calm ? 0 : v >= bands.turbulent ? 2 : 1
}

export function getRiskDistribution(rows: (Row | undefined)[], totalWatchCount: number) {
  let calm = 0
  let normal = 0
  let turbulent = 0
  let unavailable = 0
  for (const r of rows) {
    if (!r) {
      unavailable += 1
      continue
    }
    const tier = swingTier(r)
    if (tier === 0) calm += 1
    else if (tier === 1) normal += 1
    else if (tier === 2) turbulent += 1
    else unavailable += 1
  }
  const accounted = calm + normal + turbulent + unavailable
  if (accounted < totalWatchCount) {
    unavailable += totalWatchCount - accounted
  }
  return { calm, normal, turbulent, unavailable, total: totalWatchCount }
}

export type TreemapTile = {
  symbol: string
  weight: number
  x: number
  y: number
  w: number
  h: number
}

/**
 * Binary-partition treemap layout in [0, 1] x [0, 1] normalized coordinates.
 * Guarantees zero overlap and balanced aspect ratios without external layout dependencies.
 */
export function computeTreemapTiles(items: { symbol: string; weight: number }[]): TreemapTile[] {
  const validItems = items
    .filter((i) => Number.isFinite(i.weight) && i.weight > 0)
    .sort((a, b) => b.weight - a.weight)
  if (!validItems.length) return []

  const total = validItems.reduce((s, i) => s + i.weight, 0)
  if (total <= 0) return []

  const out: TreemapTile[] = []

  function partition(
    slice: { symbol: string; weight: number }[],
    sum: number,
    x: number,
    y: number,
    w: number,
    h: number,
  ) {
    if (slice.length === 0) return
    if (slice.length === 1) {
      out.push({ symbol: slice[0].symbol, weight: slice[0].weight, x, y, w, h })
      return
    }
    const half = sum / 2
    let acc = 0
    let split = 1
    for (let i = 0; i < slice.length - 1; i++) {
      acc += slice[i].weight
      split = i + 1
      if (acc >= half) break
    }
    const left = slice.slice(0, split)
    const right = slice.slice(split)
    const leftSum = left.reduce((s, i) => s + i.weight, 0)
    const rightSum = sum - leftSum
    const ratio = sum > 0 ? leftSum / sum : 0.5

    if (w >= h) {
      const lw = w * ratio
      partition(left, leftSum, x, y, lw, h)
      partition(right, rightSum, x + lw, y, w - lw, h)
    } else {
      const lh = h * ratio
      partition(left, leftSum, x, y, w, lh)
      partition(right, rightSum, x, y + lh, w, h - lh)
    }
  }

  partition(validItems, total, 0, 0, 1, 1)
  return out
}

export type RelativePerfPoint = {
  date: string
  watchlistIndex: number
  niftyIndex: number
  spreadPct: number
  drawdownPct: number
  niftyDrawdownPct: number
}

export type RelativePerformanceResult = {
  points: RelativePerfPoint[]
  includedSymbols: string[]
  excludedSymbols: string[]
  weightingLabel: 'Equal initial weights' | 'Current position weights'
  startDate: string | null
  endDate: string | null
}

/**
 * Computes rebased (base = 100) hypothetical watchlist vs NIFTY 50 performance
 * strictly on the intersection of valid trading dates (no forward-filling).
 */
export function buildRelativePerformanceSeries(
  items: WatchlistAnalyticsItem[],
  niftySeries: PricePoint[],
  lookback: number,
  weightsBySymbol?: Record<string, number>,
): RelativePerformanceResult {
  const excludedSymbols: string[] = []
  const eligible: { symbol: string; weight: number; map: Map<string, number> }[] = []

  for (const it of items) {
    if (it.volatility_warning || !it.prices.length) {
      excludedSymbols.push(it.symbol)
      continue
    }
    const rawW = weightsBySymbol ? weightsBySymbol[it.symbol] : 1
    if (weightsBySymbol && (!Number.isFinite(rawW) || rawW <= 0)) {
      excludedSymbols.push(it.symbol)
      continue
    }
    const map = new Map<string, number>()
    for (const p of it.prices) {
      if (valid(p.close) && p.close > 0) map.set(p.date, p.close)
    }
    if (map.size < 2) {
      excludedSymbols.push(it.symbol)
      continue
    }
    eligible.push({ symbol: it.symbol, weight: rawW, map })
  }

  const weightingLabel = weightsBySymbol ? 'Current position weights' : 'Equal initial weights'
  if (!eligible.length || niftySeries.length < 2) {
    return {
      points: [],
      includedSymbols: [],
      excludedSymbols,
      weightingLabel,
      startDate: null,
      endDate: null,
    }
  }

  const niftyMap = new Map<string, number>()
  for (const p of niftySeries) {
    if (valid(p.close) && p.close > 0) niftyMap.set(p.date, p.close)
  }

  const commonDates = niftySeries
    .map((p) => p.date)
    .filter((d) => niftyMap.has(d) && eligible.every((e) => e.map.has(d)))
    .slice(-Math.max(2, lookback))

  if (commonDates.length < 2) {
    return {
      points: [],
      includedSymbols: [],
      excludedSymbols: items.map((i) => i.symbol),
      weightingLabel,
      startDate: null,
      endDate: null,
    }
  }

  const d0 = commonDates[0]
  const n0 = niftyMap.get(d0)!
  const totalWeight = eligible.reduce((s, e) => s + e.weight, 0)
  const normWeights = eligible.map((e) => e.weight / totalWeight)
  const basePrices = eligible.map((e) => e.map.get(d0)!)

  let peakBasket = 100
  let peakNifty = 100
  const points: RelativePerfPoint[] = commonDates.map((date) => {
    let basket = 0
    for (let i = 0; i < eligible.length; i++) {
      const p = eligible[i].map.get(date)!
      basket += normWeights[i] * 100 * (p / basePrices[i])
    }
    const nifty = 100 * (niftyMap.get(date)! / n0)
    if (basket > peakBasket) peakBasket = basket
    if (nifty > peakNifty) peakNifty = nifty
    return {
      date,
      watchlistIndex: basket,
      niftyIndex: nifty,
      spreadPct: (basket / 100 - 1 - (nifty / 100 - 1)) * 100,
      drawdownPct: (basket / peakBasket - 1) * 100,
      niftyDrawdownPct: (nifty / peakNifty - 1) * 100,
    }
  })

  return {
    points,
    includedSymbols: eligible.map((e) => e.symbol),
    excludedSymbols,
    weightingLabel,
    startDate: commonDates[0],
    endDate: commonDates[commonDates.length - 1],
  }
}

export type CorrelationCell = {
  corr: number | null
  n: number
  startDate: string | null
  endDate: string | null
}

export type CorrelationMatrixResult = {
  symbols: string[]
  matrix: CorrelationCell[][]
  excludedSymbols: string[]
}

function buildDailyReturns(prices: PricePoint[], lookback: number): Map<string, number> {
  const slice = prices.slice(-(lookback + 1))
  const out = new Map<string, number>()
  for (let i = 1; i < slice.length; i++) {
    const prev = slice[i - 1]
    const curr = slice[i]
    if (valid(prev.close) && valid(curr.close) && prev.close > 0 && curr.close > 0) {
      out.set(curr.date, curr.close / prev.close - 1)
    }
  }
  return out
}

export function computeCorrelationMatrix(
  items: WatchlistAnalyticsItem[],
  lookback: 60 | 126 | 252,
): CorrelationMatrixResult {
  const symbols: string[] = []
  const excludedSymbols: string[] = []
  const returnMaps: Map<string, number>[] = []

  for (const it of items) {
    if (it.volatility_warning || it.prices.length < 2) {
      excludedSymbols.push(it.symbol)
      continue
    }
    symbols.push(it.symbol)
    returnMaps.push(buildDailyReturns(it.prices, lookback))
  }

  const m = symbols.length
  const matrix: CorrelationCell[][] = Array.from({ length: m }, () =>
    Array.from({ length: m }, () => ({ corr: null, n: 0, startDate: null, endDate: null })),
  )

  for (let i = 0; i < m; i++) {
    const mapI = returnMaps[i]
    const datesI = [...mapI.keys()]
    // Diagonal check
    if (datesI.length >= MIN_CORR_SAMPLES) {
      const vals = datesI.map((d) => mapI.get(d)!)
      const mean = vals.reduce((s, v) => s + v, 0) / vals.length
      const variance = vals.reduce((s, v) => s + (v - mean) ** 2, 0)
      matrix[i][i] = {
        corr: variance > 1e-12 ? 1 : null,
        n: datesI.length,
        startDate: datesI[0] ?? null,
        endDate: datesI[datesI.length - 1] ?? null,
      }
    } else {
      matrix[i][i] = {
        corr: null,
        n: datesI.length,
        startDate: datesI[0] ?? null,
        endDate: datesI[datesI.length - 1] ?? null,
      }
    }

    for (let j = i + 1; j < m; j++) {
      const mapJ = returnMaps[j]
      const common = datesI.filter((d) => mapJ.has(d))
      if (common.length < MIN_CORR_SAMPLES) {
        const cell: CorrelationCell = {
          corr: null,
          n: common.length,
          startDate: common[0] ?? null,
          endDate: common[common.length - 1] ?? null,
        }
        matrix[i][j] = cell
        matrix[j][i] = cell
        continue
      }
      const xs = common.map((d) => mapI.get(d)!)
      const ys = common.map((d) => mapJ.get(d)!)
      const n = common.length
      const mx = xs.reduce((s, v) => s + v, 0) / n
      const my = ys.reduce((s, v) => s + v, 0) / n
      let num = 0
      let dx2 = 0
      let dy2 = 0
      for (let k = 0; k < n; k++) {
        const dx = xs[k] - mx
        const dy = ys[k] - my
        num += dx * dy
        dx2 += dx * dx
        dy2 += dy * dy
      }
      const denom = Math.sqrt(dx2 * dy2)
      const rawCorr = denom > 1e-12 ? Math.max(-1, Math.min(1, num / denom)) : null
      const cell: CorrelationCell = {
        corr: rawCorr,
        n,
        startDate: common[0],
        endDate: common[n - 1],
      }
      matrix[i][j] = cell
      matrix[j][i] = cell
    }
  }

  return { symbols, matrix, excludedSymbols }
}

export type HistoricalPortfolioRisk = {
  available: boolean
  reason: string | null
  coveredSymbols: string[]
  excludedSymbols: string[]
  sampleCount: number
  startDate: string | null
  endDate: string | null
  dailyVol: number | null
  annualizedVol: number | null
  weightedIndividualDailyVol: number | null
  diversificationReductionDaily: number | null
  maxDrawdownPct: number | null
  weightedBeta60: number | null
  betaCoveragePct: number
  riskContributions: { symbol: string; capitalWeight: number; riskShare: number }[]
}

export function computeHistoricalPortfolioRisk(
  positions: { symbol: string; value: number }[],
  analyticsBySymbol: Map<string, WatchlistAnalyticsItem>,
  lookback: 60 | 126 = 126,
): HistoricalPortfolioRisk {
  const totalValue = positions.reduce((s, p) => s + (p.value > 0 ? p.value : 0), 0)
  const covered: { symbol: string; value: number; returns: Map<string, number>; item: WatchlistAnalyticsItem }[] = []
  const excludedSymbols: string[] = []

  for (const pos of positions) {
    if (pos.value <= 0) continue
    const item = analyticsBySymbol.get(pos.symbol)
    if (!item || item.volatility_warning || item.prices.length < MIN_CORR_SAMPLES + 1) {
      excludedSymbols.push(pos.symbol)
      continue
    }
    covered.push({
      symbol: pos.symbol,
      value: pos.value,
      returns: buildDailyReturns(item.prices, lookback),
      item,
    })
  }

  // Weighted historical beta60 across beta-eligible positions
  let betaWeightSum = 0
  let betaWeighted = 0
  for (const pos of positions) {
    const item = analyticsBySymbol.get(pos.symbol)
    if (pos.value > 0 && item && !item.volatility_warning && valid(item.beta_60)) {
      betaWeightSum += pos.value
      betaWeighted += pos.value * item.beta_60!
    }
  }
  const weightedBeta60 = betaWeightSum > 0 ? betaWeighted / betaWeightSum : null
  const betaCoveragePct = totalValue > 0 ? (betaWeightSum / totalValue) * 100 : 0

  if (covered.length < 1) {
    return {
      available: false,
      reason: 'Insufficient aligned historical price data for configured positions.',
      coveredSymbols: [],
      excludedSymbols,
      sampleCount: 0,
      startDate: null,
      endDate: null,
      dailyVol: null,
      annualizedVol: null,
      weightedIndividualDailyVol: null,
      diversificationReductionDaily: null,
      maxDrawdownPct: null,
      weightedBeta60,
      betaCoveragePct,
      riskContributions: [],
    }
  }

  const commonDates = [...covered[0].returns.keys()].filter((d) => covered.every((c) => c.returns.has(d)))
  if (commonDates.length < MIN_CORR_SAMPLES) {
    return {
      available: false,
      reason: `Only ${commonDates.length} overlapping trading sessions available (minimum ${MIN_CORR_SAMPLES} required).`,
      coveredSymbols: covered.map((c) => c.symbol),
      excludedSymbols,
      sampleCount: commonDates.length,
      startDate: commonDates[0] ?? null,
      endDate: commonDates[commonDates.length - 1] ?? null,
      dailyVol: null,
      annualizedVol: null,
      weightedIndividualDailyVol: null,
      diversificationReductionDaily: null,
      maxDrawdownPct: null,
      weightedBeta60,
      betaCoveragePct,
      riskContributions: [],
    }
  }

  const n = covered.length
  const T = commonDates.length
  const coveredTotal = covered.reduce((s, c) => s + c.value, 0)
  const w = covered.map((c) => c.value / coveredTotal)
  const series = covered.map((c) => commonDates.map((d) => c.returns.get(d)!))
  const means = series.map((arr) => arr.reduce((s, v) => s + v, 0) / T)

  // Sample covariance matrix (T - 1 denominator)
  const cov: number[][] = Array.from({ length: n }, () => Array(n).fill(0))
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) {
      let sum = 0
      for (let t = 0; t < T; t++) {
        sum += (series[i][t] - means[i]) * (series[j][t] - means[j])
      }
      const c = sum / (T - 1)
      cov[i][j] = c
      cov[j][i] = c
    }
  }

  const sigmaW = Array.from({ length: n }, (_, i) =>
    cov[i].reduce((s, cij, j) => s + cij * w[j], 0),
  )
  const portVar = Math.max(0, w.reduce((s, wi, i) => s + wi * sigmaW[i], 0))
  const dailyVol = Math.sqrt(portVar)
  const annualizedVol = dailyVol * Math.sqrt(252)
  const weightedIndividualDailyVol = w.reduce((s, wi, i) => s + wi * Math.sqrt(Math.max(0, cov[i][i])), 0)
  const diversificationReductionDaily = weightedIndividualDailyVol - dailyVol

  const riskContributions = covered.map((c, i) => ({
    symbol: c.symbol,
    capitalWeight: w[i],
    riskShare: dailyVol > 1e-12 ? (w[i] * sigmaW[i]) / portVar : w[i],
  }))

  // Historical portfolio drawdown on aligned common-date returns
  let level = 1
  let peak = 1
  let maxDd = 0
  for (let t = 0; t < T; t++) {
    let portRet = 0
    for (let i = 0; i < n; i++) portRet += w[i] * series[i][t]
    level *= 1 + portRet
    if (level > peak) peak = level
    const dd = level / peak - 1
    if (dd < maxDd) maxDd = dd
  }

  return {
    available: true,
    reason: null,
    coveredSymbols: covered.map((c) => c.symbol),
    excludedSymbols,
    sampleCount: T,
    startDate: commonDates[0],
    endDate: commonDates[T - 1],
    dailyVol,
    annualizedVol,
    weightedIndividualDailyVol,
    diversificationReductionDaily,
    maxDrawdownPct: maxDd * 100,
    weightedBeta60,
    betaCoveragePct,
    riskContributions,
  }
}

export type ObservationKind =
  | 'data_quality'
  | 'rank_move'
  | 'volume_delivery'
  | 'liquidity'
  | 'model_disagreement'
  | 'ownership_shift'

export type StockObservationItem = {
  kind: ObservationKind
  title: string
  detail: string
  supportingValue: string
}

export type GroupedObservation = {
  symbol: string
  name: string | null
  asOf: string | null
  items: StockObservationItem[]
  priority: number
}

export function buildPersonalObservations(
  rows: Row[],
  analyticsBySymbol: Map<string, WatchlistAnalyticsItem>,
  asOf: string | null,
): GroupedObservation[] {
  const groups: GroupedObservation[] = []

  for (const r of rows) {
    const a = analyticsBySymbol.get(r.symbol)
    const items: StockObservationItem[] = []
    let priority = 0

    if (r.volatility_warning) {
      priority = Math.max(priority, 100)
      items.push({
        kind: 'data_quality',
        title: 'Split / data-quality quarantine',
        detail: r.volatility_warning.reason,
        supportingValue: r.volatility_warning.date,
      })
    } else {
      if (valid(r.rank_change) && Math.abs(r.rank_change) >= 15) {
        priority = Math.max(priority, 60)
        const dir = r.rank_change > 0 ? 'improved' : 'deteriorated'
        items.push({
          kind: 'rank_move',
          title: `Relative-return rank ${dir}`,
          detail: `Moved ${Math.abs(r.rank_change)} places (${r.prior_rank ?? '—'} → ${r.rank ?? '—'}).`,
          supportingValue: `${r.rank_change > 0 ? '+' : ''}${r.rank_change}`,
        })
      }

      if (r.breakout_watch || (valid(r.volume_ratio) && r.volume_ratio >= 1.8)) {
        priority = Math.max(priority, 75)
        const delivProb = valid(r.settlement_delivery_probability)
          ? `${(r.settlement_delivery_probability * 100).toFixed(0)}% high-delivery prob.`
          : null
        items.push({
          kind: 'volume_delivery',
          title: 'Unusual trading volume',
          detail: delivProb
            ? `Trading volume elevated relative to 20d baseline; ${delivProb}`
            : 'Trading volume elevated relative to 20d baseline.',
          supportingValue: valid(r.volume_ratio) ? `${r.volume_ratio.toFixed(2)}× vol` : 'Flagged',
        })
      }

      if (valid(r.liquidity_probability) && r.liquidity_probability >= 0.6) {
        priority = Math.max(priority, 70)
        items.push({
          kind: 'liquidity',
          title: 'Elevated trading-impact probability',
          detail: 'Primary liquidity engine places this stock in the High impact band (>60%).',
          supportingValue: `${(r.liquidity_probability * 100).toFixed(1)}%`,
        })
      }

      if (a?.agreement?.volatility?.level === 'divergent') {
        priority = Math.max(priority, 50)
        items.push({
          kind: 'model_disagreement',
          title: 'Volatility model disagreement',
          detail: 'Primary volatility engine and challenger models diverge beyond tolerance.',
          supportingValue: `${((a.agreement.volatility.spread ?? 0) * 100).toFixed(2)} pp`,
        })
      }

      const promQoq = a?.ownership?.promoter_change_qoq
      const fiiQoq = a?.ownership?.fii_change_qoq
      if ((valid(promQoq) && Math.abs(promQoq) >= 0.5) || (valid(fiiQoq) && Math.abs(fiiQoq) >= 1.0)) {
        priority = Math.max(priority, 40)
        const parts: string[] = []
        if (valid(promQoq) && Math.abs(promQoq) >= 0.5) {
          parts.push(`Promoter ${promQoq > 0 ? '+' : ''}${promQoq.toFixed(2)} pp`)
        }
        if (valid(fiiQoq) && Math.abs(fiiQoq) >= 1.0) {
          parts.push(`FII ${fiiQoq > 0 ? '+' : ''}${fiiQoq.toFixed(2)} pp`)
        }
        items.push({
          kind: 'ownership_shift',
          title: 'Quarterly ownership filing change',
          detail: 'Reported QoQ holding shift in eligible filings.',
          supportingValue: parts.join(' · '),
        })
      }
    }

    if (items.length > 0) {
      groups.push({
        symbol: r.symbol,
        name: r.name,
        asOf,
        items,
        priority,
      })
    }
  }

  return groups.sort((a, b) => b.priority - a.priority || a.symbol.localeCompare(b.symbol))
}

export function validatePositionInput(
  raw: string,
  mode: 'amount' | 'shares',
  close: number | null | undefined,
): { ok: true; quantity: number | null; effectiveValue: number | null } | { ok: false; error: string } {
  const trimmed = raw.trim()
  if (!trimmed) return { ok: true, quantity: null, effectiveValue: null }
  const num = Number(trimmed)
  if (!Number.isFinite(num) || num <= 0) {
    return { ok: false, error: 'Enter a positive number.' }
  }
  if (mode === 'shares') {
    if (!Number.isInteger(num)) {
      return { ok: false, error: 'Shares must be a whole number.' }
    }
    if (num > 10_000_000) {
      return { ok: false, error: 'Share count exceeds 1,00,00,000 limit.' }
    }
    if (!valid(close) || close <= 0) {
      return { ok: false, error: 'Latest verified close is unavailable to value shares.' }
    }
    return { ok: true, quantity: num, effectiveValue: num * close }
  }
  if (num > 1_000_000_000) {
    return { ok: false, error: 'Amount exceeds ₹100 Cr limit.' }
  }
  return { ok: true, quantity: num, effectiveValue: num }
}
