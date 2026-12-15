import { bands as b } from '../constants.ts'
import { valid } from '../format.ts'
import { cost, hideFund, missingRisk, swing, type Row } from '../selectors.ts'
import type { shadow } from '../predictionTypes.ts'

export type ShadowKey = (typeof shadow)[number]
export type ResearchMap = Record<string, Partial<Record<ShadowKey, number | null>>>

export type ScreenerPreset =
  | 'all'
  | 'top'
  | 'calm'
  | 'calmer'
  | 'volume'
  | 'turbulent'
  | 'high'
  | 'missing'

export type ScreenerView =
  | 'overview'
  | 'risk'
  | 'price'
  | 'activity'
  | 'map'
  | 'research'

export type MissingMode = 'include' | 'exclude' | 'only'
export type RankMoveFilter = 'all' | 'up' | 'down'
export type FloorBandFilter = 'all' | 'mild' | 'mid' | 'tail'

export interface ScreenerFilterState {
  preset: ScreenerPreset
  q: string
  includeFunds: boolean
  missingMode: MissingMode
  quarantineOnly: boolean

  // Ranking
  quintiles: number[]
  minRankPct: number | null
  maxRankPct: number | null
  minRank: number | null
  maxRank: number | null
  rankMove: RankMoveFilter

  // Price & performance
  minClose: number | null
  maxClose: number | null
  minRet21d: number | null
  maxRet21d: number | null
  minRet63d: number | null
  maxRet63d: number | null

  // Volatility & downside
  swingBands: Array<0 | 1 | 2>
  minVolPct: number | null
  maxVolPct: number | null
  minRms: number | null
  maxRms: number | null
  maxVol20dDaily: number | null
  minFloor: number | null
  floorBand: FloorBandFilter

  // Trading impact (liquidity_probability)
  costBands: Array<0 | 1 | 2>
  maxCostProb: number | null

  // Trading & settlement delivery
  minVolRatio: number | null
  minDeliveryPct: number | null
  minDeliveryProb: number | null
  minTurnoverCr: number | null
  breakoutOnly: boolean

  // Ownership (only fields verified on RankRow)
  minPromoterPct: number | null
  minFiiPct: number | null

  // Experimental research (requires research=true)
  maxGap1d: number | null
  maxGap21d: number | null
  maxLiqChallenger: number | null
}

export const DEFAULT_FILTER_STATE: ScreenerFilterState = {
  preset: 'all',
  q: '',
  includeFunds: false,
  missingMode: 'include',
  quarantineOnly: false,

  quintiles: [],
  minRankPct: null,
  maxRankPct: null,
  minRank: null,
  maxRank: null,
  rankMove: 'all',

  minClose: null,
  maxClose: null,
  minRet21d: null,
  maxRet21d: null,
  minRet63d: null,
  maxRet63d: null,

  swingBands: [],
  minVolPct: null,
  maxVolPct: null,
  minRms: null,
  maxRms: null,
  maxVol20dDaily: null,
  minFloor: null,
  floorBand: 'all',

  costBands: [],
  maxCostProb: null,

  minVolRatio: null,
  minDeliveryPct: null,
  minDeliveryProb: null,
  minTurnoverCr: null,
  breakoutOnly: false,

  minPromoterPct: null,
  minFiiPct: null,

  maxGap1d: null,
  maxGap21d: null,
  maxLiqChallenger: null,
}

export interface MatchReason {
  key: string
  label: string
  passed: boolean
}

export interface ActiveChip {
  id: string
  label: string
  clear: (state: ScreenerFilterState) => ScreenerFilterState
}

const PRESET_SET = new Set<ScreenerPreset>([
  'all',
  'top',
  'calm',
  'calmer',
  'volume',
  'turbulent',
  'high',
  'missing',
])

const VIEW_SET = new Set<ScreenerView>([
  'overview',
  'risk',
  'price',
  'activity',
  'map',
  'research',
])

function numParam(p: URLSearchParams, k: string): number | null {
  const raw = p.get(k)
  if (raw == null || raw.trim() === '') return null
  const n = Number(raw)
  return Number.isFinite(n) ? n : null
}

function numListParam(p: URLSearchParams, k: string): number[] {
  const raw = p.get(k)
  if (!raw) return []
  return raw
    .split(',')
    .map((s) => Number(s.trim()))
    .filter((n) => Number.isInteger(n))
}

export function parseViewParam(p: URLSearchParams): ScreenerView {
  const raw = p.get('view') || 'overview'
  // Support legacy view aliases seamlessly
  if (raw === 'summary') return 'overview'
  if (raw === 'experimental') return 'research'
  return VIEW_SET.has(raw as ScreenerView) ? (raw as ScreenerView) : 'overview'
}

export function parseUrlFilters(p: URLSearchParams): ScreenerFilterState {
  const presetRaw = (p.get('preset') || 'all') as ScreenerPreset
  const preset = PRESET_SET.has(presetRaw) ? presetRaw : 'all'
  const missingRaw = p.get('missing')
  const missingMode: MissingMode =
    missingRaw === 'only' ? 'only' : missingRaw === 'hide' ? 'exclude' : 'include'
  const floorRaw = p.get('floorBand')
  const floorBand: FloorBandFilter =
    floorRaw === 'mild' || floorRaw === 'mid' || floorRaw === 'tail' ? floorRaw : 'all'
  const moveRaw = p.get('rankMove')
  const rankMove: RankMoveFilter =
    moveRaw === 'up' || moveRaw === 'down' ? moveRaw : 'all'

  return {
    ...DEFAULT_FILTER_STATE,
    preset,
    q: p.get('q') || '',
    includeFunds: p.has('funds'),
    missingMode,
    quarantineOnly: p.has('review'),
    quintiles: numListParam(p, 'group').filter((n) => n >= 1 && n <= 5),
    minRankPct: numParam(p, 'minRankPct'),
    maxRankPct: numParam(p, 'maxRankPct'),
    minRank: numParam(p, 'minRank'),
    maxRank: numParam(p, 'maxRank'),
    rankMove,
    minClose: numParam(p, 'minClose'),
    maxClose: numParam(p, 'maxClose'),
    minRet21d: numParam(p, 'minRet21d'),
    maxRet21d: numParam(p, 'maxRet21d'),
    minRet63d: numParam(p, 'minRet63d'),
    maxRet63d: numParam(p, 'maxRet63d'),
    swingBands: numListParam(p, 'swing').filter((n): n is 0 | 1 | 2 => n === 0 || n === 1 || n === 2),
    minVolPct: numParam(p, 'minVolPct'),
    maxVolPct: numParam(p, 'maxVolPct'),
    minRms: numParam(p, 'minRms'),
    maxRms: numParam(p, 'maxRms'),
    maxVol20dDaily: numParam(p, 'maxVol20d'),
    minFloor: numParam(p, 'bad'),
    floorBand,
    costBands: numListParam(p, 'cost').filter((n): n is 0 | 1 | 2 => n === 0 || n === 1 || n === 2),
    maxCostProb: numParam(p, 'maxCost'),
    minVolRatio: numParam(p, 'minVolRatio'),
    minDeliveryPct: numParam(p, 'minDelPct'),
    minDeliveryProb: numParam(p, 'minDelProb'),
    minTurnoverCr: numParam(p, 'minTurnCr'),
    breakoutOnly: p.get('delivery') === 'watch' || p.has('breakout'),
    minPromoterPct: numParam(p, 'minProm'),
    minFiiPct: numParam(p, 'minFii'),
    maxGap1d: numParam(p, 'maxGap1d'),
    maxGap21d: numParam(p, 'maxGap21d'),
    maxLiqChallenger: numParam(p, 'maxLiqCh'),
  }
}

export function serializeUrlFilters(
  state: ScreenerFilterState,
  extras?: { universe?: string; view?: ScreenerView; sort?: string; order?: string },
): URLSearchParams {
  const p = new URLSearchParams()
  if (extras?.universe) p.set('universe', extras.universe)
  if (extras?.view && extras.view !== 'overview') p.set('view', extras.view)
  if (extras?.sort && extras.sort !== 'rank') p.set('sort', extras.sort)
  if (extras?.order && extras.order !== 'asc') p.set('order', extras.order)

  if (state.preset !== 'all') p.set('preset', state.preset)
  if (state.q.trim()) p.set('q', state.q.trim())
  if (state.includeFunds) p.set('funds', 'show')
  if (state.missingMode === 'only') p.set('missing', 'only')
  else if (state.missingMode === 'exclude') p.set('missing', 'hide')
  if (state.quarantineOnly) p.set('review', '1')

  if (state.quintiles.length) p.set('group', [...state.quintiles].sort((a, b) => a - b).join(','))
  if (state.minRankPct != null) p.set('minRankPct', String(state.minRankPct))
  if (state.maxRankPct != null) p.set('maxRankPct', String(state.maxRankPct))
  if (state.minRank != null) p.set('minRank', String(state.minRank))
  if (state.maxRank != null) p.set('maxRank', String(state.maxRank))
  if (state.rankMove !== 'all') p.set('rankMove', state.rankMove)

  if (state.minClose != null) p.set('minClose', String(state.minClose))
  if (state.maxClose != null) p.set('maxClose', String(state.maxClose))
  if (state.minRet21d != null) p.set('minRet21d', String(state.minRet21d))
  if (state.maxRet21d != null) p.set('maxRet21d', String(state.maxRet21d))
  if (state.minRet63d != null) p.set('minRet63d', String(state.minRet63d))
  if (state.maxRet63d != null) p.set('maxRet63d', String(state.maxRet63d))

  if (state.swingBands.length) p.set('swing', [...state.swingBands].sort((a, b) => a - b).join(','))
  if (state.minVolPct != null) p.set('minVolPct', String(state.minVolPct))
  if (state.maxVolPct != null) p.set('maxVolPct', String(state.maxVolPct))
  if (state.minRms != null) p.set('minRms', String(state.minRms))
  if (state.maxRms != null) p.set('maxRms', String(state.maxRms))
  if (state.maxVol20dDaily != null) p.set('maxVol20d', String(state.maxVol20dDaily))
  if (state.minFloor != null) p.set('bad', String(state.minFloor))
  if (state.floorBand !== 'all') p.set('floorBand', state.floorBand)

  if (state.costBands.length) p.set('cost', [...state.costBands].sort((a, b) => a - b).join(','))
  if (state.maxCostProb != null) p.set('maxCost', String(state.maxCostProb))

  if (state.minVolRatio != null) p.set('minVolRatio', String(state.minVolRatio))
  if (state.minDeliveryPct != null) p.set('minDelPct', String(state.minDeliveryPct))
  if (state.minDeliveryProb != null) p.set('minDelProb', String(state.minDeliveryProb))
  if (state.minTurnoverCr != null) p.set('minTurnCr', String(state.minTurnoverCr))
  if (state.breakoutOnly) p.set('delivery', 'watch')

  if (state.minPromoterPct != null) p.set('minProm', String(state.minPromoterPct))
  if (state.minFiiPct != null) p.set('minFii', String(state.minFiiPct))

  if (state.maxGap1d != null) p.set('maxGap1d', String(state.maxGap1d))
  if (state.maxGap21d != null) p.set('maxGap21d', String(state.maxGap21d))
  if (state.maxLiqChallenger != null) p.set('maxLiqCh', String(state.maxLiqChallenger))

  return p
}

export function needsResearchFetch(state: ScreenerFilterState, view: ScreenerView): boolean {
  return (
    view === 'research' ||
    state.maxGap1d != null ||
    state.maxGap21d != null ||
    state.maxLiqChallenger != null
  )
}

export function matchesPreset(r: Row, preset: ScreenerPreset): boolean {
  if (preset === 'all') return true
  if (preset === 'top') return !r.volatility_warning && r.quintile === b.top
  if (preset === 'calm') return swing(r) === 0
  if (preset === 'turbulent') return swing(r) === 2
  if (preset === 'high') return cost(r) === 2
  if (preset === 'calmer') {
    return (
      !r.volatility_warning &&
      r.is_fund === false &&
      r.quintile === b.top &&
      cost(r) === 0 &&
      swing(r) !== null &&
      r.volatility_percentile! <= b.lowerHalf &&
      r.missing_lookback === false &&
      valid(r.raw_return_floor)
    )
  }
  if (preset === 'volume') return r.breakout_watch === true
  if (preset === 'missing') return missingRisk(r) || !!r.volatility_warning
  return true
}

export function evaluateRowMatch(
  r: Row,
  state: ScreenerFilterState,
  researchRow?: Partial<Record<ShadowKey, number | null>>,
): { matched: boolean; reasons: MatchReason[] } {
  const reasons: MatchReason[] = []
  const warn = !!r.volatility_warning

  // 1. Fund / ETF exclusion
  if (!state.includeFunds && hideFund(r)) {
    return { matched: false, reasons: [{ key: 'fund', label: 'Excluded fund/ETF', passed: false }] }
  }

  // 2. Quarantine / Missing mode
  if (state.quarantineOnly) {
    if (!warn) return { matched: false, reasons: [] }
    reasons.push({ key: 'review', label: 'Flagged for corporate-action quarantine', passed: true })
  }
  if (state.missingMode === 'exclude' && (missingRisk(r) || warn)) {
    return { matched: false, reasons: [] }
  }
  if (state.missingMode === 'only' && !missingRisk(r) && !warn) {
    return { matched: false, reasons: [] }
  }

  // 3. Preset
  if (state.preset !== 'all') {
    if (!matchesPreset(r, state.preset)) return { matched: false, reasons: [] }
    const presetLabels: Record<Exclude<ScreenerPreset, 'all'>, string> = {
      top: 'Matches Return Rank Leaders (Top 20% / Q5)',
      calm: 'Matches Lower Volatility regime (Calm ≤ 25th pct)',
      calmer: 'Matches Rank & Risk Discovery (Q5, Calm/Lower-half vol, <30% impact)',
      volume: 'Matches Unusual Trading Activity (Vol ≥ 2× & Delivery Prob < 50%)',
      turbulent: 'Matches Turbulent Volatility regime (≥ 75th pct)',
      high: 'Matches Elevated Trading-Impact Risk (> 60% prob)',
      missing: 'Has missing lookback or quarantined estimates',
    }
    reasons.push({ key: 'preset', label: presetLabels[state.preset], passed: true })
  }

  // 4. Local search
  if (state.q.trim()) {
    const q = state.q.trim().toLowerCase()
    const hit =
      r.symbol.toLowerCase().includes(q) || (r.name || '').toLowerCase().includes(q)
    if (!hit) return { matched: false, reasons: [] }
    reasons.push({ key: 'q', label: `Matches search "${state.q.trim()}"`, passed: true })
  }

  // 5. Ranking criteria
  if (state.quintiles.length > 0) {
    if (warn || !state.quintiles.includes(r.quintile)) return { matched: false, reasons: [] }
    reasons.push({
      key: 'quintiles',
      label: `In selected rank group${state.quintiles.length > 1 ? 's' : ''} (Q${r.quintile})`,
      passed: true,
    })
  }
  if (state.minRankPct != null) {
    if (warn || !valid(r.percentile) || r.percentile < state.minRankPct)
      return { matched: false, reasons: [] }
    reasons.push({
      key: 'minRankPct',
      label: `Rank percentile ≥ ${state.minRankPct}% (${r.percentile.toFixed(1)}%)`,
      passed: true,
    })
  }
  if (state.maxRankPct != null) {
    if (warn || !valid(r.percentile) || r.percentile > state.maxRankPct)
      return { matched: false, reasons: [] }
  }
  if (state.minRank != null) {
    if (warn || !valid(r.rank) || r.rank < state.minRank) return { matched: false, reasons: [] }
  }
  if (state.maxRank != null) {
    if (warn || !valid(r.rank) || r.rank > state.maxRank) return { matched: false, reasons: [] }
    reasons.push({ key: 'maxRank', label: `Rank #${r.rank} ≤ #${state.maxRank}`, passed: true })
  }
  if (state.rankMove === 'up') {
    if (warn || !valid(r.rank_change) || r.rank_change <= 0) return { matched: false, reasons: [] }
    reasons.push({ key: 'rankMove', label: `Moved up ${r.rank_change} places`, passed: true })
  } else if (state.rankMove === 'down') {
    if (warn || !valid(r.rank_change) || r.rank_change >= 0) return { matched: false, reasons: [] }
    reasons.push({ key: 'rankMove', label: `Moved down ${Math.abs(r.rank_change)} places`, passed: true })
  }

  // 6. Price & performance
  if (state.minClose != null && (!valid(r.close) || r.close < state.minClose))
    return { matched: false, reasons: [] }
  if (state.maxClose != null && (!valid(r.close) || r.close > state.maxClose))
    return { matched: false, reasons: [] }
  if (state.minRet21d != null && (warn || !valid(r.ret_21d) || r.ret_21d < state.minRet21d))
    return { matched: false, reasons: [] }
  if (state.maxRet21d != null && (warn || !valid(r.ret_21d) || r.ret_21d > state.maxRet21d))
    return { matched: false, reasons: [] }
  if (state.minRet63d != null && (warn || !valid(r.ret_63d) || r.ret_63d < state.minRet63d))
    return { matched: false, reasons: [] }
  if (state.maxRet63d != null && (warn || !valid(r.ret_63d) || r.ret_63d > state.maxRet63d))
    return { matched: false, reasons: [] }

  // 7. Volatility & Downside
  if (state.swingBands.length > 0) {
    const s = swing(r)
    if (s === null || !state.swingBands.includes(s)) return { matched: false, reasons: [] }
    const names = ['Calm', 'Normal', 'Turbulent']
    reasons.push({ key: 'swing', label: `Volatility regime: ${names[s]}`, passed: true })
  }
  if (state.minVolPct != null) {
    if (warn || !valid(r.volatility_percentile) || r.volatility_percentile < state.minVolPct)
      return { matched: false, reasons: [] }
  }
  if (state.maxVolPct != null) {
    if (warn || !valid(r.volatility_percentile) || r.volatility_percentile > state.maxVolPct)
      return { matched: false, reasons: [] }
    reasons.push({
      key: 'maxVolPct',
      label: `Volatility percentile ≤ ${state.maxVolPct} (${r.volatility_percentile.toFixed(0)}/100)`,
      passed: true,
    })
  }
  if (state.minRms != null) {
    if (warn || !valid(r.daily_rms_return) || r.daily_rms_return < state.minRms)
      return { matched: false, reasons: [] }
  }
  if (state.maxRms != null) {
    if (warn || !valid(r.daily_rms_return) || r.daily_rms_return > state.maxRms)
      return { matched: false, reasons: [] }
    reasons.push({
      key: 'maxRms',
      label: `Expected daily RMS ≤ ±${(state.maxRms * 100).toFixed(2)}% (±${(r.daily_rms_return * 100).toFixed(2)}%)`,
      passed: true,
    })
  }
  if (state.maxVol20dDaily != null) {
    if (warn || !valid(r.vol_20d) || r.vol_20d / Math.sqrt(252) > state.maxVol20dDaily)
      return { matched: false, reasons: [] }
  }
  if (state.minFloor != null) {
    if (warn || !valid(r.raw_return_floor) || r.raw_return_floor < state.minFloor)
      return { matched: false, reasons: [] }
    reasons.push({
      key: 'minFloor',
      label: `21d downside estimate no worse than ${(state.minFloor * 100).toFixed(1)}% (${(r.raw_return_floor * 100).toFixed(2)}%)`,
      passed: true,
    })
  }
  if (state.floorBand !== 'all') {
    if (warn || !valid(r.raw_return_floor)) return { matched: false, reasons: [] }
    if (state.floorBand === 'mild' && !(r.raw_return_floor > -0.1))
      return { matched: false, reasons: [] }
    if (state.floorBand === 'mid' && !(r.raw_return_floor <= -0.1 && r.raw_return_floor >= -0.15))
      return { matched: false, reasons: [] }
    if (state.floorBand === 'tail' && !(r.raw_return_floor < -0.15))
      return { matched: false, reasons: [] }
    reasons.push({ key: 'floorBand', label: `Downside band: ${state.floorBand}`, passed: true })
  }

  // 8. Trading Impact
  if (state.costBands.length > 0) {
    const c = cost(r)
    if (c === null || !state.costBands.includes(c)) return { matched: false, reasons: [] }
    const names = ['Lower (<30%)', 'Intermediate (30–60%)', 'Higher (>60%)']
    reasons.push({ key: 'cost', label: `Trading-impact band: ${names[c]}`, passed: true })
  }
  if (state.maxCostProb != null) {
    if (warn || !valid(r.liquidity_probability) || r.liquidity_probability > state.maxCostProb)
      return { matched: false, reasons: [] }
    reasons.push({
      key: 'maxCostProb',
      label: `Trading-impact prob ≤ ${(state.maxCostProb * 100).toFixed(0)}% (${(r.liquidity_probability * 100).toFixed(1)}%)`,
      passed: true,
    })
  }

  // 9. Trading & Settlement Delivery
  if (state.minVolRatio != null) {
    if (!valid(r.volume_ratio) || r.volume_ratio < state.minVolRatio)
      return { matched: false, reasons: [] }
    reasons.push({
      key: 'minVolRatio',
      label: `Relative volume ≥ ${state.minVolRatio.toFixed(1)}× (${r.volume_ratio.toFixed(2)}×)`,
      passed: true,
    })
  }
  if (state.minDeliveryPct != null) {
    if (!valid(r.delivery_pct) || r.delivery_pct < state.minDeliveryPct)
      return { matched: false, reasons: [] }
    reasons.push({
      key: 'minDeliveryPct',
      label: `Observed delivery ≥ ${state.minDeliveryPct.toFixed(0)}% (${r.delivery_pct.toFixed(1)}%)`,
      passed: true,
    })
  }
  if (state.minDeliveryProb != null) {
    if (
      !valid(r.settlement_delivery_probability) ||
      r.settlement_delivery_probability < state.minDeliveryProb
    )
      return { matched: false, reasons: [] }
    reasons.push({
      key: 'minDeliveryProb',
      label: `Predicted delivery prob ≥ ${(state.minDeliveryProb * 100).toFixed(0)}% (${(r.settlement_delivery_probability * 100).toFixed(1)}%)`,
      passed: true,
    })
  }
  if (state.minTurnoverCr != null) {
    if (!valid(r.turnover_value) || r.turnover_value / 1e7 < state.minTurnoverCr)
      return { matched: false, reasons: [] }
  }
  if (state.breakoutOnly) {
    if (r.breakout_watch !== true) return { matched: false, reasons: [] }
    reasons.push({
      key: 'breakoutOnly',
      label: 'Unusual activity flag (Vol ≥ 2× & Delivery Prob < 50%)',
      passed: true,
    })
  }

  // 10. Ownership (only promoter_pct & fii_pct are on RankRow)
  if (state.minPromoterPct != null) {
    if (!valid(r.promoter_pct) || r.promoter_pct < state.minPromoterPct)
      return { matched: false, reasons: [] }
  }
  if (state.minFiiPct != null) {
    if (!valid(r.fii_pct) || r.fii_pct < state.minFiiPct)
      return { matched: false, reasons: [] }
  }

  // 11. Experimental Research
  if (state.maxGap1d != null) {
    const v = researchRow?.gap_1d
    if (!valid(v) || v > state.maxGap1d) return { matched: false, reasons: [] }
  }
  if (state.maxGap21d != null) {
    const v = researchRow?.gap_21d
    if (!valid(v) || v > state.maxGap21d) return { matched: false, reasons: [] }
  }
  if (state.maxLiqChallenger != null) {
    const v = researchRow?.liquidity_challenger
    if (!valid(v) || v > state.maxLiqChallenger) return { matched: false, reasons: [] }
  }

  return { matched: true, reasons }
}

export function filterScreenerRows(
  rows: Row[],
  state: ScreenerFilterState,
  researchMap?: ResearchMap,
): Row[] {
  return rows.filter((r) => evaluateRowMatch(r, state, researchMap?.[r.symbol]).matched)
}

export function hasMeaningfulFilters(state: ScreenerFilterState): boolean {
  return (
    state.preset !== 'all' ||
    state.q.trim() !== '' ||
    state.missingMode !== 'include' ||
    state.quarantineOnly ||
    state.quintiles.length > 0 ||
    state.minRankPct != null ||
    state.maxRankPct != null ||
    state.minRank != null ||
    state.maxRank != null ||
    state.rankMove !== 'all' ||
    state.minClose != null ||
    state.maxClose != null ||
    state.minRet21d != null ||
    state.maxRet21d != null ||
    state.minRet63d != null ||
    state.maxRet63d != null ||
    state.swingBands.length > 0 ||
    state.minVolPct != null ||
    state.maxVolPct != null ||
    state.minRms != null ||
    state.maxRms != null ||
    state.maxVol20dDaily != null ||
    state.minFloor != null ||
    state.floorBand !== 'all' ||
    state.costBands.length > 0 ||
    state.maxCostProb != null ||
    state.minVolRatio != null ||
    state.minDeliveryPct != null ||
    state.minDeliveryProb != null ||
    state.minTurnoverCr != null ||
    state.breakoutOnly ||
    state.minPromoterPct != null ||
    state.minFiiPct != null ||
    state.maxGap1d != null ||
    state.maxGap21d != null ||
    state.maxLiqChallenger != null
  )
}

export interface FunnelStage {
  id: string
  label: string
  count: number
  color: string
  description: string
}

export function computeStageFunnel(
  pool: Row[],
  state: ScreenerFilterState,
  researchMap?: ResearchMap,
): FunnelStage[] {
  // Stage 1: Universe (respecting fund exclusion toggle)
  const universeRows = state.includeFunds ? pool : pool.filter((r) => !hideFund(r))
  // Stage 2: Eligible risk data (not quarantined, not missing lookback)
  const eligibleRows = universeRows.filter((r) => !r.volatility_warning && !missingRisk(r))
  // Stage 3: Ranking criteria (preset rank / quintile / percentile / rank range / rankMove)
  const rankState: ScreenerFilterState = {
    ...DEFAULT_FILTER_STATE,
    includeFunds: state.includeFunds,
    preset: state.preset === 'top' || state.preset === 'calmer' ? state.preset : 'all',
    quintiles: state.quintiles,
    minRankPct: state.minRankPct,
    maxRankPct: state.maxRankPct,
    minRank: state.minRank,
    maxRank: state.maxRank,
    rankMove: state.rankMove,
  }
  const afterRank = (state.missingMode === 'only' || state.quarantineOnly ? universeRows : eligibleRows).filter(
    (r) => evaluateRowMatch(r, rankState).matched,
  )
  // Stage 4: Risk criteria (volatility + downside + trading impact)
  const riskState: ScreenerFilterState = {
    ...rankState,
    preset: state.preset,
    missingMode: state.missingMode,
    quarantineOnly: state.quarantineOnly,
    swingBands: state.swingBands,
    minVolPct: state.minVolPct,
    maxVolPct: state.maxVolPct,
    minRms: state.minRms,
    maxRms: state.maxRms,
    maxVol20dDaily: state.maxVol20dDaily,
    minFloor: state.minFloor,
    floorBand: state.floorBand,
    costBands: state.costBands,
    maxCostProb: state.maxCostProb,
  }
  const afterRisk = universeRows.filter((r) => evaluateRowMatch(r, riskState).matched)
  // Stage 5: Final matching (adds price, activity, ownership, experimental, search)
  const finalRows = universeRows.filter(
    (r) => evaluateRowMatch(r, state, researchMap?.[r.symbol]).matched,
  )

  return [
    {
      id: 'universe',
      label: state.includeFunds ? 'Universe (all)' : 'Equities universe',
      count: universeRows.length,
      color: '#94A3B8',
      description: state.includeFunds
        ? 'All listings in selected universe'
        : 'Listings in selected universe excluding funds & ETFs',
    },
    {
      id: 'eligible',
      label: 'Eligible risk data',
      count: eligibleRows.length,
      color: '#60A5FA',
      description: 'Listings with complete lookback and no active quarantine',
    },
    {
      id: 'ranking',
      label: 'Ranking criteria',
      count: afterRank.length,
      color: '#A78BFA',
      description: 'After applying rank, quintile, and rank-movement filters',
    },
    {
      id: 'risk',
      label: 'Risk & impact criteria',
      count: afterRisk.length,
      color: '#F59E0B',
      description: 'After applying volatility, downside, and trading-impact filters',
    },
    {
      id: 'matching',
      label: 'Matching stocks',
      count: finalRows.length,
      color: '#10B981',
      description: 'Final matching stocks including activity, price, ownership & search',
    },
  ]
}

export function getActiveFilterChips(state: ScreenerFilterState): ActiveChip[] {
  const chips: ActiveChip[] = []
  const presetNames: Record<Exclude<ScreenerPreset, 'all'>, string> = {
    top: 'Preset: Return Rank Leaders',
    calm: 'Preset: Lower Volatility',
    calmer: 'Preset: Rank & Risk Discovery',
    volume: 'Preset: Unusual Trading Activity',
    turbulent: 'Preset: Turbulent Stocks',
    high: 'Preset: Elevated Trading Impact',
    missing: 'Preset: Missing / Flagged',
  }
  if (state.preset !== 'all') {
    chips.push({
      id: 'preset',
      label: presetNames[state.preset],
      clear: (s) => ({ ...s, preset: 'all' }),
    })
  }
  if (state.q.trim()) {
    chips.push({
      id: 'q',
      label: `Search: "${state.q.trim()}"`,
      clear: (s) => ({ ...s, q: '' }),
    })
  }
  if (state.includeFunds) {
    chips.push({
      id: 'funds',
      label: 'Funds & ETFs: Included',
      clear: (s) => ({ ...s, includeFunds: false }),
    })
  }
  if (state.missingMode === 'exclude') {
    chips.push({
      id: 'missing',
      label: 'Estimates: Complete only',
      clear: (s) => ({ ...s, missingMode: 'include' }),
    })
  } else if (state.missingMode === 'only') {
    chips.push({
      id: 'missing',
      label: 'Estimates: Missing / flagged only',
      clear: (s) => ({ ...s, missingMode: 'include' }),
    })
  }
  if (state.quarantineOnly) {
    chips.push({
      id: 'review',
      label: 'Quarantined only',
      clear: (s) => ({ ...s, quarantineOnly: false }),
    })
  }
  if (state.quintiles.length) {
    const qLabels = [...state.quintiles]
      .sort((a, b) => b - a)
      .map((q) => (q === 5 ? 'Q5 (Top 20%)' : `Q${q}`))
    chips.push({
      id: 'quintiles',
      label: `Rank group: ${qLabels.join(', ')}`,
      clear: (s) => ({ ...s, quintiles: [] }),
    })
  }
  if (state.minRankPct != null || state.maxRankPct != null) {
    const lo = state.minRankPct ?? 0
    const hi = state.maxRankPct ?? 100
    chips.push({
      id: 'rankPct',
      label: `Rank pct: ${lo}%–${hi}%`,
      clear: (s) => ({ ...s, minRankPct: null, maxRankPct: null }),
    })
  }
  if (state.minRank != null || state.maxRank != null) {
    chips.push({
      id: 'rankRange',
      label: `Rank: #${state.minRank ?? 1}–#${state.maxRank ?? 'N'}`,
      clear: (s) => ({ ...s, minRank: null, maxRank: null }),
    })
  }
  if (state.rankMove !== 'all') {
    chips.push({
      id: 'rankMove',
      label: `Rank move: ${state.rankMove === 'up' ? 'Moved up' : 'Moved down'}`,
      clear: (s) => ({ ...s, rankMove: 'all' }),
    })
  }
  if (state.swingBands.length) {
    const names = ['Calm', 'Normal', 'Turbulent']
    chips.push({
      id: 'swing',
      label: `Volatility: ${state.swingBands.map((i) => names[i]).join(', ')}`,
      clear: (s) => ({ ...s, swingBands: [] }),
    })
  }
  if (state.minVolPct != null || state.maxVolPct != null) {
    chips.push({
      id: 'volPct',
      label: `Vol pct: ${state.minVolPct ?? 0}–${state.maxVolPct ?? 100}`,
      clear: (s) => ({ ...s, minVolPct: null, maxVolPct: null }),
    })
  }
  if (state.minRms != null || state.maxRms != null) {
    const lo = state.minRms != null ? `${(state.minRms * 100).toFixed(1)}%` : '0%'
    const hi = state.maxRms != null ? `${(state.maxRms * 100).toFixed(1)}%` : 'max'
    chips.push({
      id: 'rms',
      label: `Daily variability: ${lo}–${hi}`,
      clear: (s) => ({ ...s, minRms: null, maxRms: null }),
    })
  }
  if (state.minFloor != null) {
    chips.push({
      id: 'minFloor',
      label: `Downside: No worse than ${(state.minFloor * 100).toFixed(0)}%`,
      clear: (s) => ({ ...s, minFloor: null }),
    })
  }
  if (state.floorBand !== 'all') {
    chips.push({
      id: 'floorBand',
      label: `Downside band: ${state.floorBand}`,
      clear: (s) => ({ ...s, floorBand: 'all' }),
    })
  }
  if (state.costBands.length) {
    const names = ['Lower (<30%)', 'Intermediate (30–60%)', 'Higher (>60%)']
    chips.push({
      id: 'cost',
      label: `Trading impact: ${state.costBands.map((i) => names[i]).join(', ')}`,
      clear: (s) => ({ ...s, costBands: [] }),
    })
  }
  if (state.maxCostProb != null) {
    chips.push({
      id: 'maxCost',
      label: `Trading impact: ≤ ${(state.maxCostProb * 100).toFixed(0)}%`,
      clear: (s) => ({ ...s, maxCostProb: null }),
    })
  }
  if (state.minClose != null || state.maxClose != null) {
    chips.push({
      id: 'close',
      label: `Price: ₹${state.minClose ?? 0}–₹${state.maxClose ?? '∞'}`,
      clear: (s) => ({ ...s, minClose: null, maxClose: null }),
    })
  }
  if (state.minRet21d != null || state.maxRet21d != null) {
    chips.push({
      id: 'ret21d',
      label: `1M return: ${state.minRet21d != null ? `${(state.minRet21d * 100).toFixed(0)}%` : '−∞'} to ${state.maxRet21d != null ? `${(state.maxRet21d * 100).toFixed(0)}%` : '+∞'}`,
      clear: (s) => ({ ...s, minRet21d: null, maxRet21d: null }),
    })
  }
  if (state.minVolRatio != null) {
    chips.push({
      id: 'volRatio',
      label: `Volume: ≥ ${state.minVolRatio.toFixed(1)}×`,
      clear: (s) => ({ ...s, minVolRatio: null }),
    })
  }
  if (state.minDeliveryPct != null) {
    chips.push({
      id: 'delPct',
      label: `Observed delivery: ≥ ${state.minDeliveryPct.toFixed(0)}%`,
      clear: (s) => ({ ...s, minDeliveryPct: null }),
    })
  }
  if (state.minDeliveryProb != null) {
    chips.push({
      id: 'delProb',
      label: `Delivery prob: ≥ ${(state.minDeliveryProb * 100).toFixed(0)}%`,
      clear: (s) => ({ ...s, minDeliveryProb: null }),
    })
  }
  if (state.minTurnoverCr != null) {
    chips.push({
      id: 'turnCr',
      label: `Traded value: ≥ ₹${state.minTurnoverCr} Cr`,
      clear: (s) => ({ ...s, minTurnoverCr: null }),
    })
  }
  if (state.breakoutOnly) {
    chips.push({
      id: 'breakout',
      label: 'Unusual activity flag',
      clear: (s) => ({ ...s, breakoutOnly: false }),
    })
  }
  if (state.minPromoterPct != null) {
    chips.push({
      id: 'prom',
      label: `Promoter: ≥ ${state.minPromoterPct}%`,
      clear: (s) => ({ ...s, minPromoterPct: null }),
    })
  }
  if (state.minFiiPct != null) {
    chips.push({
      id: 'fii',
      label: `FII: ≥ ${state.minFiiPct}%`,
      clear: (s) => ({ ...s, minFiiPct: null }),
    })
  }
  if (state.maxGap1d != null) {
    chips.push({
      id: 'gap1d',
      label: `1d gap prob (Exp.): ≤ ${(state.maxGap1d * 100).toFixed(1)}%`,
      clear: (s) => ({ ...s, maxGap1d: null }),
    })
  }
  if (state.maxGap21d != null) {
    chips.push({
      id: 'gap21d',
      label: `21d gap prob (Exp.): ≤ ${(state.maxGap21d * 100).toFixed(0)}%`,
      clear: (s) => ({ ...s, maxGap21d: null }),
    })
  }
  if (state.maxLiqChallenger != null) {
    chips.push({
      id: 'liqCh',
      label: `Liq. challenger (Exp.): ≤ ${(state.maxLiqChallenger * 100).toFixed(0)}%`,
      clear: (s) => ({ ...s, maxLiqChallenger: null }),
    })
  }

  return chips
}

export interface DiscoveryCounts {
  basePoolCount: number
  hiddenFundsCount: number
  topLeadersCount: number
  calmCount: number
  normalCount: number
  turbulentCount: number
  calmerDiscoveryCount: number
  unusualActivityCount: number
  highCostCount: number
  missingFlaggedCount: number
  quintileCounts: Array<{ quintile: number; count: number; minRank: number | null; maxRank: number | null }>
}

export function computeDiscoveryCounts(pool: Row[], includeFunds: boolean): DiscoveryCounts {
  const visiblePool = includeFunds ? pool : pool.filter((r) => !hideFund(r))
  const hiddenFundsCount = pool.filter((r) => hideFund(r)).length

  const qBuckets = [1, 2, 3, 4, 5].map((q) => {
    const items = visiblePool.filter((r) => !r.volatility_warning && r.quintile === q)
    const ranks = items.map((r) => r.rank).filter((n) => valid(n))
    return {
      quintile: q,
      count: items.length,
      minRank: ranks.length ? Math.min(...ranks) : null,
      maxRank: ranks.length ? Math.max(...ranks) : null,
    }
  })

  return {
    basePoolCount: visiblePool.length,
    hiddenFundsCount,
    topLeadersCount: visiblePool.filter((r) => matchesPreset(r, 'top')).length,
    calmCount: visiblePool.filter((r) => swing(r) === 0).length,
    normalCount: visiblePool.filter((r) => swing(r) === 1).length,
    turbulentCount: visiblePool.filter((r) => swing(r) === 2).length,
    calmerDiscoveryCount: visiblePool.filter((r) => matchesPreset(r, 'calmer')).length,
    unusualActivityCount: visiblePool.filter((r) => matchesPreset(r, 'volume')).length,
    highCostCount: visiblePool.filter((r) => matchesPreset(r, 'high')).length,
    missingFlaggedCount: visiblePool.filter((r) => matchesPreset(r, 'missing')).length,
    quintileCounts: qBuckets,
  }
}

export interface HistogramBin {
  label: string
  min: number
  max: number
  count: number
}

export function buildRmsHistogram(rows: Row[]): { bins: HistogramBin[]; median: number | null } {
  const edges = [0, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.06, Infinity]
  const labels = ['<1%', '1–1.5%', '1.5–2%', '2–2.5%', '2.5–3%', '3–4%', '4–6%', '6%+']
  const vals = rows
    .filter((r) => !r.volatility_warning && valid(r.daily_rms_return))
    .map((r) => r.daily_rms_return!)
    .sort((a, b) => a - b)

  const bins: HistogramBin[] = labels.map((label, i) => ({
    label,
    min: edges[i],
    max: edges[i + 1],
    count: vals.filter((v) => v >= edges[i] && v < edges[i + 1]).length,
  }))
  const median = vals.length ? vals[Math.floor(vals.length / 2)] : null
  return { bins, median }
}

export function buildDownsideHistogram(rows: Row[]): { bins: HistogramBin[]; median: number | null } {
  // Ordered from deepest downside (left) to mildest (right)
  const edges = [-Infinity, -0.25, -0.2, -0.15, -0.1, -0.075, -0.05, Infinity]
  const labels = ['<−25%', '−25..−20', '−20..−15', '−15..−10', '−10..−7.5', '−7.5..−5', '>−5%']
  const vals = rows
    .filter((r) => !r.volatility_warning && valid(r.raw_return_floor))
    .map((r) => r.raw_return_floor!)
    .sort((a, b) => a - b)

  const bins: HistogramBin[] = labels.map((label, i) => ({
    label,
    min: edges[i],
    max: edges[i + 1],
    count: vals.filter((v) => v >= edges[i] && v < edges[i + 1]).length,
  }))
  const median = vals.length ? vals[Math.floor(vals.length / 2)] : null
  return { bins, median }
}
