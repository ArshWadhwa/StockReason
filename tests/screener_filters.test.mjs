import assert from 'node:assert/strict'
import test from 'node:test'
import {
  buildDownsideHistogram,
  buildRmsHistogram,
  computeDiscoveryCounts,
  computeStageFunnel,
  DEFAULT_FILTER_STATE,
  evaluateRowMatch,
  filterScreenerRows,
  getActiveFilterChips,
  parseUrlFilters,
  serializeUrlFilters,
} from '../frontend/src/dashboard/screener/screenerFilters.ts'

const sampleRows = [
  {
    symbol: 'CALMTOP',
    name: 'Calm Leader Ltd.',
    rank: 5,
    size: 400,
    percentile: 99,
    quintile: 5,
    rank_change: 12,
    close: 1200,
    ret_21d: 0.08,
    ret_63d: 0.15,
    vol_20d: 0.2,
    vol_60d: 0.22,
    turnover_value: 5e8,
    delivery_pct: 62.5,
    promoter_pct: 55,
    fii_pct: 18,
    volatility_percentile: 18,
    daily_rms_return: 0.012,
    raw_return_floor: -0.075,
    liquidity_probability: 0.08,
    settlement_delivery_probability: 0.72,
    volume_ratio: 1.2,
    breakout_watch: false,
    missing_lookback: false,
    is_fund: false,
    instrument: null,
    volatility_warning: null,
  },
  {
    symbol: 'TURBHIGH',
    name: 'Turbulent High Impact Ltd.',
    rank: 210,
    size: 400,
    percentile: 48,
    quintile: 3,
    rank_change: -15,
    close: 450,
    ret_21d: -0.05,
    ret_63d: -0.1,
    vol_20d: 0.55,
    vol_60d: 0.5,
    turnover_value: 2e7,
    delivery_pct: 32,
    promoter_pct: 40,
    fii_pct: 5,
    volatility_percentile: 88,
    daily_rms_return: 0.038,
    raw_return_floor: -0.19,
    liquidity_probability: 0.74,
    settlement_delivery_probability: 0.35,
    volume_ratio: 2.6,
    breakout_watch: true,
    missing_lookback: false,
    is_fund: false,
    instrument: null,
    volatility_warning: null,
  },
  {
    symbol: 'LIQUIDETF',
    name: 'Liquid Debt ETF',
    rank: 350,
    size: 400,
    percentile: 12,
    quintile: 1,
    rank_change: 0,
    close: 1000,
    ret_21d: 0.005,
    ret_63d: 0.015,
    vol_20d: 0.01,
    vol_60d: 0.01,
    turnover_value: 1e9,
    delivery_pct: 85,
    volatility_percentile: 2,
    daily_rms_return: 0.002,
    raw_return_floor: -0.005,
    liquidity_probability: 0.05,
    settlement_delivery_probability: 0.9,
    volume_ratio: 1.0,
    breakout_watch: false,
    missing_lookback: false,
    is_fund: true,
    instrument: 'liquid_debt',
    volatility_warning: null,
  },
  {
    symbol: 'INTERARCH',
    name: 'Interarch Building',
    rank: 90,
    size: 400,
    percentile: 78,
    quintile: 5,
    rank_change: 5,
    close: 180,
    ret_21d: 0.02,
    ret_63d: 0.04,
    vol_20d: 0.3,
    vol_60d: 0.3,
    turnover_value: 8e7,
    delivery_pct: 45,
    volatility_percentile: 15,
    daily_rms_return: 0.015,
    raw_return_floor: -0.08,
    liquidity_probability: 0.1,
    settlement_delivery_probability: 0.5,
    volume_ratio: 1.1,
    breakout_watch: false,
    missing_lookback: false,
    is_fund: false,
    instrument: null,
    volatility_warning: { date: '2026-12-11', action_date: '2026-11-30', reason: 'Split boundary' },
  },
  {
    symbol: 'NEWLIST',
    name: 'New Listing Ltd.',
    rank: 150,
    size: 400,
    percentile: 62,
    quintile: 4,
    rank_change: 3,
    close: 300,
    ret_21d: 0.01,
    ret_63d: null,
    vol_20d: 0.25,
    vol_60d: null,
    turnover_value: 5e7,
    delivery_pct: 52,
    volatility_percentile: null,
    daily_rms_return: null,
    raw_return_floor: null,
    liquidity_probability: 0.22,
    settlement_delivery_probability: 0.58,
    volume_ratio: 1.4,
    breakout_watch: false,
    missing_lookback: true,
    is_fund: false,
    instrument: null,
    volatility_warning: null,
  },
]

test('discovery counts exclude funds by default and match preset filter results', () => {
  const counts = computeDiscoveryCounts(sampleRows, false)
  assert.equal(counts.basePoolCount, 4)
  assert.equal(counts.hiddenFundsCount, 1)
  assert.equal(counts.topLeadersCount, 1) // INTERARCH quarantined, only CALMTOP counts
  assert.equal(counts.calmCount, 1)
  assert.equal(counts.turbulentCount, 1)
  assert.equal(counts.calmerDiscoveryCount, 1)
  assert.equal(counts.unusualActivityCount, 1)
  assert.equal(counts.highCostCount, 1)
  assert.equal(counts.missingFlaggedCount, 2) // INTERARCH + NEWLIST

  assert.equal(filterScreenerRows(sampleRows, { ...DEFAULT_FILTER_STATE, preset: 'top' }).length, counts.topLeadersCount)
  assert.equal(filterScreenerRows(sampleRows, { ...DEFAULT_FILTER_STATE, preset: 'calm' }).length, counts.calmCount)
  assert.equal(filterScreenerRows(sampleRows, { ...DEFAULT_FILTER_STATE, preset: 'calmer' }).length, counts.calmerDiscoveryCount)
  assert.equal(filterScreenerRows(sampleRows, { ...DEFAULT_FILTER_STATE, preset: 'volume' }).length, counts.unusualActivityCount)
  assert.equal(filterScreenerRows(sampleRows, { ...DEFAULT_FILTER_STATE, preset: 'missing' }).length, counts.missingFlaggedCount)
})

test('downside threshold and RMS range handle negative values and quarantine properly', () => {
  const mild = filterScreenerRows(sampleRows, { ...DEFAULT_FILTER_STATE, minFloor: -0.1 })
  assert.deepEqual(mild.map((r) => r.symbol), ['CALMTOP'])

  const lowRms = filterScreenerRows(sampleRows, { ...DEFAULT_FILTER_STATE, maxRms: 0.02 })
  assert.deepEqual(lowRms.map((r) => r.symbol), ['CALMTOP'])

  const matchCheck = evaluateRowMatch(sampleRows[0], {
    ...DEFAULT_FILTER_STATE,
    minFloor: -0.1,
    maxCostProb: 0.3,
  })
  assert.equal(matchCheck.matched, true)
  assert.equal(matchCheck.reasons.length, 2)
})

test('URL round-trip preserves active filters and chips', () => {
  const state = {
    ...DEFAULT_FILTER_STATE,
    quintiles: [4, 5],
    minFloor: -0.12,
    maxCostProb: 0.3,
    minVolRatio: 2,
    includeFunds: true,
  }
  const params = serializeUrlFilters(state, { universe: 'liquid', view: 'risk' })
  const parsed = parseUrlFilters(params)
  assert.deepEqual(parsed.quintiles, [4, 5])
  assert.equal(parsed.minFloor, -0.12)
  assert.equal(parsed.maxCostProb, 0.3)
  assert.equal(parsed.minVolRatio, 2)
  assert.equal(parsed.includeFunds, true)
  assert.ok(getActiveFilterChips(parsed).length >= 5)
})

test('funnel and histograms reconcile with eligible data', () => {
  const stages = computeStageFunnel(sampleRows, { ...DEFAULT_FILTER_STATE, quintiles: [5] })
  assert.equal(stages[0].count, 4) // equities
  assert.equal(stages[1].count, 2) // eligible (CALMTOP, TURBHIGH)
  assert.equal(stages[2].count, 1) // Q5 (CALMTOP)

  const rms = buildRmsHistogram(sampleRows)
  assert.ok(rms.median != null)
  const floor = buildDownsideHistogram(sampleRows)
  assert.ok(floor.median != null)
})
