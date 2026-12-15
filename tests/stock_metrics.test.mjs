import assert from 'node:assert/strict'
import test from 'node:test'
import {
  buildOhlcBars,
  classifyLiquidityRisk,
  computeBetaScale,
  computeDownsideHorizon,
  computePeriodStats,
  computePositionSimulation,
  percentileOf,
} from '../frontend/src/dashboard/stock/stockMetrics.ts'

test('buildOhlcBars validates OHLC coherence and period stats', () => {
  const prices = [
    { date: '2026-12-09', close: 100 },
    { date: '2026-12-10', close: 110 },
  ]
  const activity = {
    '2026-12-09': { open: 98, high: 102, low: 97, volume: 1000 },
    '2026-12-10': { open: 105, high: 112, low: 104, volume: 1500 },
  }
  const { bars, hasCoherentOhlc } = buildOhlcBars(prices, activity, new Map(), new Map())
  assert.equal(hasCoherentOhlc, true)
  assert.equal(bars.length, 2)
  assert.ok(Math.abs(bars[1].retPrev - 0.1) < 1e-9)

  const stats = computePeriodStats(bars)
  assert.equal(stats.low, 97)
  assert.equal(stats.high, 112)
  assert.ok(Math.abs(stats.periodReturn - 0.1) < 1e-9)
  assert.ok(Math.abs(stats.rangePositionPct - ((110 - 97) / (112 - 97)) * 100) < 1e-6)
})

test('computePositionSimulation separates requested capital from whole-share effective value', () => {
  const sim = computePositionSimulation({
    mode: 'Amount',
    rawInput: '50000',
    close: 115.62,
    dailyRms: 0.0256,
    rawFloor: -0.1264,
    quarantined: false,
  })
  assert.equal(sim.wholeShares, 432)
  assert.ok(Math.abs(sim.effectiveValue - 432 * 115.62) < 1e-6)
  assert.ok(Math.abs(sim.unallocatedCash - (50000 - 432 * 115.62)) < 1e-6)
  assert.ok(Math.abs(sim.dailyRmsInr - sim.effectiveValue * 0.0256) < 1e-6)
  assert.ok(Math.abs(sim.downsideInr - sim.effectiveValue * -0.1264) < 1e-6)
})

test('quarantined state withholds downside horizon and position risk', () => {
  assert.equal(computeDownsideHorizon(301.7, -0.15, true), null)
  const sim = computePositionSimulation({
    mode: 'Amount',
    rawInput: '50000',
    close: 301.7,
    dailyRms: 0.03,
    rawFloor: -0.15,
    quarantined: true,
  })
  assert.equal(sim.dailyRmsInr, null)
  assert.equal(sim.downsideInr, null)
  assert.equal(classifyLiquidityRisk(0.28, true), null)
})

test('classifyLiquidityRisk uses documented 30% and 60% thresholds', () => {
  assert.equal(classifyLiquidityRisk(0.2807, false)?.label, 'Low')
  assert.equal(classifyLiquidityRisk(0.45, false)?.label, 'Watch')
  assert.equal(classifyLiquidityRisk(0.65, false)?.label, 'High')
})

test('computeBetaScale accommodates negative and >2.0 betas without clamping', () => {
  const neg = computeBetaScale(-0.4)
  assert.ok(neg.min < 0)
  assert.equal(neg.regime, 'Inverse / negative')
  const high = computeBetaScale(2.6)
  assert.ok(high.max > 2.5)
  assert.equal(high.regime, 'Aggressive (> 1.2×)')
  assert.equal(percentileOf(5, [1, 3, 5, 7, 9]), 60)
})
