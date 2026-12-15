import test from 'node:test'
import assert from 'node:assert/strict'

const {
  getPeriodReturn,
  getRiskDistribution,
  computeTreemapTiles,
  buildRelativePerformanceSeries,
  computeCorrelationMatrix,
  computeHistoricalPortfolioRisk,
  validatePositionInput,
  MIN_CORR_SAMPLES,
} = await import('../frontend/src/dashboard/watchlist/watchlistMetrics.ts')

function makePrices(closes, startDay = 1) {
  return closes.map((close, idx) => ({
    date: `2026-${String(Math.floor((startDay + idx) / 28) + 1).padStart(2, '0')}-${String(((startDay + idx) % 28) + 1).padStart(2, '0')}`,
    close,
  }))
}

test('getPeriodReturn respects volatility_warning and computes price fallback', () => {
  const item = {
    symbol: 'AAA',
    volatility_warning: null,
    extras: { ret_1d: 0.015 },
    prices: makePrices([100, 102, 104, 106, 108, 110]),
  }
  assert.equal(getPeriodReturn(undefined, item, 1), 0.015)
  assert.ok(Math.abs(getPeriodReturn(undefined, item, 5) - 0.1) < 1e-9)
  assert.equal(getPeriodReturn({ volatility_warning: { date: '2026-01-01', reason: 'split' } }, item, 1), null)
})

test('getRiskDistribution classifies Calm, Normal, Turbulent, and Unavailable', () => {
  const rows = [
    { volatility_percentile: 20, volatility_warning: null },
    { volatility_percentile: 50, volatility_warning: null },
    { volatility_percentile: 85, volatility_warning: null },
    { volatility_percentile: 10, volatility_warning: { date: '2026-01-01', reason: 'split' } },
    undefined,
  ]
  const dist = getRiskDistribution(rows, 5)
  assert.deepEqual(dist, { calm: 1, normal: 1, turbulent: 1, unavailable: 2, total: 5 })
})

test('computeTreemapTiles partitions [0,1]x[0,1] without overlap and sums to 1', () => {
  const tiles = computeTreemapTiles([
    { symbol: 'A', weight: 50 },
    { symbol: 'B', weight: 30 },
    { symbol: 'C', weight: 20 },
  ])
  assert.equal(tiles.length, 3)
  const totalArea = tiles.reduce((s, t) => s + t.w * t.h, 0)
  assert.ok(Math.abs(totalArea - 1) < 1e-9)
  for (const t of tiles) {
    assert.ok(t.w > 0 && t.h > 0)
    assert.ok(t.x >= 0 && t.y >= 0 && t.x + t.w <= 1 + 1e-9 && t.y + t.h <= 1 + 1e-9)
  }
})

test('buildRelativePerformanceSeries aligns common dates and computes base-100 index and drawdown', () => {
  const items = [
    { symbol: 'A', volatility_warning: null, prices: makePrices([100, 110, 99]) },
    { symbol: 'B', volatility_warning: null, prices: makePrices([200, 220, 240]) },
  ]
  const nifty = makePrices([1000, 1050, 1000])
  const res = buildRelativePerformanceSeries(items, nifty, 10)
  assert.equal(res.includedSymbols.length, 2)
  assert.equal(res.points.length, 3)
  assert.equal(res.points[0].watchlistIndex, 100)
  assert.equal(res.points[0].niftyIndex, 100)
  // Day 1: A +10% (110), B +10% (110) => equal-weight 110; Nifty 105
  assert.ok(Math.abs(res.points[1].watchlistIndex - 110) < 1e-9)
  assert.ok(Math.abs(res.points[1].niftyIndex - 105) < 1e-9)
  // Day 2: A -1% (99), B +20% (120) => equal-weight 109.5; peak 110 -> dd = (109.5/110 - 1)*100
  assert.ok(Math.abs(res.points[2].watchlistIndex - 109.5) < 1e-9)
  assert.ok(Math.abs(res.points[2].drawdownPct - ((109.5 / 110 - 1) * 100)) < 1e-9)
})

test('computeCorrelationMatrix handles exact +1/-1, constant series, and minimum sample threshold', () => {
  const n = MIN_CORR_SAMPLES + 10
  const dates = Array.from({ length: n + 1 }, (_, i) => `2026-01-${String(i + 1).padStart(2, '0')}`)
  const mk = (fn) => dates.map((date, i) => ({ date, close: fn(i) }))
  // Alternating +2% / -1% returns
  const pA = [100]
  const pB = [100]
  const pConst = [100]
  for (let i = 1; i <= n; i++) {
    const r = i % 2 === 0 ? 0.02 : -0.01
    pA.push(pA[i - 1] * (1 + r))
    pB.push(pB[i - 1] * (1 - r))
    pConst.push(100)
  }
  const items = [
    { symbol: 'A', volatility_warning: null, prices: dates.map((d, i) => ({ date: d, close: pA[i] })) },
    { symbol: 'B', volatility_warning: null, prices: dates.map((d, i) => ({ date: d, close: pB[i] })) },
    { symbol: 'CONST', volatility_warning: null, prices: dates.map((d, i) => ({ date: d, close: pConst[i] })) },
    { symbol: 'SHORT', volatility_warning: null, prices: dates.slice(0, 10).map((d, i) => ({ date: d, close: pA[i] })) },
  ]
  const res = computeCorrelationMatrix(items, 60)
  assert.equal(res.symbols.length, 4)
  // Diagonal valid for A, B; null for CONST and SHORT
  assert.equal(res.matrix[0][0].corr, 1)
  assert.equal(res.matrix[1][1].corr, 1)
  assert.equal(res.matrix[2][2].corr, null)
  assert.equal(res.matrix[3][3].corr, null)
  // A and B are perfectly negatively correlated
  assert.ok(Math.abs(res.matrix[0][1].corr - -1) < 1e-9)
  assert.equal(res.matrix[0][1].corr, res.matrix[1][0].corr)
  // SHORT pair has insufficient overlap
  assert.equal(res.matrix[0][3].corr, null)
})

test('computeHistoricalPortfolioRisk computes covariance-adjusted volatility and diversification', () => {
  const n = 40
  const dates = Array.from({ length: n + 1 }, (_, i) => `2026-02-${String(i + 1).padStart(2, '0')}`)
  const pA = [100]
  const pB = [100]
  for (let i = 1; i <= n; i++) {
    const r = i % 2 === 0 ? 0.02 : -0.02
    pA.push(pA[i - 1] * (1 + r))
    pB.push(pB[i - 1] * (1 - r))
  }
  const map = new Map([
    ['A', { symbol: 'A', volatility_warning: null, beta_60: 1.2, prices: dates.map((d, i) => ({ date: d, close: pA[i] })) }],
    ['B', { symbol: 'B', volatility_warning: null, beta_60: 0.8, prices: dates.map((d, i) => ({ date: d, close: pB[i] })) }],
  ])
  const risk = computeHistoricalPortfolioRisk(
    [
      { symbol: 'A', value: 50000 },
      { symbol: 'B', value: 50000 },
    ],
    map,
    60,
  )
  assert.equal(risk.available, true)
  // Opposite returns with 50/50 weights => portfolio dailyVol ~ 0, weightedIndividualDailyVol ~ 0.02
  assert.ok(risk.dailyVol < 1e-9)
  assert.ok(risk.weightedIndividualDailyVol > 0.019)
  assert.ok(risk.diversificationReductionDaily > 0.019)
  assert.ok(Math.abs(risk.weightedBeta60 - 1.0) < 1e-9)
})

test('validatePositionInput handles empty, negative, fractional shares, and missing close', () => {
  assert.deepEqual(validatePositionInput('', 'amount', 100), { ok: true, quantity: null, effectiveValue: null })
  assert.equal(validatePositionInput('-5', 'amount', 100).ok, false)
  assert.equal(validatePositionInput('2.5', 'shares', 100).ok, false)
  assert.equal(validatePositionInput('10', 'shares', null).ok, false)
  assert.deepEqual(validatePositionInput('10', 'shares', 250), { ok: true, quantity: 10, effectiveValue: 2500 })
})
