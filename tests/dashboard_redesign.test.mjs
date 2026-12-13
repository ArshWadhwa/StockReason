import { test } from 'node:test'
import assert from 'node:assert/strict'
import { chance, change, share, money, dateText, traded } from '../frontend/src/dashboard/format.ts'
import {
  summary,
  swing,
  cost,
  calmer,
  filterRows,
  sortRows,
  join,
} from '../frontend/src/dashboard/selectors.ts'
import { devSetting } from '../frontend/src/dashboard/constants.ts'
const r = {
  instrument: null,
  settlement_delivery_probability: 0.5,
  symbol: 'TEST',
  quintile: 5,
  rank: 1,
  volatility_percentile: 25,
  liquidity_probability: 0.1,
  raw_return_floor: -0.081,
  missing_lookback: false,
  is_fund: false,
}
test('prices, signed decimals, percentage points and missing data', () => {
  assert.equal(money(1234567.45), '₹12,34,567.45')
  assert.equal(change(-0.081), '−8.1%')
  assert.equal(change(0.065), '+6.5%')
  assert.equal(share(45.25), '45.3%')
  assert.equal(share(0), '0.0%')
  assert.equal(chance(0.51), '51%')
  assert.equal(chance(0.001), '<1%')
  assert.equal(chance(0.999), '>99%')
  assert.equal(traded(4500000), '₹45 lakh')
  assert.equal(dateText('2026-12-11'), 'Fri, 11 Dec 2026')
  for (const format of [chance, share, change, money, traded]) assert.equal(format(null), null)
})
test('display bands include their documented edges', () => {
  assert.deepEqual(
    [null, 0, 25, 25.1, 74.9, 75, 100].map((volatility_percentile) => swing({ volatility_percentile })),
    [null, 0, 0, 1, 1, 2, 2],
  )
  assert.deepEqual(
    [null, 0, 0.299, 0.3, 0.6, 0.601].map((liquidity_probability) => cost({ liquidity_probability })),
    [null, 0, 0, 1, 1, 2],
  )
})
test('company shortlist excludes funds, unknown eligibility, missing and flagged data', () => {
  assert.ok(calmer({ ...r, volatility_percentile: 50 }))
  for (const patch of [
    { is_fund: true },
    { is_fund: null },
    { volatility_warning: {} },
    { missing_lookback: true },
    { quintile: 4 },
    { volatility_percentile: 50.1 },
    { liquidity_probability: 0.3 },
    { raw_return_floor: null },
  ])
    assert.equal(calmer({ ...r, ...patch }), false)
  assert.equal(join(r, undefined, { TEST: 'fund' }).is_fund, true)
})
test('summary variants and omitted estimates', () => {
  assert.equal(summary({}, 21), '')
  for (const [i, words] of [
    'less than most stocks',
    'about as much as a typical stock',
    'more than most stocks',
  ].entries())
    assert.ok(summary({ volatility_percentile: [10, 55, 80][i] }, 21).includes(words))
  for (const [i, label] of ['low', 'medium', 'high'].entries())
    assert.equal(
      summary({ liquidity_probability: [0, 0.3, 0.8][i] }, 21),
      'Trading cost risk is ' + label + '.',
    )
  for (const [i, label] of ['bottom', 'lower', 'middle', 'next', 'top'].entries())
    assert.equal(summary({ quintile: i + 1 }, 21), 'The model ranks it in the ' + label + ' 20%.')
  assert.equal(
    summary({ raw_return_floor: -0.081 }, 21),
    'About 1 time in 10, the return is estimated at −8.10% or worse.',
  )
  assert.equal(
    summary({ breakout_watch: true }, 21),
    'Volume is high today, but high delivery is not expected.',
  )
  assert.equal(summary({ breakout_watch: false }, 21), '')
  assert.doesNotMatch(summary({ ...r, volatility_warning: {} }, 21), /8\.10%|Trading cost risk is/)
})
test('counts match shared filters and missing values sort last', () => {
  const rows = [
    r,
    { ...r, is_fund: true, instrument: 'liquid_debt' },
    { ...r, volatility_percentile: 75 },
    { ...r, volatility_warning: {} },
    { ...r, volatility_percentile: null },
  ]
  const run = (q) => filterRows(rows, new URLSearchParams(q))
  assert.equal(run('preset=calm').length, run('swing=0').length)
  assert.equal(run('preset=turbulent').length, 1)
  assert.equal(run('preset=calmer&funds=show').length, 1)
  assert.equal(run('missing=only').length, 1)
  for (const desc of [true, false])
    assert.equal(sortRows([rows[4], r], 'volatility_percentile', desc).at(-1), rows[4])
})
test('developer preference and query overrides', () => {
  assert.equal(devSetting('', null), false)
  assert.equal(devSetting('', 'true'), true)
  assert.equal(devSetting('?dev=1', 'false'), true)
  assert.equal(devSetting('?dev=0', 'true'), false)
})
