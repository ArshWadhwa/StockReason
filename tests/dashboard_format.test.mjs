import assert from 'node:assert/strict'
import test from 'node:test'
import {count, day, fixed, inr, pct, rankPercentile, rankQuintile, signed} from '../frontend/src/dashboard/format.ts'

test('formats INR and counts in Indian grouping',()=>{
  assert.match(inr(1234567.45),/^₹12,34,567\.45$/)
  assert.equal(count(1234567),'12,34,567')
})
test('uses distinct display for null and real zero',()=>{
  assert.equal(pct(null),'—')
  assert.equal(fixed(NaN),'—')
  assert.equal(pct(0),'0.00%')
  assert.equal(signed(-.0125,' pp'),'−1.25 pp')
})
test('formats ISO dates without timezone drift and handles dates missing from a source',()=>{
  assert.equal(day('2026-11-23'),'23 Nov 2026')
  assert.equal(day('2026'),'2026')
  assert.equal(day(undefined),'—')
})
test('matches the documented rank percentile and quintile boundaries',()=>{
  assert.equal(rankPercentile(1,100),100)
  assert.equal(rankPercentile(100,100),1)
  assert.equal(rankPercentile(101,100),null)
  assert.equal(rankQuintile(20,100),5)
  assert.equal(rankQuintile(21,100),4)
  assert.equal(rankQuintile(100,100),1)
  assert.equal(rankQuintile(0,0),null)
})
