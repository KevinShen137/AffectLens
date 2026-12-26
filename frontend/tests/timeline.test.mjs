import test from 'node:test'
import assert from 'node:assert/strict'
import { nearestPoint, chartSamples } from '../src/utils/timeline.ts'

test('nearest point matches scan at ties, edges, sparse timestamps and random seeks', () => {
  const points = [{ t: 1 }, { t: 3 }, { t: 8 }]
  assert.equal(nearestPoint([], 0), null)
  for (let t = -2; t < 12; t += 0.125) {
    const reference = points.reduce((a,b) => Math.abs(a.t-t) <= Math.abs(b.t-t) ? a : b)
    assert.equal(nearestPoint(points, t), reference)
  }
})

test('24k samples use logarithmic lookups and chart preserves endpoints and peaks', () => {
  const points = Array.from({length: 24000}, (_,t) => ({
    t, stress_score: t === 16481 ? 99 : 1, cognitive_load_score: t === 127 ? 98 : 2,
    valence: t === 19803 ? -1 : 0,
  }))
  let reads = 0
  const observed = new Proxy(points, {get(target, key) { reads++; return target[key] }})
  assert.equal(nearestPoint(observed, 21987.4).t, 21987)
  assert.ok(reads < 25)
  const samples = chartSamples(points)
  assert.ok(samples.length <= 1200)
  for (const i of [0, 127, 16481, 19803, 23999]) assert.ok(samples.includes(points[i]))
})
