import {test} from 'node:test'
import assert from 'node:assert/strict'
import { subscribeSessionProgress } from '../src/api/client.ts'

test('dropped SSE recovers terminal status and unsubscribe prevents late updates', async () => {
  let source, retry
  const updates = []
  globalThis.window = {
    setTimeout: callback => { retry = callback; return 7 },
    clearTimeout: () => {},
  }
  globalThis.EventSource = class {
    constructor() { source = this }
    close() { this.closed = true }
  }
  let status = 'processing'
  globalThis.fetch = async () => ({ ok: true, json: async () => ({status}) })
  const stop = subscribeSessionProgress('id', item => updates.push(item.status))
  const first = source
  first.onerror(new Error('offline'))
  await retry()
  assert.notEqual(first, source)
  assert.ok(first.closed)
  first.onmessage({ data: '{"status":"failed"}' })
  status = 'completed'
  const second = source
  source.onerror(new Error('offline'))
  await retry()
  assert.equal(source, second)
  assert.ok(source.closed)
  assert.deepEqual(updates, ['processing', 'completed'])
  stop()
  const cancel = subscribeSessionProgress('id', item => updates.push(item.status))
  source.onerror(new Error('offline'))
  cancel()
  await retry()
  assert.equal(updates.length, 2)
})
