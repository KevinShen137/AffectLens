import test from 'node:test'
import assert from 'node:assert/strict'

test('worklet batches mono PCM without losing samples at irregular render boundaries', async () => {
  const messages = []
  let Capture
  globalThis.AudioWorkletProcessor = class {
    port = { postMessage: (value, transfer) => messages.push(structuredClone(value, { transfer })) }
  }
  globalThis.registerProcessor = (id, impl) => {
    assert.equal(id, 'affectlens-pcm')
    Capture = impl
  }
  await import('../public/pcm-capture.js')
  const proc = new Capture()
  assert.equal(proc.process([]), true)
  const signal = Float32Array.from({length: 12300}, (_, i) => Math.sin(i / 100))
  for (let i = 0; i < signal.length; i += 271) {
    proc.process([[signal.subarray(i, i + 271)]])
  }
  assert.equal(messages.length, 3)
  messages.forEach((frame, i) => {
    assert.deepEqual(frame, signal.subarray(i * 4096, (i + 1) * 4096))
  })
})
