// Batch render quanta before crossing threads. The output stays silent.
class PcmCapture extends AudioWorkletProcessor {
  constructor() {
    super()
    this.samples = new Float32Array(4096)
    this.used = 0
  }

  process(inputs) {
    const channel = inputs[0]?.[0]
    if (!channel) return true
    for (let pos = 0; pos < channel.length;) {
      const count = Math.min(channel.length - pos, this.samples.length - this.used)
      this.samples.set(channel.subarray(pos, pos + count), this.used)
      this.used += count
      pos += count
      if (this.used === this.samples.length) {
        this.port.postMessage(this.samples, [this.samples.buffer])
        this.samples = new Float32Array(4096)
        this.used = 0
      }
    }
    return true
  }
}
registerProcessor('affectlens-pcm', PcmCapture)
