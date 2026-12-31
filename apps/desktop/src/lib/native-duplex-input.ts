/** Bundled by Vite as an isolated audio rendering module.
 * Transfer each 80 ms mono block once. No speaker samples enter this port.
 */
declare const currentFrame: number
declare const sampleRate: number
declare class AudioWorkletProcessor { readonly port: MessagePort }
declare function registerProcessor(name: string, processor: typeof AudioWorkletProcessor): void

class MicrophoneInput extends AudioWorkletProcessor {
  private samples = new Float32Array(1280)
  private next?: number
  private offset = 0
  private readonly readyAt = currentFrame + this.samples.length
  private ready = false

  process(inputs: Float32Array[][]) {
    const channel = inputs[0]?.[0]

    if (sampleRate !== 16000 || (this.next !== undefined && this.next !== currentFrame)) {
      this.port.postMessage(null)

      return false
    }

    if (!channel?.length) {
      if (this.next === undefined) {
        // Chromium can skip or repeat early quanta while the graph starts.
        // Run one block without a source before connecting the microphone.
        if (!this.ready && currentFrame >= this.readyAt) {
          this.ready = true
          this.port.postMessage('ready')
        }

        return true
      }

      this.port.postMessage(null)

      return false
    }

    this.next = currentFrame + channel.length
    let source = 0

    while (source < channel.length) {
      const count = Math.min(this.samples.length - this.offset, channel.length - source)
      this.samples.set(channel.subarray(source, source + count), this.offset)
      this.offset += count
      source += count

      if (this.offset === this.samples.length) {
        const samples = this.samples
        const position = currentFrame + source - samples.length
        this.port.postMessage({ position, samples }, [samples.buffer])
        this.samples = new Float32Array(1280)
        this.offset = 0
      }
    }

    return true
  }
}

registerProcessor('hermes-native-input', MicrophoneInput)

export {}
