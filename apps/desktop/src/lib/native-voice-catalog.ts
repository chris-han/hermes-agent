import { NATIVE_MODEL_INVENTORY, nativeDial, type NativeReason, nativeReasons } from './native-duplex-contract'
import { resolveSiblingWsUrl } from './sibling-ws-url'

export interface VoiceRoute { connectionId: null | string; profile: string; endpoint: string; locale: string }
export type VoiceAction = 'list' | 'download' | 'preview'
export interface NativeVoice {
  id: string
  label: string
  style: string
  state: 'bundled' | 'installed' | 'available' | 'unavailable'
  preview: boolean
  bytes: number
}
export interface LiveCatalog {
  voices: NativeVoice[]
  selected: string | null
  rate: 1 | 1.2
  reason: NativeReason | 'idle' | 'unavailable'
}

const TENSOR_BYTES = 2252800
const knownId = (value: unknown): value is string => typeof value === 'string' && /^[a-z][a-z0-9_]{0,31}$/.test(value)

function validateEntry(entry: NativeVoice, ids: Set<string>) {
  if (!entry || !knownId(entry.id) || ids.has(entry.id) ||
    typeof entry.label !== 'string' || !/^[A-Za-z][A-Za-z0-9 -]{0,39}$/.test(entry.label) ||
    typeof entry.style !== 'string' || !/^[A-Za-z\p{Script=Han}][A-Za-z\p{Script=Han} ·-]{0,63}$/u.test(entry.style) ||
    entry.bytes !== TENSOR_BYTES || typeof entry.preview !== 'boolean' ||
    !['bundled', 'available', 'installed', 'unavailable'].includes(entry.state)) {
    throw new Error('Invalid Live voice')
  }

  ids.add(entry.id)
}

export function checkCatalog(payload: Record<string, unknown>): LiveCatalog {
  const { selected, reason, voices, rate } = payload

  if (!Array.isArray(voices) || !voices.length || voices.length > 16 ||
    (rate !== 1 && rate !== 1.2) ||
    ![...nativeReasons, 'idle', 'unavailable'].includes(String(reason)) || typeof reason !== 'string' ||
    !(selected === null || knownId(selected))) { throw new Error('Invalid Live catalog') }

  const ids = new Set<string>()
  let bundled = 0

  for (const entry of voices as NativeVoice[]) {
    validateEntry(entry, ids)

    if (entry.state === 'bundled') { bundled += 1 }
  }

  if (bundled > 1 || (selected !== null && !ids.has(selected)) ||
    (reason === 'ready' && !voices.some(v => v.id === selected && ['bundled', 'installed'].includes(v.state)))) {
    throw new Error('Invalid Live selection')
  }

  return { selected, reason: reason as LiveCatalog['reason'], voices, rate }
}

type CatalogMessage = Record<string, unknown>

function sameReply(msg: CatalogMessage, epoch: string, profile: string, voice: string, instance?: string):
  msg is CatalogMessage & { instance: string } {
  return msg.epoch === epoch && msg.profile === profile && msg.model === NATIVE_MODEL_INVENTORY &&
    msg.voice === voice && typeof msg.instance === 'string' && Boolean(msg.instance) &&
    (instance === undefined || instance === msg.instance)
}

function previewClip(msg: CatalogMessage) {
  if (msg.type !== 'voice.preview' || typeof msg.size !== 'number' || msg.size <= 0 ||
      msg.size > 8 * 96000 || msg.size % 2 !== 0 ||
      typeof msg.sha256 !== 'string' || !/^[0-9a-f]{64}$/.test(msg.sha256)) {
    throw new Error('Invalid Live preview')
  }

  return { size: msg.size, hash: msg.sha256 }
}

async function verified(data: ArrayBuffer, hash: string) {
  const bytes = new Uint8Array(await crypto.subtle.digest('SHA-256', data))

  return Array.from(bytes, value => value.toString(16).padStart(2, '0')).join('') === hash
}

/** Single-use native ticket. Settings can never send a Chat id, audio or Start. */
export async function requestNativeVoices(
  route: VoiceRoute, action: VoiceAction, voice: string, signal: AbortSignal,
  progress?: (received: number, total: number) => void
): Promise<LiveCatalog | undefined> {
  signal.throwIfAborted()
  const fresh = await resolveSiblingWsUrl(route, '/api/ws', { native: route.endpoint })
  signal.throwIfAborted()
  const { url, protocols } = nativeDial(fresh, route.endpoint)
  const epoch = crypto.randomUUID()

  return new Promise((resolve, reject) => {
    const live = new WebSocket(url, protocols)
    live.binaryType = 'arraybuffer'
    let closed = false
    let received = 0
    let committed = false
    let instance: string | undefined
    let clip: { size: number; hash: string } | undefined
    let player: AudioContext | undefined
    let source: AudioBufferSourceNode | undefined
    let started = false

    const finish = (error?: Error, value?: LiveCatalog) => {
      if (closed) { return }
      closed = true
      clearTimeout(timer)
      signal.removeEventListener('abort', cancel)
      live.close()

      if (source) {
        source.onended = null

        if (started) { source.stop() }
        source.disconnect()
      }

      void player?.close().catch(() => {})

      if (error) { reject(error) } else { resolve(value) }
    }

    const cancel = () => finish(new Error('Live settings request ended'))
    const timer = setTimeout(cancel, 20_000)
    signal.addEventListener('abort', cancel, { once: true })
    live.onerror = live.onclose = cancel

    live.onopen = () => {
      if (closed || live.protocol !== 'hermes-duplex-v1') { return cancel() }

      live.send(JSON.stringify({ type: 'voice.catalog', epoch, profile: route.profile, locale: route.locale, action, voice }))
    }

    async function play(data: ArrayBuffer, expected: { size: number; hash: string }) {
      if (data.byteLength !== expected.size || !await verified(data, expected.hash)) { return cancel() }

      if (closed) { return }
      player = new AudioContext()
      const pcm = new Int16Array(data)
      const buffer = player.createBuffer(1, pcm.length, 48000)
      buffer.getChannelData(0).set(Float32Array.from(pcm, sample => sample / 32768))
      await player.resume()

      if (closed) { return }
      source = player.createBufferSource()
      source.buffer = buffer
      source.connect(player.destination)
      source.onended = () => finish()
      source.start()
      started = true
    }

    function download(msg: CatalogMessage) {
      if (!committed && msg.type === 'voice.progress' && msg.total === TENSOR_BYTES &&
          typeof msg.received === 'number' && Number.isInteger(msg.received) && msg.received > received && msg.received <= msg.total) {
        received = msg.received
        progress?.(received, msg.total)
      } else if (!committed && msg.type === 'voice.staged' && received === TENSOR_BYTES) {
        committed = true
        live.send(JSON.stringify({ type: 'voice.commit', epoch }))
      } else if (committed && msg.type === 'voice.installed') {
        finish()
      } else { cancel() }
    }

    live.onmessage = ({ data }) => {
      if (closed) { return }

      try {
        if (data instanceof ArrayBuffer && action === 'preview' && clip) {
          const expected = clip
          clip = undefined
          void play(data, expected).catch(cancel)

          return
        }

        if (typeof data !== 'string' || data.length > 16384) { return cancel() }

        const msg = JSON.parse(data) as Record<string, unknown>

        if (!sameReply(msg, epoch, route.profile, voice, instance)) { return cancel() }

        if (action === 'preview' && !instance) {
          clip = previewClip(msg)
        } else if (action === 'list' && msg.type === 'voice.catalog.status') {
          finish(undefined, checkCatalog(msg))
        } else if (action === 'download') {
          download(msg)
        } else { cancel() }

        instance = msg.instance
      } catch { cancel() }
    }
  })
}
