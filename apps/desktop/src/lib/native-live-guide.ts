import type { VoiceScope } from './native-duplex-contract'

/** One presentation offer for an authenticated result, local to its Live owner.
 * Neither the speaker nor the transport supplies a route or an executable command. */
export interface LiveGuide {
  readonly actionId: string
  readonly target: 'voice.live'
  readonly scope: Readonly<VoiceScope>
  readonly speechEpoch: string
  readonly origin: number
  readonly generation: number
  readonly playedSamples: number
  readonly audibleAt: number
  readonly expiresAt: number
  readonly signal: AbortSignal
  claim(): boolean
}

export function liveGuideCandidate(value: unknown, scope: VoiceScope, origin: number, generation: number) {
  if (!value || typeof value !== 'object' || Object.keys(value).length !== 2) { return }
  const { target, speechEpoch } = value as Record<string, unknown>
  if (target !== 'voice.live' || typeof speechEpoch !== 'string' || !/^[a-f0-9]{32}$/.test(speechEpoch)) { return }

  const owner = new AbortController()
  let issued = false
  let timer: ReturnType<typeof setTimeout>

  return {
    revoke() {
      clearTimeout(timer)
      owner.abort()
    },
    heard(playedSamples: number, expire: () => void): LiveGuide | undefined {
      if (issued || owner.signal.aborted) { return }
      issued = true
      const audibleAt = performance.now()
      const expiresAt = audibleAt + 15_000
      let claimed = false
      timer = setTimeout(expire, expiresAt - audibleAt)

      return {
        actionId: crypto.randomUUID(), target, scope, speechEpoch, origin, generation, audibleAt, expiresAt,
        playedSamples, signal: owner.signal,
        claim() {
          if (claimed || owner.signal.aborted || performance.now() >= expiresAt) { return false }
          claimed = true

          return true
        }
      }
    }
  }
}
