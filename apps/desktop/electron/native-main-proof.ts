import { createHash, generateKeyPairSync, type KeyObject, sign } from 'node:crypto'

import type { NativeForegroundApproval, NativeOperationObservation } from './native-protected-window'

type LaunchPublicKey = Readonly<{ publicKeyPem: string; keyFingerprint: string }>
type IdentityBinding = Readonly<{
  issuer: string; registration: string; device: string; launch: string; window: string
  user: string; workspace: string; organization: string; session: string
  fingerprint: string
}>
type GestureTransport<T> = Readonly<{
  prepare: () => Promise<Uint8Array>
  admit: (signature: Uint8Array, signal: AbortSignal,
    proveLastSend: (challenge: Uint8Array) => Promise<Uint8Array>) => Promise<T>
}>
type Observe = () => Promise<NativeOperationObservation>

function unavailable(): never { throw new Error('Original native main proof unavailable.') }
const hex = /^[a-f0-9]{64}$/

function decodeChallenge(message: Uint8Array, domain: string, keys: string[]): Record<string,string> {
  if (!(message instanceof Uint8Array) || message.byteLength > 4096) { unavailable() }
  const raw = Buffer.from(message)
  const prefix = Buffer.from(domain + '\x00','ascii')
  if (!raw.subarray(0,prefix.length).equals(prefix)) { unavailable() }
  const body: unknown = JSON.parse(raw.subarray(prefix.length).toString('ascii'))
  if (!body || typeof body !== 'object' || Array.isArray(body) ||
      Object.keys(body).sort().join(',') !== keys.slice().sort().join(',')) { unavailable() }
  const value = body as Record<string,string>
  if (Object.values(value).some(x => typeof x !== 'string' || !x || x.length > 512) || !hex.test(value.nonce)) { unavailable() }
  const expiry = Date.parse(value.expires)
  if (!Number.isFinite(expiry) || expiry <= Date.now() || expiry - Date.now() > 31_000) { unavailable() }
  return value
}

/** Created only by the original native main's trusted startup owner.
 * Public material may travel only through its independently trusted launch
 * registration. No renderer RPC exposes a private key or generic sign method.
 * A process/SID observer or device ticket cannot establish this registration.
 */
export class NativeMainProof {
  #key: KeyObject | null
  #public: LaunchPublicKey
  #binding: IdentityBinding | null = null

  constructor() {
    const pair = generateKeyPairSync('ec', { namedCurve: 'prime256v1' })
    const der = pair.publicKey.export({ format: 'der', type: 'spki' })
    this.#key = pair.privateKey
    this.#public = Object.freeze({
      publicKeyPem: pair.publicKey.export({ format: 'pem', type: 'spki' }).toString(),
      keyFingerprint: createHash('sha256').update(der).digest('hex')
    })
  }

  publicLaunchKey(): LaunchPublicKey { return this.#public }

  /** Trusted launcher response; no renderer/worker registration endpoint. */
  bindOriginalRegistration(binding: IdentityBinding): void {
    if (!this.#key || this.#binding || binding.fingerprint !== this.#public.keyFingerprint ||
        Object.keys(binding).sort().join(',') !== ['issuer','registration','device','launch','window','user','workspace','organization','session','fingerprint'].sort().join(',') ||
        Object.values(binding).some(x => typeof x !== 'string' || !x || x.length > 256)) { unavailable() }
    this.#binding = Object.freeze({ ...binding })
  }

  signIdentityChallenge(message: Uint8Array): Uint8Array {
    const key = this.#key, binding = this.#binding
    if (!key || !binding) { unavailable() }
    const actual = decodeChallenge(message, 'semantier.native-main.identity.v1', [...Object.keys(binding),'expires','nonce'])
    if (Object.entries(binding).some(([k,v]) => actual[k] !== v)) { unavailable() }
    return sign('sha256', message, key)
  }

  /** Only the trusted original-window modal can issue the gesture signature. */
  async approveGesture<T>(foreground: NativeForegroundApproval, expected: NativeOperationObservation,
    observe: Observe, transport: GestureTransport<T>) {
    const binding = this.#binding
    if (!this.#key || !binding) { unavailable() }
    const challenge = await transport.prepare()
    const actual = decodeChallenge(challenge, 'semantier.native-main.gesture.v1',
      ['action','session','operation','selection','expires','nonce'])
    if (actual.action !== 'allow_once' || actual.session !== binding.session ||
        actual.operation !== expected.operation || actual.selection !== expected.selectionDigest) { unavailable() }
    return foreground.runOnce(expected, observe, async (_selected, signal, current) => {
      signal.throwIfAborted()
      const key = this.#key
      if (!key || this.#binding !== binding) { unavailable() }
      decodeChallenge(challenge, 'semantier.native-main.gesture.v1',
        ['action','session','operation','selection','expires','nonce'])
      const signature = sign('sha256', challenge, key)
      let used = false
      // This callback is only for a second proof submitted by the original
      // native main through the existing active operation. It cannot dispatch.
      const proveLastSend = async (second: Uint8Array): Promise<Uint8Array> => {
        if (used) { unavailable() }
        used = true
        const proof = decodeChallenge(second, 'semantier.native-main.gesture.v1',
          ['action','session','operation','selection','permit','expires','nonce'])
        if (proof.action !== 'last_send' || proof.session !== binding.session ||
            proof.operation !== expected.operation || proof.selection !== expected.selectionDigest ||
            !hex.test(proof.permit)) { unavailable() }
        signal.throwIfAborted()
        await current() // the existing original-window final revalidation, exactly once.
        if (this.#key !== key || this.#binding !== binding) { unavailable() }
        signal.throwIfAborted()
        return sign('sha256', second, key)
      }
      return transport.admit(signature, signal, proveLastSend)
    })
  }

  close(): void {
    this.#key = null
    this.#binding = null
  }
}
