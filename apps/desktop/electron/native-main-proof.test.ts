import { createPublicKey, verify } from 'node:crypto'

import { expect, test } from 'vitest'

import { NativeMainProof } from './native-main-proof'
import type { NativeForegroundApproval, NativeOperationObservation } from './native-protected-window'

function challenge(domain: string, fields: Record<string,string>): Uint8Array {
  return Buffer.from(domain + '\x00' + JSON.stringify({
    ...fields, expires: new Date(Date.now() + 25_000).toISOString(), nonce: '1'.repeat(64)
  }))
}

test('original ephemeral P-256 key signs exact startup identity and one genuine foreground decision', async () => {
  const original = new NativeMainProof(), sibling = new NativeMainProof()
  const pub = original.publicLaunchKey()
  const binding = { issuer:'launcher', registration:'unique', device:'fixture-device', launch:'original', window:'window',
    user:'actor', workspace:'workspace', organization:'org', session:'ws:one', fingerprint:pub.keyFingerprint }
  original.bindOriginalRegistration(binding)
  const identity = challenge('semantier.native-main.identity.v1',binding)
  expect(verify('sha256',identity,createPublicKey(pub.publicKeyPem),original.signIdentityChallenge(identity))).toBe(true)
  expect(() => sibling.signIdentityChallenge(identity)).toThrow()
  expect(() => original.signIdentityChallenge(challenge('semantier.native-main.identity.v1',{...binding,window:'foreign'}))).toThrow()

  const observed: NativeOperationObservation = { operation:'native.effect', selectionDigest:'2'.repeat(64),
    summary:'Approve once', detail:'Synthetic selection' }
  const gesture = challenge('semantier.native-main.gesture.v1',{ action:'allow_once', session:binding.session,
    operation:observed.operation, selection:observed.selectionDigest })
  const last = challenge('semantier.native-main.gesture.v1',{ action:'last_send', session:binding.session,
    operation:observed.operation, selection:observed.selectionDigest, permit:'4'.repeat(64) })
  let admitted = 0, revalidated = 0
  const transport = {
    prepare: async () => gesture,
    admit: async (signature: Uint8Array, _signal: AbortSignal, proveLastSend: (challenge: Uint8Array) => Promise<Uint8Array>) => {
      expect(verify('sha256',gesture,createPublicKey(pub.publicKeyPem),signature)).toBe(true)
      expect(verify('sha256',last,createPublicKey(pub.publicKeyPem),await proveLastSend(last))).toBe(true)
      await expect(proveLastSend(last)).rejects.toThrow()
      admitted++; return 'fixture'
    }
  }
  const cancelled: NativeForegroundApproval = { dispose() {}, async runOnce() { return {status:'DENIED'} } }
  const foreground: NativeForegroundApproval = { dispose() {}, async runOnce(expected, observe, dispatch) {
    expect(await observe()).toEqual(expected)
    const value = await dispatch(expected,new AbortController().signal,async () => { revalidated++ })
    return {status:'RETURNED',value}
  } }
  expect((await original.approveGesture(cancelled,observed,async () => observed,transport)).status).toBe('DENIED')
  expect(admitted).toBe(0)
  expect(await original.approveGesture(foreground,observed,async () => observed,transport)).toEqual({status:'RETURNED',value:'fixture'})
  expect(admitted).toBe(1)
  expect(revalidated).toBe(1)
  await expect(original.approveGesture(foreground,{...observed,selectionDigest:'3'.repeat(64)},async () => observed,transport)).rejects.toThrow()
  original.close()
  expect(() => original.signIdentityChallenge(identity)).toThrow()
})
