import { setTimeout as sleep } from 'node:timers/promises'

import type { NativeMainProof } from './native-main-proof'

/** Native addon is loaded by the incumbent original main only, from the
 * verified installed package. Never export this to a renderer/preload. */
export type NativeRpcExchange = (endpoint: string, request: Buffer) => Promise<Buffer>
type Reply = Record<string, unknown>

function refuse(): never { throw new Error('Protected native exchange unavailable.') }

function parse(response: Buffer): Reply {
  if (!Buffer.isBuffer(response) || response.length < 1 || response.length > 65536) { refuse() }
  const value: unknown = JSON.parse(response.toString('utf8'))
  if (!value || typeof value !== 'object' || Array.isArray(value)) { refuse() }
  return value as Reply
}

function challenge(reply: Reply): Uint8Array {
  if (Object.keys(reply).join(',') !== 'challenge' || typeof reply.challenge !== 'string' ||
      reply.challenge.length < 4 || reply.challenge.length > 5464) { refuse() }
  const value = Buffer.from(reply.challenge,'base64')
  if (value.toString('base64') !== reply.challenge || value.length > 4096) { refuse() }
  return value
}

/** One exact original-main occurrence. No selection, account, Work or
 * plugin arguments are transmitted; those are observed by the existing host. */
export class OriginalNativeRpcSession {
  readonly #send: NativeRpcExchange
  readonly #endpoint: string
  #state: 'new' | 'authenticated' | 'prepared' | 'invoking' | 'closed' = 'new'

  constructor(send: NativeRpcExchange, endpoint: string) {
    if (typeof send !== 'function' || !/^st-protected-[a-f0-9]{32}$/.test(endpoint)) { refuse() }
    this.#send = send
    this.#endpoint = endpoint
  }

  async #call(step: string, signature?: Uint8Array): Promise<Reply> {
    const request = Buffer.from(JSON.stringify(signature ? {step,signature:Buffer.from(signature).toString('base64')} : {step}))
    return parse(await this.#send(this.#endpoint,request))
  }

  async authenticate(proof: NativeMainProof): Promise<void> {
    if (this.#state !== 'new') { refuse() }
    // Registration binding has already been obtained over trusted native startup;
    // merely receiving this challenge cannot register a new key.
    try {
      const message = challenge(await this.#call('begin'))
      const result = await this.#call('identity', proof.signIdentityChallenge(message))
      if (Object.keys(result).join(',') !== 'status' || result.status !== 'AUTHENTICATED') { refuse() }
      this.#state = 'authenticated'
    } catch { await this.close(); refuse() }
  }

  readonly prepare = async (): Promise<Uint8Array> => {
    if (this.#state !== 'authenticated') { refuse() }
    const message = challenge(await this.#call('prepare'))
    this.#state = 'prepared'
    return message
  }

  readonly admit = async (signature: Uint8Array, signal: AbortSignal,
    proveLastSend: (value: Uint8Array) => Promise<Uint8Array>): Promise<unknown> => {
    if (this.#state !== 'prepared') { refuse() }
    signal.throwIfAborted()
    this.#state = 'invoking'
    let result: Reply | undefined
    let failure: unknown
    let completed = false, sentSecond = false
    const invocation = this.#call('invoke',signature).then(reply => {
      result = reply; completed = true
    }, error => {
      failure = error; completed = true
    })
    const cancel = () => { void this.close() }
    signal.addEventListener('abort',cancel,{once:true})
    try {
      while (!completed && !sentSecond) {
        signal.throwIfAborted()
        let reply: Reply
        try { reply = await this.#call('poll_last_send') }
        catch (error) {
          // The owner retires a failed occurrence before the original blocking
          // response is delivered. No new invoke or retry is permitted.
          await invocation
          if (failure) { throw failure }
          throw error
        }
        if (Object.keys(reply).join(',') !== 'challenge') { refuse() }
        if (reply.challenge === null) {
          await sleep(40,undefined,{signal})
          continue
        }
        const second = await proveLastSend(challenge(reply))
        signal.throwIfAborted()
        const receipt = await this.#call('last_send',second)
        if (Object.keys(receipt).join(',') !== 'status' || receipt.status !== 'ACCEPTED') { refuse() }
        sentSecond = true
      }
      await invocation
      if (failure) { throw failure }
      signal.throwIfAborted()
      if (!sentSecond || !result || Object.keys(result).sort().join(',') !== 'result,status' ||
          result.status !== 'RETURNED') { refuse() }
      return result.result
    } finally {
      signal.removeEventListener('abort',cancel)
      await this.close()
      // 'invoke' has one retained attempt even when native transport becomes
      // uncertain. Work reconciliation is a separate user-authorized occurrence.
    }
  }

  async close(): Promise<void> {
    if (this.#state === 'closed') { return }
    this.#state = 'closed'
    try { await this.#call('cancel') } catch { /* no retry; owner also expires and revokes */ }
  }
}
