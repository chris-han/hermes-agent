import { isIP } from 'node:net'
import type { WorkspaceScope } from './semantier-workspace-client'

/** Ephemeral owner routing for the already-admitted, read-only Social preview.
 *  This does not establish a grant or persist a draft. */
export interface SocialPreviewRequest {
  id: string
  origin: string
  scope: WorkspaceScope
  sessionId: string
  requestIdentity: string
  method: string
  params: Record<string, unknown>
}

type Answer = Record<string, unknown>
type Pending = (value: Answer) => void

export class SocialPreviewOwner {
  private pending = new Map<string, Pending>()

  ask(senderId: number, request: SocialPreviewRequest, signal: AbortSignal,
      deliver: (request: SocialPreviewRequest) => void, timeoutMs = 20_000): Promise<Answer> {
    const key = JSON.stringify([senderId, request.id])

    if (signal.aborted || this.pending.has(key)) {return Promise.reject(new Error('Managed Social owner unavailable.'))}

    return new Promise((resolve, reject) => {
      const finish = (answer?: Answer) => {
        if (this.pending.get(key) !== answerOnce) {return}
        this.pending.delete(key)
        clearTimeout(timer)
        signal.removeEventListener('abort', cancel)

        if (answer) {resolve(answer)} else {reject(new Error('Managed Social owner unavailable.'))}
      }
      const answerOnce: Pending = answer => finish(answer)
      const cancel = () => finish()
      const timer = setTimeout(cancel, timeoutMs)

      this.pending.set(key, answerOnce)
      signal.addEventListener('abort', cancel, { once: true })
      if (signal.aborted) {cancel(); return}

      try {deliver(request)} catch {cancel()}
    })
  }

  answer(senderId: number, id: string, answer: unknown): boolean {
    if (!answer || typeof answer !== 'object' || Array.isArray(answer) ||
        Object.keys(answer).some(key => key !== 'value') ||
        typeof (answer as Answer).value !== 'string' ||
        Buffer.byteLength((answer as Answer).value as string, 'utf8') > 3 * 1024 * 1024) {return false}

    const receive = this.pending.get(JSON.stringify([senderId, id]))

    if (!receive) {return false}
    receive(answer as Answer)

    return true
  }
}

type Obj = Record<string, unknown>
const effectOperation = 'social.draft.receipt'
const witnessPattern = /^sha256:[a-f0-9]{64}$/
const workPattern = /^social-draft-[a-f0-9]{64}$/
const draftPattern = /^[0-9]{1,32}$/
const observeAction: Record<string, { code: string; receipt: string }> = {
  verify_word_preview: { code: 'DRAFT_PREVIEW_OBSERVATION', receipt: 'attest_prefilled' },
  observe_word_draft_listing: { code: 'DRAFT_LIST_IDENTITY_VERIFIED', receipt: 'attest_listing' },
  verify_word_draft_readback: { code: 'DRAFT_COLD_OBSERVATION', receipt: 'attest_readback' }
}
const dispatchAction: Record<string, string> = { import_word: 'reserve_import', save_word_draft: 'reserve_save' }
const object = (value: unknown): value is Obj => Boolean(value && typeof value === 'object' && !Array.isArray(value))
function canonical(value: unknown): string {
  if (Array.isArray(value)) {return '[' + value.map(canonical).join(',') + ']'}
  if (object(value)) {return '{' + Object.keys(value).sort().map(key => JSON.stringify(key) + ':' + canonical(value[key])).join(',') + '}'}

  return JSON.stringify(value) ?? 'null'
}
const same = (left: unknown, right: unknown) => canonical(left) === canonical(right)
const refused = () => {throw new Error('Managed Social owner evidence refused.')}
function parsed(answer: Obj): Obj | undefined {
  if (typeof answer.value !== 'string') {return undefined}
  try {
    const value: unknown = JSON.parse(answer.value)

    return object(value) && value.success === true ? value : undefined
  } catch {return undefined}
}
// The native owner combines its foreground guest observation with the protected
// connector's reduced diagnostic. Never accept this object in a worker frame.
interface OfficialGuide {
  page: Obj
  origin: string
  foreground: boolean
  account: string
  pairRevision: string
  executor: string
  executorId: string
  egressEpoch: string
  code: number
  address: string
}

function guideIdentity(value: OfficialGuide): string {
  if (value.foreground !== true || value.origin !== 'https://mp.weixin.qq.com' ||
      !['desktop_local', 'geo_worker'].includes(value.executor) || value.code !== 40164 ||
      !isIP(value.address) || value.address.includes('%') || !/^pair_[a-f0-9]{32}$/.test(value.pairRevision) ||
      ![value.executorId, value.egressEpoch].every(x => /^[a-f0-9]{64}$/.test(x)) ||
      !value.account.trim() || value.account.length > 128 ||
      Array.from(value.account).some(c => c.charCodeAt(0) < 32)) {return refused()}

  return canonical(value)
}

interface Pinned { pin: Obj; page: Obj }
interface Observation extends Pinned { action: string; witness: string; draft: string | null }
interface Permit extends Pinned { action: string; work: string; witness?: string }

/** Holds only this actual managed worker's transient owner observations.
 *  Persistent reservation, exact source and replay authority remain Runtime/Core Work. */
export class SocialDraftEffectOwner {
  private page?: Obj
  private pin?: Obj
  private approved?: Pinned & {action: string}
  private observed?: Observation
  private permit?: Permit
  private previewWitness?: string
  private saveAttempted = false
  private listedDraft?: string
  private sent = new Map<number, { original: string; command: Obj }>()

  constructor(private readonly canonicalSessionId: string, private readonly renderedSessionId: string,
              private readonly qualificationEnabled = false) {}

  private exactPage(value: unknown): Obj {
    const page = this.page

    if (!page || !object(value) || !same(value, page)) {return refused()}

    return page
  }

  /** Show the single-address guidance only. An answer never authorizes a site
   * mutation, token use, credential capture or draft. Recheck via the connector. */
  async guideOfficialAccount(inspect: () => OfficialGuide, ask: (params: Obj) => Promise<string>): Promise<boolean> {
    if (!this.qualificationEnabled) {return refused()}
    const first = inspect()
    const lease = this.exactPage(first.page)
    const id = guideIdentity(first)
    const answer = await ask({
      command: 'Review the official account IP restriction in the selected Desktop pane',
      description: 'Account ' + first.account + ' · ' + first.executor + ' · ' + first.address +
        '. Keep current entries. Review this one address only. Confirm security prompts yourself, then recheck.',
      allow_permanent: false, choices: ['once', 'deny']
    })
    if (answer !== 'once') {return false}
    const current = inspect()
    if (this.exactPage(current.page) !== lease || guideIdentity(current) !== id) {return refused()}

    return true
  }

  private exactPin(value: unknown): Obj {
    if (!this.pin || !object(value) || !same(value, this.pin)) {return refused()}

    return this.pin
  }

  preparePreview(frame: Obj): { method: string; params: Obj } {
    const params = frame.params

    if (!object(params)) {return refused()}
    const method = String(frame.method)

    if (method === 'preview.context' || method === 'preview.read') {return { method, params }}
    const page = this.exactPage(params.expected_binding)

    if (method === 'social.approval') {
      if (!this.qualificationEnabled) {return refused()}
      const pin = this.exactPin(params.word_input)
      const action = String(params.action)

      if (!['reserve_import', 'reserve_save'].includes(action) || this.permit || this.approved ||
          (action === 'reserve_save' && !this.previewWitness)) {return refused()}

      const selection = pin.selection as Obj
      const text = action === 'reserve_import'
        ? 'Import this exact Word file into the selected private official-account draft (no publication)'
        : 'Save exactly one verified nonpublic draft (never publish or send)'

      return { method: 'approval', params: {
        request_id: frame.id, command: text,
        description: `Account ${pin.accountName}; project ${selection.projectId} revision ${selection.bindingRevision}; task revision ${pin.taskRevision}; file ${selection.relativePath}; ${pin.artifactSha256}; ${pin.byteLength} bytes; selected guest ${page.guest_id}; page ${page.page_epoch}.`,
        allow_permanent: false, choices: ['once', 'deny']
      } }
    }

    if (method !== 'preview.act') {return refused()}
    const action = String(params.action)

    if (action === 'pin_word') {return { method, params }}
    if (!this.qualificationEnabled) {return refused()}
    if (action === 'elements') {
      if (!this.pin) {return refused()}

      return { method, params }
    }
    const pin = this.exactPin(params.word_input)

    if (action in observeAction) {return { method, params }}
    if (action === 'open_word_draft_listing') {
      if (!this.saveAttempted) {return refused()}

      return { method, params }
    }
    if (action === 'open_verified_word_draft') {
      if (!this.listedDraft) {return refused()}

      return { method, params: { ...params, word_draft_ref: this.listedDraft } }
    }
    const permit = this.permit

    if (!permit || dispatchAction[action] !== permit.action || !same(permit.pin, pin) || !same(permit.page, page)) {return refused()}

    // Consume before entering the native surface. Timeout, disconnect or a lost
    // click acknowledgement must never create a second dispatch opportunity.
    this.permit = undefined
    if (action === 'save_word_draft') {this.saveAttempted = true}

    return { method, params: { ...params, word_input_authorized: true, word_input_receipt: permit.work,
      ...(permit.witness ? { word_draft_witness: permit.witness } : {}) } }
  }

  observePreview(frame: Obj, answer: Obj): void {
    const params = frame.params as Obj

    if (frame.method === 'social.approval') {
      this.approved = undefined

      if (answer.value === 'once') {this.approved = { action: String(params.action), pin: this.exactPin(params.word_input),
        page: this.exactPage(params.expected_binding) }}

      return
    }

    const value = parsed(answer)

    if (frame.method === 'preview.read') {
      const binding = value?.binding

      // Only the actual read of the admitted same visible renderer page can
      // establish the owner. The earlier preview.context is not evidence.
      if (!object(binding) || ![this.canonicalSessionId, this.renderedSessionId].includes(String(binding.session_id)) ||
          !['profile_id', 'window_id', 'tab_id', 'guest_id', 'page_epoch', 'user_selection'].every(key => binding[key] !== null && binding[key] !== undefined)) {
        this.page = undefined

        return
      }

      const prior = params.expected_binding

      if (object(prior) && !['session_id', 'profile_id', 'window_id', 'tab_id', 'guest_id'].every(key => prior[key] === binding[key])) {
        this.page = undefined

        return
      }

      if (object(prior) && params.refresh_binding !== true && prior.page_epoch !== binding.page_epoch) {
        this.page = undefined

        return
      }

      this.page = binding

      return
    }

    if (frame.method !== 'preview.act') {return}

    const action = String(params.action)

    if (action === 'pin_word') {
      const source = params.word_source
      const pin = value?.word_input

      if (value?.code !== 'WORD_INPUT_PIN_READY' || !object(pin) || !object(source) || !object(pin.selection) ||
          !['accountName', 'artifactSha256', 'byteLength'].every(key => pin[key] === source[key]) ||
          pin.selection.relativePath !== source.relativePath ||
          (this.pin && !same(this.pin, pin))) {return}

      this.pin = pin

      return
    }

    const observation = observeAction[action]

    if (!observation) {return}
    this.observed = undefined
    if (value?.code !== observation.code || typeof value.document_witness !== 'string' ||
        !witnessPattern.test(value.document_witness) ||
        (observation.receipt !== 'attest_prefilled' && (typeof value.draft_ref !== 'string' || !draftPattern.test(value.draft_ref)))) {return}

    this.observed = { action: observation.receipt, pin: this.exactPin(params.word_input), page: this.exactPage(params.expected_binding),
      witness: value.document_witness, draft: typeof value.draft_ref === 'string' ? value.draft_ref : null }
  }

  async receipt(frame: Obj, relay: (frame: Obj) => Promise<Obj>): Promise<Obj> {
    const payload = frame.payload
    const sequence = frame.sequence

    if (!this.qualificationEnabled || frame.operation !== effectOperation || !object(payload) || typeof sequence !== 'number' ||
        !Number.isSafeInteger(sequence) || sequence < 1 ||
        Object.keys(payload).sort().join(',') !== 'action,draft_ref,expected_page,pin,witness') {return refused()}

    const old = this.sent.get(sequence)

    if (old) {
      if (old.original !== canonical(payload)) {return refused()}
      const replay = await relay({ ...frame, payload: old.command })

      return object(replay.result) ? { ...replay, result: { ...replay.result, dispatch: false, reconcile_only: true } } : replay
    }

    const action = String(payload.action)
    const pin = this.exactPin(payload.pin)
    const page = this.exactPage(payload.expected_page)
    const mutate = ['reserve_import', 'reserve_save'].includes(action)

    if (mutate) {
      const approved = this.approved

      if (!approved || approved.action !== action || !same(approved.pin, pin) || !same(approved.page, page) ||
          (action === 'reserve_save' && (payload.witness !== this.previewWitness || !this.previewWitness)) ||
          (action === 'reserve_import' && payload.witness !== null) || payload.draft_ref !== null) {return refused()}
      this.approved = undefined
    } else {
      const observed = this.observed

      if (!observed || observed.action !== action || !same(observed.pin, pin) || !same(observed.page, page) ||
          observed.witness !== payload.witness || observed.draft !== payload.draft_ref) {return refused()}
      this.observed = undefined
    }

    const command = { ...payload, expected_page: { ...page, session_id: this.canonicalSessionId }, approval: mutate ? 'once' : null }
    this.sent.set(sequence, { original: canonical(payload), command })
    const response = await relay({ ...frame, payload: command })
    const result = response.result

    if (!object(result)) {return response}

    if (action === 'attest_prefilled' && result.status === 'PREFILLED' && typeof payload.witness === 'string') {
      this.previewWitness = payload.witness
    }

    if (action === 'attest_listing' && result.status === 'SAVE_UNKNOWN' && typeof payload.draft_ref === 'string' &&
        draftPattern.test(payload.draft_ref)) {this.listedDraft = payload.draft_ref}

    if (result.dispatch === true) {
      const status = action === 'reserve_import' ? 'IMPORT_UNKNOWN' : 'SAVE_UNKNOWN'

      if (!mutate || result.status !== status || typeof result.work_ref !== 'string' || !workPattern.test(result.work_ref) || this.permit) {return refused()}
      this.permit = { action, pin, page, work: result.work_ref,
        ...(action === 'reserve_save' ? { witness: this.previewWitness } : {}) }
    }

    return response
  }
}
