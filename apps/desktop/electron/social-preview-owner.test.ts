import { expect, it, vi } from 'vitest'

import { SocialPreviewOwner, type SocialPreviewRequest } from './social-preview-owner'

const request: SocialPreviewRequest = { id: 'a'.repeat(32), origin: 'https://test.local',
  scope: { userId: 'owner', organizationId: 'organization', workspaceId: 'workspace' },
  sessionId: 'workspace:session', requestIdentity: 'turn', method: 'preview.context', params: {} }

it('accepts one response only from the initiating renderer and rejects invented fields', async () => {
  const owner = new SocialPreviewOwner()
  const deliver = vi.fn()
  const pending = owner.ask(1, request, new AbortController().signal, deliver)

  expect(deliver).toHaveBeenCalledExactlyOnceWith(request)
  expect(owner.answer(2, request.id, { value: 'foreign' })).toBe(false)
  expect(owner.answer(1, request.id, { value: 'wrong', approval: true })).toBe(false)
  expect(owner.answer(1, request.id, { value: 'actual' })).toBe(true)
  expect(owner.answer(1, request.id, { value: 'duplicate' })).toBe(false)
  await expect(pending).resolves.toEqual({ value: 'actual' })
})

it('cannot retarget a pending request or respond after interruption', async () => {
  const owner = new SocialPreviewOwner()
  const signal = new AbortController()
  const pending = owner.ask(1, request, signal.signal, vi.fn())

  await expect(owner.ask(1, request, signal.signal, vi.fn())).rejects.toThrow('unavailable')
  signal.abort()
  await expect(pending).rejects.toThrow('unavailable')
  expect(owner.answer(1, request.id, { value: 'late' })).toBe(false)
})

it('fails closed on timeout and transport loss', async () => {
  const owner = new SocialPreviewOwner()
  const signal = new AbortController().signal
  await expect(owner.ask(1, request, signal, vi.fn(), 1)).rejects.toThrow('unavailable')
  expect(owner.answer(1, request.id, { value: 'late' })).toBe(false)
  await expect(owner.ask(1, request, signal, () => {throw Error('closed')})).rejects.toThrow('unavailable')
})

import { SocialDraftEffectOwner } from './social-preview-owner'

const pin = { accountName: 'Synthetic owner', artifactSha256: 'sha256:' + '1'.repeat(64), byteLength: 42,
  taskRevision: 1, selection: { kind: 'file', projectId: 'p_12345678', bindingRevision: 1, scopeEpoch: 1,
    relativePath: 'draft.docx', name: 'draft.docx' } }
const page = { session_id: 'session', profile_id: 'dev', window_id: 'win', tab_id: 'tab', guest_id: 1, page_epoch: 1, user_selection: 0 }
const source = { accountName: pin.accountName, artifactSha256: pin.artifactSha256, byteLength: pin.byteLength,
  relativePath: pin.selection.relativePath }
const work = 'social-draft-' + '2'.repeat(64)
const witness = 'sha256:' + '3'.repeat(64)
const read = (binding = page) => ({ method: 'preview.read', params: { expected_binding: binding, require_live: true, refresh_binding: true } })
const act = (action: string, binding = page) => ({ method: 'preview.act', params: { action, expected_binding:binding, word_input:pin } })
const approve = (action: string, binding = page) => ({ method: 'social.approval', id:'once-request', params: { action, expected_binding:binding,word_input:pin } })
const frame = (sequence: number,action:string, binding=page, doc:string|null=null, draft:string|null=null) => ({
  operation:'social.draft.receipt',sequence,payload: {action,expected_page:binding,pin,witness:doc,draft_ref:draft}
})
const answer = (value: Record<string,unknown>) => ({value:JSON.stringify(value)})
const relay = vi.fn(async (command: Record<string, unknown>) => {
  const payload = command.payload as Record<string, unknown>
  const action = payload.action
  const dispatch = action === 'reserve_import' || action === 'reserve_save'
  const status = action === 'reserve_import' ? 'IMPORT_UNKNOWN' : action === 'reserve_save' ? 'SAVE_UNKNOWN'
    : action === 'attest_prefilled' ? 'PREFILLED' : action === 'attest_readback' ? 'DRAFT_SAVED_VERIFIED' : 'SAVE_UNKNOWN'

  expect((payload.expected_page as Record<string, unknown>).session_id).toBe('ws:session')
  expect(payload.approval).toBe(dispatch ? 'once' : null)

  return {type:'sessiondb.receipt',result:{status, dispatch,work_ref:work}}
})

function actualPin(owner: SocialDraftEffectOwner) {
  const pinRequest = { method:'preview.act',params:{action:'pin_word',expected_binding:page,word_source:source} }

  owner.observePreview(read(),answer({success:true,binding:page}))
  owner.preparePreview(pinRequest)
  owner.observePreview(pinRequest,answer({success:true,code:'WORD_INPUT_PIN_READY',word_input:pin}))
}

it('requires actual scoped live read, pin and once approval, consumes each signed permit before dispatch and keeps replay reconciliation-only', async () => {
  const owner = new SocialDraftEffectOwner('ws:session','session',true)
  const importCommand = frame(1,'reserve_import')

  await expect(owner.receipt(importCommand,relay)).rejects.toThrow('evidence refused')
  expect(() => owner.preparePreview(act('import_word'))).toThrow('evidence refused')
  actualPin(owner)
  expect(() => owner.preparePreview(act('open_word_draft_listing'))).toThrow('evidence refused')
  expect(() => owner.preparePreview(act('open_verified_word_draft'))).toThrow('evidence refused')
  expect(owner.preparePreview(approve('reserve_import')).params.choices).toEqual(['once','deny'])
  owner.observePreview(approve('reserve_import'),{value:'always'})
  await expect(owner.receipt(importCommand,relay)).rejects.toThrow('evidence refused')
  owner.preparePreview(approve('reserve_import'))
  owner.observePreview(approve('reserve_import'),{value:'once'})
  await expect(owner.receipt(importCommand,relay)).resolves.toMatchObject({result:{dispatch:true}})
  expect(owner.preparePreview(act('import_word')).params).toMatchObject({word_input_authorized:true,word_input_receipt:work})
  expect(() => owner.preparePreview(act('import_word'))).toThrow('evidence refused')
  await expect(owner.receipt(importCommand,relay)).resolves.toMatchObject({result:{dispatch:false}})
  expect(() => owner.preparePreview(act('import_word'))).toThrow('evidence refused')
  await expect(owner.receipt(frame(2,'attest_prefilled',page,witness),relay)).rejects.toThrow('evidence refused')
  owner.preparePreview(act('verify_word_preview'))
  owner.observePreview(act('verify_word_preview'),answer({success:true,code:'DRAFT_PREVIEW_OBSERVATION',document_witness:witness}))
  await owner.receipt(frame(2,'attest_prefilled',page,witness),relay)
  owner.preparePreview(approve('reserve_save'))
  owner.observePreview(approve('reserve_save'),{value:'once'})
  await owner.receipt(frame(3,'reserve_save',page,witness),relay)
  expect(owner.preparePreview(act('save_word_draft')).params).toMatchObject({word_input_authorized:true,word_draft_witness:witness})
  expect(() => owner.preparePreview(act('save_word_draft'))).toThrow('evidence refused')
  expect(owner.preparePreview(act('open_word_draft_listing')).params.action).toBe('open_word_draft_listing')
  expect(() => owner.preparePreview(act('open_verified_word_draft'))).toThrow('evidence refused')
  const listed = {...page,page_epoch:2}
  owner.observePreview(read(),answer({success:true,binding:listed}))
  owner.preparePreview(act('observe_word_draft_listing',listed))
  owner.observePreview(act('observe_word_draft_listing',listed),answer({success:true,code:'DRAFT_LIST_IDENTITY_VERIFIED',document_witness:witness,draft_ref:'123'}))
  await owner.receipt(frame(4,'attest_listing',listed,witness,'123'),relay)
  expect(owner.preparePreview(act('open_verified_word_draft',listed)).params.word_draft_ref).toBe('123')
  const cold = {...page,page_epoch:3}
  owner.observePreview(read(listed),answer({success:true,binding:cold}))
  owner.preparePreview(act('verify_word_draft_readback',cold))
  owner.observePreview(act('verify_word_draft_readback',cold),answer({success:true,code:'DRAFT_COLD_OBSERVATION',document_witness:witness,draft_ref:'123'}))
  await expect(owner.receipt(frame(5,'attest_readback',cold,witness,'123'),relay)).resolves.toMatchObject({result:{status:'DRAFT_SAVED_VERIFIED',dispatch:false}})
})

it('cannot reuse an approval on a changed guest or a forged document witness', async () => {
  const owner = new SocialDraftEffectOwner('ws:session','session',true)

  actualPin(owner)
  owner.preparePreview(approve('reserve_import'))
  owner.observePreview(approve('reserve_import'),{value:'once'})
  owner.observePreview(read(),answer({success:true,binding:{...page,guest_id:9}}))
  await expect(owner.receipt(frame(1,'reserve_import'),relay)).rejects.toThrow('evidence refused')
})

it('uncertain first reservation acknowledgement cannot create a dispatch on retry even if server reports success', async () => {
  const owner = new SocialDraftEffectOwner('ws:session','session',true)

  actualPin(owner)
  owner.preparePreview(approve('reserve_import'))
  owner.observePreview(approve('reserve_import'),{value:'once'})
  const request = frame(1,'reserve_import')
  await expect(owner.receipt(request,async () => {throw Error('transport lost')})).rejects.toThrow('transport lost')
  await expect(owner.receipt(request,relay)).resolves.toMatchObject({result:{dispatch:false}})
  expect(() => owner.preparePreview(act('import_word'))).toThrow('evidence refused')
})

it('ordinary signed Cloud assignment without the explicitly selected candidate capability never shows an effect approval or accepts a receipt', async()=>{
  const owner = new SocialDraftEffectOwner('ws:session','session')
  actualPin(owner)
  expect(()=>owner.preparePreview(approve('reserve_import'))).toThrow('evidence refused')
  await expect(owner.receipt(frame(1,'reserve_import'),relay)).rejects.toThrow('evidence refused')
  expect(()=>owner.preparePreview(act('import_word'))).toThrow('evidence refused')
})

it('binds guided setup to a live official pane and the same protected executor, never a browser IP', async () => {
  const owner = new SocialDraftEffectOwner('ws:session','session',true)
  const evidence = { page, account: 'Official', origin: 'https://mp.weixin.qq.com', foreground: true,
    executor: 'desktop_local', executorId: 'a'.repeat(64), egressEpoch: 'b'.repeat(64),
    pairRevision: 'pair_' + 'c'.repeat(32), address: '8.8.8.8', code: 40164 }
  const ask = vi.fn(async () => 'once')
  await expect(owner.guideOfficialAccount(() => evidence, ask)).rejects.toThrow()
  owner.observePreview(read(), answer({ success: true, binding: page }))
  for (const change of [{ origin: 'https://mp.weixin.qq.com.other.invalid' }, { foreground: false },
    { executor: 'browser' }, { address: '8.8.8.8/24' }, { code: 0 }, { page: { ...page, guest_id: 2 } }]) {
    await expect(owner.guideOfficialAccount(() => ({ ...evidence, ...change }), ask)).rejects.toThrow()
  }
  expect(ask).not.toHaveBeenCalled()
  await expect(owner.guideOfficialAccount(() => evidence, async () => 'deny')).resolves.toBe(false)
  for (const change of [{ account: 'Other' }, { egressEpoch: 'c'.repeat(64) }, { executorId: 'd'.repeat(64) },
    { pairRevision: 'pair_' + 'e'.repeat(32) }, { address: '8.8.4.4' }, { page: { ...page, page_epoch: 9 } }]) {
    let switched = false
    await expect(owner.guideOfficialAccount(() => switched ? { ...evidence, ...change } : evidence,
      async () => { switched = true; return 'once' })).rejects.toThrow()
  }
  await expect(owner.guideOfficialAccount(() => evidence, ask)).resolves.toBe(true)
  expect(ask).toHaveBeenCalledWith(expect.objectContaining({ choices: ['once', 'deny'], allow_permanent: false }))
})
