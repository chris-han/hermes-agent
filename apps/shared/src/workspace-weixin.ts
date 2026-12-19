import type { WorkspaceScope } from './workspace-session'

export interface WorkspaceWeixinAssignment {
  sessionId: string
  bindingId: string
}

type WorkspaceWeixinTarget = { round: number; peer_name: string }
export type WorkspaceWeixinApproval = WorkspaceWeixinTarget & (
  { kind: 'text'; text: string } | { kind: 'file'; path: string; sha256: string; owner_copy?: boolean }
)
type WeixinCounterproposalReview = { original_text: string; peer_text: string }
export type WorkspaceWeixinDraft = WorkspaceWeixinApproval & {
  approved: boolean
  expired?: boolean
  counterproposal_review?: WeixinCounterproposalReview
}
type RawWeixinTextDraft = WorkspaceWeixinTarget & {
  text: string; approved: boolean; expired?: boolean; counterproposal_review?: WeixinCounterproposalReview
}
type RawWeixinFileDraft = WorkspaceWeixinTarget & { path: string; sha256: string; approved: boolean }

function validWeixinTarget(draft: WorkspaceWeixinTarget): boolean {
  return Number.isInteger(draft?.round) && draft.round >= 1 && draft.round <= 32 &&
    typeof draft.peer_name === 'string' && !!draft.peer_name.trim() && draft.peer_name.length <= 200
}

function validWeixinPath(path: string, sha256: string): boolean {
  return typeof path === 'string' && path.length > 0 && path.length <= 512 &&
    !/[\\:]/.test(path) && !path.includes('\0') && path.split('/').every(part => part && part !== '.' && part !== '..') &&
    typeof sha256 === 'string' && /^[a-f0-9]{64}$/.test(sha256)
}

export interface WorkspaceWeixinWork {
  conversationId: string
  turnId: string
  workId: string
  state: string
  awaitingScan: boolean
  meetingAgreementReady?: boolean
  meeting?: { id: string; start: string; end: string; timezone: string; location: string }
  drafts?: WorkspaceWeixinDraft[]
  resultText?: string
}

function weixinWorkPath(conversationId: string, turnId?: string): string {
  if (!/^[A-Za-z0-9_-]{1,128}$/.test(conversationId) ||
      (turnId !== undefined && !/^[A-Za-z0-9_-]{1,128}$/.test(turnId))) {
    throw new Error('Invalid WeChat task reference.')
  }

  return '/api/conversations/' + conversationId + (turnId === undefined ? '' : '/turns/' + turnId)
}

function readWeixinWork(value: {
  id?: string
  turns?: Array<{ id?: string; work_id?: string; connector?: string; state?: string; weixin_login?: string; weixin_agreement_ready?: boolean; weixin_text_drafts?: RawWeixinTextDraft[]; weixin_file_drafts?: RawWeixinFileDraft[] }>
  messages?: Array<{ turn_id?: string; role?: string; content?: string }>
  weixin_meeting?: { meeting_id?: string; status?: string; selected_slot?: {
    start_time?: string; end_time?: string; timezone?: string; location?: string
  } }
}, conversationId: string, turnId: string): WorkspaceWeixinWork {
  const turn = value?.id === conversationId && Array.isArray(value.turns)
    ? value.turns.find(item => item?.id === turnId) : undefined

  if (turn?.connector !== 'weixin_pc' || !turn.work_id || !turn.state) {
    throw new Error('The retained WeChat task is unavailable.')
  }

  const drafts: WorkspaceWeixinDraft[] = []

  for (const draft of Array.isArray(turn.weixin_text_drafts) ? turn.weixin_text_drafts : []) {
    if (validWeixinTarget(draft) && typeof draft.text === 'string' && typeof draft.approved === 'boolean') {
      const {round, peer_name, text, approved, counterproposal_review: review} = draft

      const authorizedReview = review && typeof review.original_text === 'string' && typeof review.peer_text === 'string'
        && review.original_text.length <= 4096 && review.peer_text.length <= 4096 ? review : null

      drafts.push({round, peer_name, text, approved, kind: 'text',
        ...(draft.expired === true ? {expired: true} : {}),
        ...(authorizedReview ? {counterproposal_review: authorizedReview} : {})})
    }
  }

  for (const draft of Array.isArray(turn.weixin_file_drafts) ? turn.weixin_file_drafts : []) {
    if (validWeixinTarget(draft) && validWeixinPath(draft.path, draft.sha256) && typeof draft.approved === 'boolean') {
      drafts.push({...draft, kind: 'file'})
    }
  }

  const result = turn.state === 'completed' && Array.isArray(value.messages)
    ? value.messages.find(message => message?.turn_id === turnId && message.role === 'assistant') : null

  const commitment = value.weixin_meeting
  const selected = commitment?.selected_slot

  const meeting = commitment?.status === 'consented' && typeof commitment.meeting_id === 'string'
    && typeof selected?.start_time === 'string' && typeof selected.end_time === 'string'
    && typeof selected.timezone === 'string' && typeof selected.location === 'string'
    ? {id: commitment.meeting_id, start: selected.start_time, end: selected.end_time,
      timezone: selected.timezone, location: selected.location} : null

  return {conversationId, turnId, workId: turn.work_id, state: turn.state,
    ...(turn.weixin_agreement_ready === true ? {meetingAgreementReady: true} : {}),
    ...(meeting ? {meeting} : {}),
    awaitingScan: turn.weixin_login === 'pending', ...(drafts.length ? {drafts} : {}),
    ...(typeof result?.content === 'string' ? {resultText: result.content} : {})}
}

type SignedWorkspaceRequest = (
  path: string,
  body: Record<string, unknown> | undefined,
  scope: WorkspaceScope
) => Promise<Response>

const utf8 = new TextEncoder()
const pngSignature = [137, 80, 78, 71, 13, 10, 26, 10]

/** WeChat tasks use the same signed owner contract in every renderer host. */
export function createWorkspaceWeixinTasks(request: SignedWorkspaceRequest) {
  return {
    async createWeixinWork(scope: WorkspaceScope, conversationId: string, turnId: string,
      title: string, text: string, assignment?: WorkspaceWeixinAssignment): Promise<WorkspaceWeixinWork> {
      const path = weixinWorkPath(conversationId)
      weixinWorkPath(conversationId, turnId)

      if (!title.trim() || title.length > 200 || !text.trim() || utf8.encode(text).byteLength > 16_384) {
        throw new Error('A title and bounded WeChat task message are required.')
      }

      const creation = await (await request('/api/conversations', {request_id: conversationId, title},
        scope)).json()

      if (creation?.id !== conversationId) { throw new Error('The WeChat task conversation changed.') }

      const result = await (await request(path + '/turns', {
        request_id: turnId, content: text, connector: 'weixin_pc',
        ...(assignment ? {native_wingman: {session_id: assignment.sessionId, binding_id: assignment.bindingId}} : {})
      }, scope)).json()

      return readWeixinWork(result, conversationId, turnId)
    },
    async weixinWork(scope: WorkspaceScope, conversationId: string, turnId: string): Promise<WorkspaceWeixinWork> {
      weixinWorkPath(conversationId, turnId)
      const result = await (await request(weixinWorkPath(conversationId), undefined, scope)).json()

      return readWeixinWork(result, conversationId, turnId)
    },
    async updateWeixinWork(scope: WorkspaceScope, conversationId: string, turnId: string,
      action: 'resume' | 'cancel'): Promise<WorkspaceWeixinWork> {
      if (action !== 'resume' && action !== 'cancel') { throw new Error('Invalid WeChat task action.') }
      const suffix = action === 'resume' ? '/weixin-resume' : '/cancel'

      const response = await request(weixinWorkPath(conversationId, turnId) + suffix,
        {}, scope)

      return readWeixinWork(await response.json(), conversationId, turnId)
    },
    async approveWeixin(scope: WorkspaceScope, conversationId: string, turnId: string,
      proposal: WorkspaceWeixinApproval): Promise<void> {
      if (!validWeixinTarget(proposal)) { throw new Error('An exact WeChat proposal is required.') }
      const {kind, round, peer_name} = proposal
      let content: {text: string} | {path: string; sha256: string}

      if (kind === 'text' && typeof proposal.text === 'string' && proposal.text.trim() &&
          utf8.encode(proposal.text).byteLength <= 4096) {
        content = {text: proposal.text}
      } else if (kind === 'file' && validWeixinPath(proposal.path, proposal.sha256)) {
        content = {path: proposal.path, sha256: proposal.sha256}
      } else {
        throw new Error('An exact WeChat proposal is required.')
      }

      const ownerCopy = proposal.kind === 'file' && proposal.owner_copy === true
      await request(weixinWorkPath(conversationId, turnId) + '/weixin-' + (ownerCopy ? 'owner-file' : kind) + '-approval',
        ownerCopy ? {round, ...content} : {round, peer_name, ...content}, scope)
    },
    async weixinWorkQr(scope: WorkspaceScope, conversationId: string, turnId: string): Promise<string | null> {
      const response = await request(weixinWorkPath(conversationId, turnId) + '/weixin-qr',
        undefined, scope)

      if (response.status === 204) { return null }

      if (response.headers.get('content-type') !== 'image/png' || !response.body) {
        throw new Error('The WeChat task returned an invalid QR image.')
      }

      const reader = response.body.getReader()
      const chunks: Uint8Array[] = []
      let size = 0

      try {
        for (;;) {
          const {done, value} = await reader.read()

          if (done) { break }
          size += value.byteLength

          if (size > 256 * 1024) {
            await reader.cancel()
            throw new Error('The WeChat task returned an oversized QR image.')
          }

          chunks.push(value)
        }
      } finally {
        reader.releaseLock()
      }

      const image = new Uint8Array(size)
      let offset = 0

      for (const chunk of chunks) {
        image.set(chunk, offset)
        offset += chunk.byteLength
      }

      if (!pngSignature.every((byte, index) => image[index] === byte)) {
        throw new Error('The WeChat task returned an invalid QR image.')
      }

      let binary = ''

      for (let index = 0; index < image.byteLength; index += 16_384) {
        binary += String.fromCharCode(...image.subarray(index, index + 16_384))
      }

      return 'data:image/png;base64,' + btoa(binary)
    }
  }
}
