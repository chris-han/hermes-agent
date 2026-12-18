import { useEffect, useRef, useState } from 'react'

import type { HermesGateway } from '@/api/client'
import { Button } from '@/components/ui/button'
import { WingmanIcon } from '@/components/ui/wingman-icon'
import { DEFAULT_SEMANTIER_WORKSPACE_ORIGIN as origin } from '@/lib/semantier-workspace-connection'

import type { WorkspaceWeixinDraft, WorkspaceWeixinWork } from '../../../electron/semantier-workspace-client'

import { CloudAccountDialog } from './sidebar/cloud-account-dialog'

type RequestOwner = <T>(method: string, params?: Record<string, unknown>) => Promise<T>
type WorkRef = { conversation_id: string; turn_id: string }
const terminal = new Set(['completed', 'cancelled', 'failed', 'uncertain'])

export function weixinInstruction(text: string): string | null {
  const assignment = /^\s*@wingman\s+(.*)$/is.exec(text)?.[1].trim()

  if (!assignment) {
    return null
  }

  const explicitChannel = /^(?:wechat|weixin|微信)(?=\s|[:：]|$)\s*[:：]?\s*(.*)$/is.exec(assignment)

  if (explicitChannel) {
    return explicitChannel[1].trim()
  }

  if (
    /^(?:(?:请\s*)?(?:帮我|替我|给我)\s*|请\s*)?(?:从|通过|在|用)\s*微信/u.test(assignment) ||
    /\b(?:via|over|on|through)\s+(?:wechat|weixin)\b/i.test(assignment)
  ) {
    return assignment
  }

  return null
}

function retainedRef(key: string): WorkRef | null {
  if (!key) {
    return null
  }

  try {
    const value = JSON.parse(localStorage.getItem(key) || 'null') as WorkRef | null

    return value && /^[a-zA-Z0-9_-]{1,128}$/.test(value.conversation_id) && /^[a-zA-Z0-9_-]{1,128}$/.test(value.turn_id)
      ? value
      : null
  } catch {
    return null
  }
}

export function useWeixinWork({
  gateway,
  requestOwner,
  sessionId,
  ownerConnectionId,
  profile
}: {
  gateway: HermesGateway | null
  requestOwner?: RequestOwner
  sessionId?: string | null
  ownerConnectionId?: string | null
  profile?: string | null
}) {
  const key =
    ownerConnectionId && sessionId
      ? `wingman-weixin:${JSON.stringify([ownerConnectionId, profile || 'default', sessionId])}`
      : ''
  const [tracked, setTracked] = useState<{ key: string; ref: WorkRef } | null>(null)
  const [current, setCurrent] = useState<{ key: string; work: WorkspaceWeixinWork; qr: string | null } | null>(null)
  const [notice, setNotice] = useState<{ key: string; text: string } | null>(null)
  const pending = useRef<{ key: string; instruction: string; ref: WorkRef } | null>(null)
  const retryable = useRef<{ key: string; instruction: string; ref: WorkRef } | null>(null)
  const activeKey = useRef(key)
  activeKey.current = key
  const requester = useRef<RequestOwner | null>(null)

  requester.current = requestOwner || (gateway ? (method, params) => gateway.request(method, params) : null)
  useEffect(() => {
    const ref = retainedRef(key)

    setTracked(ref ? { key, ref } : null)
  }, [key])

  useEffect(() => {
    if (!tracked || tracked.key !== key) {
      return
    }
    let disposed = false
    let timer: ReturnType<typeof setTimeout> | undefined
    let confirmedMeeting: WorkspaceWeixinWork['meeting']

    const poll = async () => {
      const request = requester.current

      if (!request) {
        return
      }

      try {
        let work = await request<WorkspaceWeixinWork>('weixin.work.read', tracked.ref)

        if (disposed) {
          return
        }

        if (work.meetingAgreementReady && !confirmedMeeting) {
          work = await request<WorkspaceWeixinWork>('weixin.work.resume', tracked.ref)
          confirmedMeeting = work.meeting
        }

        const qr = work.awaitingScan ? await request<string | null>('weixin.work.qr', tracked.ref) : null

        if (disposed) {
          return
        }
        setCurrent({ key, work: confirmedMeeting ? { ...work, meeting: confirmedMeeting } : work, qr })
        setNotice(null)

        if (terminal.has(work.state)) {
          return
        }
      } catch {
        if (disposed) {
          return
        }
        setCurrent(null)
        setNotice({ key, text: 'WeChat task status is temporarily unavailable.' })
      }

      timer = setTimeout(poll, 2000)
    }

    void poll()

    return () => {
      disposed = true
      clearTimeout(timer)
    }
  }, [key, tracked])

  async function start(
    instruction: string,
    options?: { submission_id?: string; attachments?: unknown[] }
  ): Promise<boolean> {
    const request = requester.current

    if (!instruction || !key || !request || options?.attachments?.length) {
      setNotice({ key, text: 'Open Wingman from Main and enter a WeChat instruction without attachments.' })

      return false
    }

    const retry =
      retryable.current?.key === key && retryable.current.instruction === instruction ? retryable.current : null

    if (
      pending.current?.key === key ||
      (!retry &&
        tracked?.key === key &&
        !(current?.key === key && ['completed', 'cancelled', 'failed'].includes(current.work.state)))
    ) {
      setNotice({ key, text: 'Wingman already has a WeChat task to recover in this conversation.' })

      return false
    }

    const ref = retry?.ref ?? {
      conversation_id: crypto.randomUUID(),
      turn_id: options?.submission_id || crypto.randomUUID()
    }
    const submission = { key, instruction, ref }

    try {
      localStorage.setItem(key, JSON.stringify(ref))
    } catch {
      setNotice({ key, text: 'The WeChat task could not be saved for recovery.' })

      return false
    }

    pending.current = submission
    setTracked({ key, ref })
    setCurrent(null)
    setNotice({ key, text: 'Wingman is starting the WeChat task.' })

    try {
      const work = await request<WorkspaceWeixinWork>('weixin.work.create', {
        ...ref,
        session_id: sessionId,
        profile,
        text: instruction
      })

      if (activeKey.current === key) {
        setCurrent({ key, work, qr: null })
        setNotice(null)
        retryable.current = null
      }

      return true
    } catch {
      if (activeKey.current === key) {
        retryable.current = submission
        setNotice({ key, text: 'Checking whether Wingman received the WeChat task.' })
      }

      return false
    } finally {
      if (pending.current === submission) {
        pending.current = null
      }
    }
  }

  const [approval, setApproval] = useState<Record<string, 'pending' | 'accepted' | 'unconfirmed'>>({})
  const approving = useRef(false)

  async function approve(draft: WorkspaceWeixinDraft, ownerCopy = false) {
    const request = requester.current
    const ref = tracked?.key === key ? tracked.ref : null

    if (!request || !ref || approving.current || (!ownerCopy && draft.approved) || draft.expired) {
      return
    }
    const { approved: _approved, expired: _expired, counterproposal_review: _review, ...proposal } = draft
    const approvalKey = JSON.stringify([key, ref.turn_id, ownerCopy ? 'owner-file' : draft.kind, draft.round])

    approving.current = true
    setApproval(current => ({ ...current, [approvalKey]: 'pending' }))

    try {
      await request('weixin.work.approve', {
        ...ref,
        proposal: ownerCopy ? { ...proposal, owner_copy: true } : proposal
      })

      if (activeKey.current === key) {
        setApproval(current => ({ ...current, [approvalKey]: 'accepted' }))
      }
    } catch {
      if (activeKey.current === key) {
        setApproval(current => ({ ...current, [approvalKey]: 'unconfirmed' }))
      }
    } finally {
      approving.current = false
    }
  }

  const work = current?.key === key ? current.work : null
  const qr = current?.key === key ? current.qr : null
  const message = notice?.key === key ? notice.text : null

  const [updating, setUpdating] = useState(false)
  const [visibleQr, setVisibleQr] = useState<string | null>(null)
  const [recoveryKey, setRecoveryKey] = useState<string | null>(null)
  const workspaceApi = window.hermesDesktop?.workspace

  async function recoverConnection() {
    if (!workspaceApi || !key || updating) {
      return
    }
    setUpdating(true)

    try {
      const identity = await workspaceApi.identity(origin)

      if (activeKey.current !== key) {
        return
      }

      if (!identity.authenticated || !identity.protected_weixin_pc_qr) {
        setNotice({ key, text: 'Personal Weixin connection is unavailable for this Cloud account.' })
      } else if (identity.user?.weixin_pc_connection === 'online') {
        setNotice({ key, text: 'Personal Weixin is connected.' })
      } else {
        setRecoveryKey(key)
      }
    } catch {
      if (activeKey.current === key) {
        setNotice({ key, text: 'Personal Weixin connection is temporarily unavailable.' })
      }
    } finally {
      setUpdating(false)
    }
  }

  async function updateWork(action: 'resume' | 'cancel') {
    const request = requester.current

    if (!request || !tracked || tracked.key !== key || updating) {
      return
    }
    setUpdating(true)

    try {
      const updated = await request<WorkspaceWeixinWork>('weixin.work.' + action, tracked.ref)

      if (activeKey.current === key) {
        setCurrent({ key, work: updated, qr: null })
        setNotice(null)
      }
    } catch {
      if (activeKey.current === key) {
        setNotice({
          key,
          text: action === 'resume' ? 'Could not reconnect to this WeChat task.' : 'Could not cancel this WeChat task.'
        })
      }
    } finally {
      setUpdating(false)
    }
  }

  const status =
    message || work ? (
      <section
        aria-live="polite"
        className="absolute bottom-[calc(var(--composer-measured-height)+0.75rem)] left-1/2 z-20 w-max max-w-[90%] -translate-x-1/2 rounded-xl bg-background p-3 text-sm shadow-md max-h-[65%] overflow-auto"
      >
        <p className="flex items-center gap-2">
          <WingmanIcon />
          {message ||
            (qr
              ? 'Wingman needs your personal Weixin connection'
              : `WeChat task · ${work?.state.replaceAll('_', ' ')}`)}
        </p>
        {(work?.state === 'waiting_for_peer' || work?.state === 'ready_for_resume') && (
          <Button
            disabled={updating}
            onClick={() => {
              void updateWork('resume')
            }}
            size="sm"
            type="button"
          >
            Reconnect to WeChat task
          </Button>
        )}
        {workspaceApi && (work?.state === 'uncertain' || work?.state === 'failed') && (
          <Button
            disabled={updating}
            onClick={() => {
              void recoverConnection()
            }}
            size="sm"
            type="button"
            variant="outline"
          >
            Reconnect personal Weixin
          </Button>
        )}
        {workspaceApi && key && recoveryKey === key && (
          <CloudAccountDialog api={workspaceApi} linkProvider="weixin_pc" onClose={() => setRecoveryKey(null)} />
        )}
        {work && !terminal.has(work.state) && (
          <Button
            disabled={updating}
            onClick={() => {
              void updateWork('cancel')
            }}
            size="sm"
            type="button"
            variant="outline"
          >
            Cancel WeChat task
          </Button>
        )}
        {qr &&
          (visibleQr === qr ? (
            <img alt="WeChat login QR code" className="mx-auto mt-2 size-40" src={qr} />
          ) : (
            <Button onClick={() => setVisibleQr(qr)} size="sm" type="button" variant="outline">
              Show Weixin QR code
            </Button>
          ))}
        {work &&
          (!terminal.has(work.state) || (work.state === 'completed' && work.meeting)) &&
          work.drafts?.map(draft => {
            const outcome = approval[JSON.stringify([key, work.turnId, draft.kind, draft.round])]
            const ownerOutcome = approval[JSON.stringify([key, work.turnId, 'owner-file', draft.round])]

            return (
              <div className="mt-3 max-w-md space-y-2" key={draft.kind + ':' + draft.round}>
                <p className="font-medium">WeChat recipient: {draft.peer_name}</p>
                {draft.counterproposal_review && (
                  <dl>
                    <dt className="font-medium">Original proposal</dt>
                    <dd className="break-words whitespace-pre-wrap">{draft.counterproposal_review.original_text}</dd>
                    <dt className="mt-2 font-medium">Peer’s reply</dt>
                    <dd className="break-words whitespace-pre-wrap">{draft.counterproposal_review.peer_text}</dd>
                    <dt className="mt-2 font-medium">Your proposed confirmation</dt>
                    <dd className="break-words whitespace-pre-wrap">
                      {draft.kind === 'text' ? draft.text : draft.path}
                    </dd>
                  </dl>
                )}
                {!draft.counterproposal_review && (
                  <p className="break-words whitespace-pre-wrap">{draft.kind === 'file' ? draft.path : draft.text}</p>
                )}
                {draft.kind === 'file' && (
                  <p className="text-xs">
                    SHA-256 <code className="break-all">{draft.sha256}</code>
                  </p>
                )}
                {draft.expired ? (
                  <p>The proposed start time has passed. This confirmation can no longer be approved.</p>
                ) : draft.approved || outcome === 'accepted' ? (
                  <p>Approved for delivery</p>
                ) : (
                  work.state !== 'completed' && (
                    <Button
                      disabled={outcome === 'pending' || outcome === 'unconfirmed'}
                      onClick={() => {
                        void approve(draft)
                      }}
                      size="sm"
                      type="button"
                    >
                      {draft.kind === 'file' ? 'Approve this file' : 'Approve this message'}
                    </Button>
                  )
                )}
                {draft.kind === 'file' &&
                  work.meeting &&
                  (ownerOutcome === 'accepted' ? (
                    <p>Your File Transfer copy was queued</p>
                  ) : (
                    <Button
                      disabled={ownerOutcome === 'pending'}
                      onClick={() => {
                        void approve(draft, true)
                      }}
                      size="sm"
                      type="button"
                      variant="outline"
                    >
                      Send me a WeChat copy
                    </Button>
                  ))}
                {outcome === 'unconfirmed' && !draft.approved && !draft.expired && (
                  <p>Approval is unconfirmed. Wingman is checking the task status.</p>
                )}
              </div>
            )
          })}
        {work?.meeting && (
          <dl className="mt-2 max-w-md">
            <dt className="font-medium">Meeting agreed</dt>
            <dd>
              {work.meeting.start} – {work.meeting.end} ({work.meeting.timezone})
            </dd>
            <dd>{work.meeting.location}</dd>
          </dl>
        )}
        {work?.resultText && <p className="mt-2 max-w-md whitespace-pre-wrap">{work.resultText}</p>}
      </section>
    ) : null

  return {
    status,
    submit(text: string, options?: { submission_id?: string; attachments?: unknown[] }) {
      const instruction = weixinInstruction(text)

      return instruction === null ? null : start(instruction, options)
    }
  }
}
