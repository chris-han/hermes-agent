// @vitest-environment jsdom
import { act, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import { expect, it, vi } from 'vitest'

import { WeixinAssignmentPreparationError } from '@/api/weixin-assignment-error'
import { createBrowserWorkspaceHost } from '@/browser-workspace-host'
import { installRendererHost } from '@/renderer-host'

import { useWeixinWork, weixinInstruction } from './weixin-work-status'

const tender = '给我从微信约 Amy Q 今天下午两点在天阳光集采平台招采室，进行项目投标。'

it('routes only an explicit Wingman WeChat instruction', () => {
  expect(weixinInstruction('Check WeChat')).toBeNull()
  expect(weixinInstruction('@wingman check the tender')).toBeNull()
  expect(weixinInstruction('@Wingman WeChat: Check the reply')).toBe('Check the reply')
  expect(weixinInstruction('@wingman 微信：确认时间')).toBe('确认时间')
  expect(weixinInstruction('@wingman ' + tender)).toBe(tender)
  expect(weixinInstruction('@wingman Ask Bowen via WeChat to confirm the time'))
    .toBe('Ask Bowen via WeChat to confirm the time')
  expect(weixinInstruction('@wingman summarize the WeChat announcement')).toBeNull()
  expect(weixinInstruction(tender)).toBeNull()
})

it('keeps unsupported browser WeChat assignments out of task recovery and Main', async () => {
  vi.stubEnv('VITE_TASK_RUNTIME', '1')
  vi.stubEnv('VITE_WINMAN', '0')
  const dispose = installRendererHost(createBrowserWorkspaceHost())
  const key = 'wingman-weixin:' + JSON.stringify(['scope', 'default', 'native-session'])
  const previous = JSON.stringify({ conversation_id: 'retained', turn_id: 'turn' })
  localStorage.setItem(key, previous)
  const requestOwner = vi.fn().mockRejectedValue(new Error('Workspace WeChat task assignment is unavailable.'))

  const hook = renderHook(() => useWeixinWork({
    gateway: null, requestOwner, sessionId: 'native-session', ownerConnectionId: 'scope'
  }))

  try {
    expect(hook.result.current.submit('ordinary chat')).toBeNull()
    await act(async () => {
      expect(await hook.result.current.submit('@wingman WeChat: Check the reply')).toBe(false)
    })
    render(hook.result.current.status)
    expect(screen.getByText('WeChat task assignment is unavailable in this Workspace browser.')).toBeTruthy()
    expect(requestOwner).not.toHaveBeenCalled()
    expect(localStorage.getItem(key)).toBe(previous)
  } finally {
    hook.unmount()
    localStorage.removeItem(key)
    dispose()
    vi.unstubAllEnvs()
  }
})

it('uses one task identity and recovers only that task QR after reopening', async () => {
  localStorage.clear()
  const create = vi.fn()
  const read = vi.fn()
  const qr = vi.fn()

  const requestOwner = async <T,>(method: string, params?: Record<string, unknown>): Promise<T> => {
    const work = {conversationId: params?.conversation_id, turnId: params?.turn_id,
      workId: 'work', state: 'running', awaitingScan: true}

    if (method === 'weixin.work.create') { create(params) }

    if (method === 'weixin.work.read') { read(params) }

    if (method === 'weixin.work.qr') { qr(params) }

    return (method === 'weixin.work.qr' ? 'data:image/png;base64,fixture' : work) as T
  }

  const props = {gateway: null, requestOwner, sessionId: 'native-session', ownerConnectionId: 'scope'}
  const first = renderHook(() => useWeixinWork(props))

  expect(first.result.current.submit('ordinary chat')).toBeNull()
  await act(async () => {
    expect(await first.result.current.submit('@wingman ' + tender, {submission_id: 'turn'})).toBe(true)
  })
  await waitFor(() => expect(qr).toHaveBeenCalled())
  const task = create.mock.calls[0][0]

  expect(task).toMatchObject({turn_id: 'turn', session_id: 'native-session', text: tender})
  await act(async () => {
    expect(await first.result.current.submit('@wingman ' + tender)).toBe(false)
  })
  first.unmount()

  const reopened = renderHook(() => useWeixinWork(props))

  await waitFor(() => expect(read).toHaveBeenCalledTimes(2))
  expect(qr).toHaveBeenLastCalledWith({conversation_id: task.conversation_id, turn_id: 'turn'})
  expect(create).toHaveBeenCalledTimes(1)
  reopened.unmount()
})


it('shows the exact proposal and waits for owner approval before posting it', async () => {
  localStorage.clear()
  const ref = {conversation_id: 'conversation', turn_id: 'turn'}
  localStorage.setItem('wingman-weixin:' + JSON.stringify(['scope', 'default', 'native-session']), JSON.stringify(ref))
  const approval = vi.fn()

  const work = {conversationId: 'conversation', turnId: 'turn', workId: 'work',
    state: 'waiting_for_owner', awaitingScan: false,
    drafts: [
      {kind: 'text', round: 1, peer_name: 'Fixture peer', text: 'Meet at 14:00?', approved: false,
        counterproposal_review: {original_text: 'Meet at 13:00?', peer_text: 'Can we meet an hour later?'}},
      {kind: 'file', round: 1, peer_name: 'Fixture peer', path: 'published/agenda.docx', sha256: 'a'.repeat(64), approved: false},
      {kind: 'text', round: 2, peer_name: 'Fixture peer', text: 'Meet at 15:00?', approved: false, expired: true},
    ]}

  const requestOwner = async <T,>(method: string, params?: Record<string, unknown>): Promise<T> => {
    if (method === 'weixin.work.approve') {approval(params)}

    return work as T
  }

  function Chat() {
    return useWeixinWork({gateway: null, requestOwner, sessionId: 'native-session', ownerConnectionId: 'scope'}).status
  }

  const screen = render(<Chat />)

  await screen.findByText('Meet at 14:00?')
  expect(screen.getByText('Meet at 13:00?')).toBeTruthy()
  expect(screen.getByText('Can we meet an hour later?')).toBeTruthy()
  expect(screen.getAllByText('WeChat recipient: Fixture peer')).toHaveLength(3)
  expect(screen.getByText('The proposed start time has passed. This confirmation can no longer be approved.')).toBeTruthy()
  expect(approval).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole('button', {name: 'Approve this message'}))
  await screen.findByText('Approved for delivery')
  expect(approval).toHaveBeenCalledOnce()
  expect(approval).toHaveBeenCalledWith({...ref, proposal: {kind: 'text', round: 1, peer_name: 'Fixture peer', text: 'Meet at 14:00?'}})
  expect(screen.getByText('published/agenda.docx')).toBeTruthy()
  fireEvent.click(screen.getByRole('button', {name: 'Approve this file'}))
  await waitFor(() => expect(screen.getAllByText('Approved for delivery')).toHaveLength(2))
  expect(approval).toHaveBeenLastCalledWith({...ref, proposal: {
    kind: 'file', round: 1, peer_name: 'Fixture peer', path: 'published/agenda.docx', sha256: 'a'.repeat(64),
  }})
  screen.unmount()
})

it('reconnects the original task after reopening without submitting the instruction again', async () => {
  localStorage.clear()
  const ref = {conversation_id: 'conversation', turn_id: 'turn'}
  localStorage.setItem('wingman-weixin:' + JSON.stringify(['scope', 'default', 'native-session']), JSON.stringify(ref))
  const request = vi.fn()

  const requestOwner = async <T,>(method: string, params?: Record<string, unknown>): Promise<T> => {
    request(method, params)

    return {conversationId: 'conversation', turnId: 'turn', workId: 'work', awaitingScan: false,
      state: method === 'weixin.work.cancel' ? 'cancelled' : method === 'weixin.work.resume' ? 'running' : 'waiting_for_peer'} as T
  }

  function Chat() {
    return useWeixinWork({gateway: null, requestOwner, sessionId: 'native-session', ownerConnectionId: 'scope'}).status
  }

  const screen = render(<Chat />)

  fireEvent.click(await screen.findByRole('button', {name: 'Reconnect to WeChat task'}))
  await screen.findByText('WeChat task · running')
  fireEvent.click(screen.getByRole('button', {name: 'Cancel WeChat task'}))
  await screen.findByText('WeChat task · cancelled')
  expect(screen.queryByRole('button', {name: 'Cancel WeChat task'})).toBeNull()
  expect(request.mock.calls).toEqual([
    ['weixin.work.read', ref], ['weixin.work.resume', ref], ['weixin.work.cancel', ref],
  ])
  screen.unmount()
})

it('shows the agreed slot only after the meeting owner returns a commitment', async () => {
  localStorage.clear()
  const ref = {conversation_id: 'conversation', turn_id: 'turn'}
  localStorage.setItem('wingman-weixin:' + JSON.stringify(['scope', 'default', 'native-session']), JSON.stringify(ref))
  const commit = vi.fn()
  const ownerCopy = vi.fn()

  const requestOwner = async <T,>(method: string, params?: Record<string, unknown>): Promise<T> => {
    const work = {conversationId: 'conversation', turnId: 'turn', workId: 'work', awaitingScan: false,
      state: 'completed', meetingAgreementReady: true,
      drafts: [{kind: 'file', round: 1, peer_name: 'Fixture peer', path: 'published/agenda.md',
        sha256: 'a'.repeat(64), approved: true}]}

    if (method === 'weixin.work.approve') {ownerCopy(params)}

    if (method === 'weixin.work.resume') {
      commit(params)

      return {...work, meeting: {id: 'case', start: '2099-01-01T06:00:00+00:00',
        end: '2099-01-01T06:30:00+00:00', timezone: 'Asia/Shanghai', location: 'Tender Room'}} as T
    }

    return work as T
  }

  function Chat() {
    return useWeixinWork({gateway: null, requestOwner, sessionId: 'native-session', ownerConnectionId: 'scope'}).status
  }

  const screen = render(<Chat />)

  await screen.findByText('Meeting agreed')
  expect(screen.getByText('Tender Room')).toBeTruthy()
  expect(commit).toHaveBeenCalledExactlyOnceWith(ref)
  fireEvent.click(screen.getByRole('button', {name: 'Send me a WeChat copy'}))
  await screen.findByText('Your File Transfer copy was queued')
  expect(ownerCopy).toHaveBeenCalledExactlyOnceWith({...ref, proposal: {
    kind: 'file', round: 1, peer_name: 'Fixture peer', path: 'published/agenda.md',
    sha256: 'a'.repeat(64), owner_copy: true,
  }})
  screen.unmount()
})

it('opens the Workspace account linker for a failed browser task without resubmitting it', async () => {
  const ref = { conversation_id: 'conversation', turn_id: 'turn' }
  const key = 'wingman-weixin:' + JSON.stringify(['scope', 'default', 'native-session'])
  localStorage.setItem(key, JSON.stringify(ref))
  const host = createBrowserWorkspaceHost()
  const identity = vi.fn().mockResolvedValue({ authenticated: true, protected_weixin_pc_qr: true })

  const dispose = installRendererHost({
    ...host,
    workspace: { ...host.workspace!, identity },
    personalWeixinView: ({ onConnected }) => (
      <button onClick={onConnected}>Finish account link</button>
    )
  })

  const requestOwner = vi.fn().mockResolvedValue({
    conversationId: 'conversation', turnId: 'turn', workId: 'work', state: 'failed', awaitingScan: false
  })

  function Chat() {
    return useWeixinWork({ gateway: null, requestOwner, sessionId: 'native-session', ownerConnectionId: 'scope' }).status
  }

  const ui = render(<Chat />)

  try {
    fireEvent.click(await ui.findByRole('button', { name: 'Reconnect personal Weixin' }))
    fireEvent.click(await ui.findByRole('button', { name: 'Finish account link' }))
    expect(await ui.findByText('Personal Weixin is connected.')).toBeTruthy()
    expect(identity).toHaveBeenCalledWith(window.location.origin)
    expect(requestOwner.mock.calls.map(([method]) => method)).toEqual(['weixin.work.read'])
  } finally {
    ui.unmount()
    dispose()
    localStorage.removeItem(key)
  }
})

it('keeps a preparation denial out of task recovery and retains the unsent draft', async () => {
  const key = 'wingman-weixin:' + JSON.stringify(['scope', 'default', 'native-session'])
  localStorage.removeItem(key)

  const requestOwner = vi.fn().mockRejectedValue(new WeixinAssignmentPreparationError('Wingman unavailable'))

  const hook = renderHook(() => useWeixinWork({
    gateway: null, requestOwner, sessionId: 'native-session', ownerConnectionId: 'scope'
  }))

  await act(async () => {
    expect(await hook.result.current.submit('@wingman WeChat: Draft the reply')).toBe(false)
  })
  render(hook.result.current.status)
  expect(screen.getByText('Wingman is unavailable for this conversation.')).toBeTruthy()
  expect(localStorage.getItem(key)).toBeNull()
  expect(requestOwner.mock.calls.map(([method]) => method)).toEqual(['weixin.work.create'])
  hook.unmount()
})
