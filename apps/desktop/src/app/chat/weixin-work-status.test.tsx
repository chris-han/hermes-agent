// @vitest-environment jsdom
import { act, renderHook, waitFor } from '@testing-library/react'
import { expect, it, vi } from 'vitest'

import { useWeixinWork, weixinInstruction } from './weixin-work-status'

it('routes only an explicit Wingman WeChat instruction', () => {
  expect(weixinInstruction('Check WeChat')).toBeNull()
  expect(weixinInstruction('@wingman check the tender')).toBeNull()
  expect(weixinInstruction('@Wingman WeChat: Check the reply')).toBe('Check the reply')
  expect(weixinInstruction('@wingman 微信：确认时间')).toBe('确认时间')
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
    expect(await first.result.current.submit('@wingman WeChat: Check the reply', {submission_id: 'turn'})).toBe(true)
  })
  await waitFor(() => expect(qr).toHaveBeenCalled())
  const task = create.mock.calls[0][0]

  expect(task).toMatchObject({turn_id: 'turn', session_id: 'native-session', text: 'Check the reply'})
  await act(async () => {
    expect(await first.result.current.submit('@wingman WeChat: Check the reply')).toBe(false)
  })
  first.unmount()

  const reopened = renderHook(() => useWeixinWork(props))

  await waitFor(() => expect(read).toHaveBeenCalledTimes(2))
  expect(qr).toHaveBeenLastCalledWith({conversation_id: task.conversation_id, turn_id: 'turn'})
  expect(create).toHaveBeenCalledTimes(1)
  reopened.unmount()
})
