import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { WechatSettings } from './wechat-settings'

afterEach(cleanup)

it('opens no inputs without a protected local interaction', () => {
  const { container } = render(<WechatSettings locale="en" />)
  expect(container.querySelector('input')).toBeNull()
  expect(screen.getByText('Cannot verify setup')).toBeTruthy()
})

it('requires manual edit and save, clears both inputs before awaiting a status', async () => {
  const save = vi.fn(async () => 'set' as const)
  const cancel = vi.fn()

  const open = vi.fn(async () => ({
    save,
    cancel,
    signal: new AbortController().signal,
    status: 'unset' as const,
    target: 'Synthetic / Fixture / 0.6.1'
  }))

  const { container } = render(<WechatSettings locale="en" open={open} />)
  expect(open).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole('button', { name: 'Configure locally' }))
  const id = (await screen.findByLabelText('AppID')) as HTMLInputElement
  const key = screen.getByLabelText('AppSecret') as HTMLInputElement

  for (const input of [id, key]) {
    expect(input.type).toBe('password')
    expect(input.name).toBe('')
    fireEvent.change(input, { target: { value: 'synthetic-marker' } })
  }

  expect(save).not.toHaveBeenCalled()
  const submit = screen.getByRole('button', { name: 'Save in local Vault' })
  fireEvent.click(submit)
  fireEvent.click(submit)
  expect(id.value + key.value).toBe('')
  await screen.findByText('Saved locally')
  expect(save).toHaveBeenCalledTimes(1)
  expect(container.innerHTML).not.toContain('synthetic-marker')
})

it.each(['cancel', 'expire', 'unknown'])('closes on %s without redispatch', async action => {
  const controller = new AbortController()

  const save = vi.fn(async (): Promise<'set'> => {
    throw Error('never-display-marker')
  })

  const cancel = vi.fn()

  const { container } = render(
    <WechatSettings
      locale="en"
      open={async () => ({ signal: controller.signal, save, cancel, status: 'unset' as const, target: 'Synthetic' })}
    />
  )

  fireEvent.click(screen.getByRole('button'))
  const field = await screen.findByLabelText('AppID')

  if (action === 'expire') {
    act(() => controller.abort())
  } else {
    fireEvent.click(screen.getByText(action === 'cancel' ? 'Cancel' : 'Save in local Vault'))
  }

  await waitFor(() => expect(field.isConnected).toBe(false))
  expect(save).toHaveBeenCalledTimes(action === 'unknown' ? 1 : 0)
  expect(container.innerHTML).not.toContain('never-display-marker')
})
