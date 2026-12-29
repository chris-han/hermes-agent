import { fireEvent, render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'

import { inactive } from '@/lib/local-voice-live'

import { NativeVoiceReview } from './native-voice-review'

vi.mock('@/i18n', () => ({ useI18n: () => ({ locale: 'zh-CN' }) }))

it('distinguishes sending a proposed addition from stopping the current task', () => {
  const decide = vi.fn()
  const text = '只说火车的优点。'
  const view = { ...inactive('starting'), active: true }
  const review = { origin: 57, text, action: 'steer' as const }
  const ui = render(<NativeVoiceReview decide={decide} view={{ ...view, review }} />)
  expect(screen.getByRole('status').textContent).toContain(text)
  expect(screen.queryByText('停止任务')).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: '不发送' }))
  expect(decide).toHaveBeenLastCalledWith(false)
  fireEvent.click(screen.getByRole('button', { name: '发送补充' }))
  expect(decide).toHaveBeenLastCalledWith(true)
  ui.rerender(<NativeVoiceReview decide={decide} view={{ ...view, review: { ...review, action: 'stop' } }} />)
  expect(screen.queryByText('发送补充')).toBeNull()
  expect(screen.getByRole('button', { name: '停止任务' })).toBeTruthy()
  ui.rerender(<NativeVoiceReview decide={decide} view={view} />)
  expect(screen.queryByRole('button')).toBeNull()
})

it('offers an optional clarification without treating a short sound as a request to stop', () => {
  const decide = vi.fn()
  const view = { ...inactive('starting'), active: true, controlHint: { frame: 17 } }
  const ui = render(<NativeVoiceReview decide={decide} view={{ ...view, notice: 'delegateRejected' }} />)
  expect(screen.getByRole('status').textContent).toContain('调整任务')
  expect(screen.queryByText('停止任务')).toBeNull()
  expect(decide).not.toHaveBeenCalled()
  fireEvent.click(screen.getByRole('button', { name: '查看停止选项' }))
  expect(decide.mock.calls).toEqual([['review']])
  ui.rerender(<NativeVoiceReview decide={decide} view={{ ...view, controlHint: { frame: 17, requested: true } }} />)
  expect(screen.getByRole('button').hasAttribute('disabled')).toBe(true)
  ui.rerender(<NativeVoiceReview decide={decide} view={{ ...view, review: { action: 'stop', frame: 17 } }} />)
  expect(screen.getByRole('status').textContent).toBe('要停止当前后台任务吗？')
  expect(screen.queryByText('查看停止选项')).toBeNull()
  fireEvent.click(screen.getByRole('button', { name: '继续运行' }))
  expect(decide).toHaveBeenLastCalledWith(false)
})
