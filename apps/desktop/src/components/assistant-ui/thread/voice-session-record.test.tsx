import { cleanup, fireEvent, render } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import type { VoiceSessionRecord } from '@/lib/voice-session-record'

import { stubThreadEnvironment } from '../test-utils'

import { VoiceSessionRecordRow } from './voice-session-record'

stubThreadEnvironment()
afterEach(cleanup)

const receipt: VoiceSessionRecord = {
  epoch: 'a'.repeat(32), ended_at: 1780000000, started_at: 1779999990, retain_original: false,
  status: 'partial', partial: true, segments: [
    { channel: 'microphone', offset_ms: 100, text: 'user secret fixture', boundary_known: false },
    { channel: 'assistant_playback', offset_ms: 1400, text: 'assistant fixture', boundary_known: true }
  ]
}

describe('Voice session Canvas record', () => {
  it('is collapsed, has an accessible toggle, and never renders a normal turn', () => {
    const { container, getByRole } = render(<VoiceSessionRecordRow record={receipt} />)
    expect(container.querySelectorAll('[data-slot="native-voice-session"]').length).toBe(1)
    expect(container.querySelectorAll('[data-role="user"], [data-role="assistant"], [data-role="system"]').length).toBe(0)
    expect(container.textContent).not.toContain('user secret fixture')
    expect(container.textContent).toContain('0:10')
    const toggle = getByRole('button', { name: /Voice session|语音会话/ })
    expect(toggle.getAttribute('aria-expanded')).toBe('false')
    fireEvent.click(toggle)
    expect(toggle.getAttribute('aria-expanded')).toBe('true')
    expect(container.textContent).toContain('user secret fixture')
    expect(container.textContent).toContain('assistant fixture')
    expect(container.textContent).toContain('0:01')
    fireEvent.click(toggle)
    expect(container.textContent).not.toContain('assistant fixture')
  })
  it('prefers measured elapsed time across wall clock changes', () => {
    const record = { ...receipt, duration_ms: 67500 }
    const { container, rerender } = render(<VoiceSessionRecordRow record={record} />)
    expect(container.textContent).toContain('1:07')
    rerender(<VoiceSessionRecordRow record={{ ...record, started_at: undefined }} />)
    expect(container.textContent).toContain('1:07')
  })

  it('accurately renders empty, disabled receipts', () => {
    const { container, getByRole } = render(<VoiceSessionRecordRow record={{ ...receipt, status: 'disabled', partial: false, segments: [] }} />)
    fireEvent.click(getByRole('button', {name: /Voice session|语音会话/}))
    expect(container.textContent).toMatch(/No transcript segments|没有可显示的语音片段/)
  })
})
