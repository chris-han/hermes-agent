import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { I18nProvider } from '@/i18n'

import { AdaptiveComposer } from './composer-surface'
import { VoiceActivity } from './voice-activity'

afterEach(cleanup)

describe('VoiceActivity accessibility', () => {
  it('never inserts native capture activity into the editor surface', () => {
    const { container, rerender } = render(
      <I18nProvider configClient={null} initialLocale="en">
        <VoiceActivity state={{ elapsedSeconds: 65, level: 0.5, native: true, status: 'recording' }} />
      </I18nProvider>
    )
    expect(container.querySelector('[data-slot="dictation-waveform"]')).toBeNull()
    expect(screen.queryByRole('status')).toBeNull()
    rerender(
      <I18nProvider configClient={null} initialLocale="en">
        <VoiceActivity state={{ elapsedSeconds: 66, level: 0, native: true, status: 'recording' }} />
      </I18nProvider>
    )
    expect(container.querySelector('[data-slot="dictation-waveform"]')).toBeNull()
    expect(screen.queryByText('1:06')).toBeNull()
  })

  it('keeps one mounted editable draft visible before, during and after native voice', () => {
    const row = (active: boolean, hasText = false) => (
      <I18nProvider configClient={null} initialLocale="en">
        <AdaptiveComposer
          controls={null}
          hasText={hasText}
          hintId="draft-hint"
          input={<textarea aria-label="Draft" />}
          leading={null}
          voice={{ elapsedSeconds: 1, level: 0.5, native: active, status: active ? 'recording' : 'idle' }}
        />
      </I18nProvider>
    )
    const { container, rerender } = render(row(false))
    const draft = screen.getByRole('textbox', { name: 'Draft' }) as HTMLTextAreaElement
    rerender(row(true))
    expect(screen.getByRole('textbox', { name: 'Draft' })).toBe(draft)
    expect(draft.parentElement?.classList.contains('opacity-0')).toBe(false)
    expect(container.querySelector('[data-slot="dictation-waveform"]')).toBeNull()
    fireEvent.change(draft, { target: { value: 'Keep this draft' } })
    rerender(row(true, true))
    expect(draft.value).toBe('Keep this draft')
    expect(container.querySelector('[data-slot="dictation-waveform"]')).toBeNull()
    rerender(row(false, true))
    expect(screen.getByRole('textbox', { name: 'Draft' })).toBe(draft)
    expect(draft.value).toBe('Keep this draft')
  })

  it('keeps the dictation timer visible without announcing every tick', () => {
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <VoiceActivity state={{ elapsedSeconds: 65, level: 0.5, status: 'recording' }} />
      </I18nProvider>
    )

    const status = screen.getByRole('status')
    const timer = screen.getByText('1:05')

    expect(status.getAttribute('aria-live')).toBe('polite')
    expect(status.textContent).toContain('Dictating')
    expect(status.textContent).toContain('1:05')
    expect(timer.getAttribute('aria-hidden')).toBe('true')
  })
})
