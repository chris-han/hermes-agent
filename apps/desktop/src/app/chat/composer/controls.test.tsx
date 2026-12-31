import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import type { ChatBarState } from '@/app/chat/composer/types'
import { ComposerActivityAnchor, ComposerActivityProvider } from '@/components/chat/composer-activity'
import { I18nProvider } from '@/i18n'
import { inactive, type NativeView } from '@/lib/local-voice-live'
import { $hudMode } from '@/store/hud'
import * as voiceStore from '@/store/voice-live'
import { applyWakeStartResult, applyWakeStatus, resetWakeWordState } from '@/store/wake-word'

import { ComposerControls } from './controls'

vi.mock('./model-pill', () => ({ ModelPill: () => null }))

const state: ChatBarState = {
  model: { canSwitch: false, model: '', provider: '' },
  tools: { enabled: false, label: '' },
  voice: { active: false, enabled: false }
}

function renderControls(overrides: Partial<React.ComponentProps<typeof ComposerControls>> = {}) {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <ComposerActivityProvider>
        <ComposerActivityAnchor voiceActive={Boolean(overrides.conversation?.active)} />
        <ComposerControls
        autoSpeak={false}
        busy={false}
        busyAction="stop"
        canSubmit={true}
        conversation={{
          active: false,
          level: 0,
          muted: false,
          onEnd: vi.fn(),
          onStart: vi.fn(),
          onStopTurn: vi.fn(),
          onToggleMute: vi.fn(),
          status: 'idle'
        }}
        disabled={false}
        hasComposerPayload={true}
        onDictate={vi.fn()}
        onQueue={vi.fn()}
        onToggleAutoSpeak={vi.fn()}
        state={state}
        voiceStatus="idle"
        {...overrides}
        />
      </ComposerActivityProvider>
    </I18nProvider>
  )
}

async function expectShortcutTooltip(label: string, shortcut: string) {
  fireEvent.pointerMove(screen.getByLabelText(label), { pointerType: 'mouse' })

  const tooltip = await screen.findByRole('tooltip')

  expect(tooltip.textContent).toContain(label)
  expect(tooltip.textContent).toContain(shortcut)
}

afterEach(() => {
  cleanup()
  $hudMode.set(false)
})

describe('native voice controls', () => {
  const native = (view: NativeView) => ({
    inputMode: 'conversation' as const,
    active: view.active, native: view, level: 0, muted: view.muted, status: view.phase,
    onEnd: vi.fn(), onStart: vi.fn(), onStopTurn: vi.fn(), onToggleMute: vi.fn()
  })

  it('uses a single circular microphone for the selected action even with ordinary STT disabled', () => {
    const conversation = native({ ...inactive('ready'), modelAvailability: 'available', ready: true, language: 'zh' })
    const onDictate = vi.fn()
    const { container, unmount } = renderControls({ conversation, hasComposerPayload: false, onDictate })
    const mic = screen.getByRole('button', { name: /Start voice conversation/i })
    expect(container.querySelector('[data-slot=composer-primary-action] button')).toBe(mic)
    fireEvent.click(mic)
    expect(conversation.onStart).toHaveBeenCalledOnce()
    expect(onDictate).not.toHaveBeenCalled()
    unmount()

    renderControls({ conversation: { ...conversation, inputMode: 'dictation', native: undefined },
      hasComposerPayload: false, onDictate, state: { ...state, voice: { active: false, enabled: true } } })
    fireEvent.click(screen.getByRole('button', { name: /Voice dictation/i }))
    expect(onDictate).toHaveBeenCalledOnce()
    expect(conversation.onStart).toHaveBeenCalledOnce()
  })

  it('does not use ordinary dictation while local settings are loading or a choice is saving', () => {
    const onDictate = vi.fn()
    const enabled = { ...state, voice: { active: false, enabled: true } }
    const conversation = { ...native(inactive('starting')), inputMode: undefined, pending: true }
    const { container } = renderControls({ conversation, hasComposerPayload: false, onDictate, state: enabled })
    const mic = container.querySelector<HTMLButtonElement>('[data-slot=composer-primary-action] button')!
    expect(mic.disabled).toBe(true)
    fireEvent.click(mic)
    expect(onDictate).not.toHaveBeenCalled()
  })

  it('keeps the Send arrow with a payload and refuses to substitute dictation on disconnect', () => {
    const conversation = native(inactive('offline'))
    const onDictate = vi.fn()
    const enabled = { ...state, voice: { active: false, enabled: true } }
    const { unmount } = renderControls({ conversation, state: enabled, onDictate })
    expect(screen.getByRole('button', { name: 'Send' }).getAttribute('type')).toBe('submit')
    expect(screen.queryByRole('button', { name: /Start voice conversation/i })).toBeNull()
    unmount()
    renderControls({ conversation, state: enabled, hasComposerPayload: false, onDictate })
    const mic = screen.getByRole('button', { name: /Start voice conversation/i })
    expect(mic.hasAttribute('disabled')).toBe(true)
    fireEvent.click(mic)
    expect(conversation.onStart).not.toHaveBeenCalled()
    expect(onDictate).not.toHaveBeenCalled()
  })

  it('selects the input mode from the waveform without recording, dispatching or a separate Start item', async () => {
    Element.prototype.hasPointerCapture = vi.fn(() => false)
    Element.prototype.scrollIntoView = vi.fn()

    const selected = { mode: 'local-duplex' as const, preference: 'zh' as const, inputMode: 'conversation' as const,
      reason: null, available: false, voice: '', model: 'local' }

    const before = voiceStore.$voiceLiveStatus.get()
    voiceStore.$voiceLiveStatus.set(selected)
    const save = vi.spyOn(voiceStore, 'setVoiceInputMode').mockResolvedValue({ ...selected, inputMode: 'dictation' })
    const conversation = { ...native({ ...inactive('ready'), modelAvailability: 'available', ready: true }), local: true }
    const onDictate = vi.fn()

    try {
      renderControls({ conversation, onDictate, hasComposerPayload: false })
      const trigger = screen.getByRole('button', { name: /SemantierLive 4B.*ready/i })
      trigger.focus()
      fireEvent.keyDown(trigger, { key: 'Enter' })
      const menu = await screen.findByRole('menu')
      expect(menu.textContent).not.toMatch(/Start voice conversation/)
      expect(screen.getByRole('menuitemradio', { name: 'Voice conversation' }).getAttribute('aria-checked')).toBe('true')
      const dictation = screen.getByRole('menuitemradio', { name: 'Voice dictation' })
      expect(dictation.getAttribute('aria-checked')).toBe('false')
      fireEvent.keyDown(dictation, { key: 'Enter' })
      expect(save).toHaveBeenCalledWith('dictation')
      expect(onDictate).not.toHaveBeenCalled()
      expect(conversation.onStart).not.toHaveBeenCalled()
    } finally {
      save.mockRestore()
      voiceStore.$voiceLiveStatus.set(before)
    }
  })

  it('shows a reconnected model in white without losing the outstanding microphone warning', () => {
    const conversation = native({ ...inactive('ready'), modelAvailability: 'available', ready: true, warning: 'microphone' })
    const first = renderControls({ conversation })
    const trigger = screen.getByRole('button', { name: /SemantierLive 4B.*microphone/i })
    expect(trigger.querySelector('[data-slot=voice-settings-waveform]')?.getAttribute('class')).toContain('text-white')
    first.unmount()
    renderControls({ conversation, minimal: true })
    expect(screen.getByRole('button', { name: /SemantierLive 4B.*microphone/i })).toBeTruthy()
  })

  it('allows a keyboard language choice without opening a microphone', async () => {
    Element.prototype.hasPointerCapture = vi.fn(() => false)
    Element.prototype.scrollIntoView = vi.fn()

    const selected = { mode: 'local-duplex' as const, preference: 'follow-ui' as const, inputMode: 'conversation' as const, model: 'local',
      reason: null, available: false, voice: '' }

    const before = voiceStore.$voiceLiveStatus.get()
    voiceStore.$voiceLiveStatus.set(selected)
    const save = vi.spyOn(voiceStore, 'setNativeVoicePreference').mockResolvedValue(selected)
    const conversation = { ...native({ ...inactive('ready'), modelAvailability: 'available', ready: true, language: 'zh' as const }), local: true }

    try {
      renderControls({ conversation })
      const trigger = screen.getByRole('button', { name: /SemantierLive 4B.*ready/i })
      trigger.focus()
      fireEvent.keyDown(trigger, { key: 'Enter' })
      const sub = await screen.findByRole('menuitem', { name: /Language.*Follow UI/i })
      fireEvent.keyDown(sub, { key: 'ArrowRight' })
      const english = await screen.findByRole('menuitemradio', { name: 'English' })
      fireEvent.keyDown(english, { key: 'Enter' })
      expect(save).toHaveBeenCalledWith('en')
      expect(conversation.onStart).not.toHaveBeenCalled()
    } finally {
      save.mockRestore()
      voiceStore.$voiceLiveStatus.set(before)
    }
  })

  it('keeps the model-available waveform bright while resource loss disables only Start with its reason', () => {
    const conversation = native({ ...inactive('memory'), modelAvailability: 'available' })
    renderControls({ autoSpeak: true, conversation, hasComposerPayload: false })
    const trigger = screen.getByRole('button', { name: /SemantierLive 4B.*Model available.*memory/i })
    expect(trigger.hasAttribute('disabled')).toBe(false)
    expect(trigger.querySelector('[data-slot=voice-settings-waveform]')?.getAttribute('class')).toContain('text-white')
    const mic = screen.getByRole('button', { name: /Start voice conversation.*memory/i })
    expect(mic.hasAttribute('disabled')).toBe(true)
    fireEvent.click(mic)
    expect(conversation.onStart).not.toHaveBeenCalled()
  })

  it('keeps both disabled Start and the grey settings waveform honest when the model is unavailable', () => {
    const conversation = native({ ...inactive('unsupported'), modelAvailability: 'unavailable' })
    renderControls({ conversation, hasComposerPayload: false })
    const trigger = screen.getByRole('button', { name: /SemantierLive 4B.*Model unavailable/i })
    expect(trigger.hasAttribute('disabled')).toBe(false)
    expect(trigger.querySelector('[data-slot=voice-settings-waveform]')?.getAttribute('class')).toContain('--ui-text-tertiary')
    const mic = screen.getByRole('button', { name: /Start voice conversation/i })
    expect(mic.hasAttribute('disabled')).toBe(true)
    fireEvent.click(mic)
    expect(conversation.onStart).not.toHaveBeenCalled()
  })

  it('uses bright white for authenticated readiness, with no yellow connectivity accent', () => {
    renderControls({ conversation: native({ ...inactive('ready'), modelAvailability: 'available', ready: true, language: 'zh' }) })
    const icon = screen.getByRole('button', { name: /SemantierLive 4B.*ready/i }).querySelector('[data-slot=voice-settings-waveform]')
    expect(icon?.getAttribute('class')).toContain('text-white')
    expect(icon?.getAttribute('class')).not.toContain('--dt-primary-solid')
  })

  it.each(['listening', 'thinking', 'speaking'] as const)('uses one text-chat Stop to end native voice during %s', (phase) => {
    const conversation = native({ ...inactive('ready'), modelAvailability: 'available', active: true, capturing: true, ready: true, phase })
    renderControls({ disabled: true, conversation })
    const stop = screen.getByRole('button', { name: 'Stop' }) as HTMLButtonElement
    const mic = screen.getByRole('button', { name: 'Mute microphone' }) as HTMLButtonElement
    expect(stop.disabled).toBe(false)
    expect(stop.getAttribute('data-shape')).toBe('round')
    expect(stop.getAttribute('data-tour')).toBe('chat-composer-send')
    expect(stop.className).toContain('bg-foreground text-background')
    expect(stop.className).not.toContain('--dt-primary-solid')
    expect(stop.querySelector('[class*="animate-"]')).toBeNull()
    expect(screen.getAllByRole('button')).toHaveLength(2)
    expect(screen.queryByRole('button', { name: /Stop the reply|End voice|Wake word/i })).toBeNull()
    const activity = screen.getByRole('status')
    expect(activity.getAttribute('aria-label')).toBe(phase[0].toUpperCase() + phase.slice(1))
    expect(activity.closest('[data-slot="composer-activity"]')).not.toBeNull()
    expect(activity.querySelector('[data-slot="aui_thread-thinking"]')).toBeNull()
    expect(activity.querySelector('[data-slot="duplex-level-backdrop"]')?.getAttribute('aria-hidden')).toBe('true')
    expect(activity.querySelector('[data-activity-label]')).toBeNull()
    expect(activity.querySelector('[aria-hidden="true"].font-mono')?.textContent).toBe('0:00')
    expect(stop.parentElement?.textContent).not.toContain(activity.textContent!)
    expect(mic.disabled).toBe(false)
    fireEvent.click(mic)
    expect(conversation.onToggleMute).toHaveBeenCalledOnce()
    fireEvent.click(stop)
    expect(conversation.onEnd).toHaveBeenCalledOnce()
    expect(conversation.onStopTurn).not.toHaveBeenCalled()
    expect(conversation.onStart).not.toHaveBeenCalled()
  })

  it('restores Live Start independently of a delegated Chat task still running after End', () => {
    const conversation = native({ ...inactive('ready'), modelAvailability: 'available', ready: true,
      language: 'zh', afterEnd: true })
    const { container } = renderControls({ conversation, busy: true, busyAction: 'stop',
      canSubmit: true, hasComposerPayload: false })
    const mic = screen.getByRole('button', { name: /Start voice conversation/i })
    expect(container.querySelector('[data-slot=composer-primary-action] button')).toBe(mic)
    expect(screen.getByRole('button', { name: 'Stop' }).getAttribute('type')).toBe('submit')
    fireEvent.click(mic)
    expect(conversation.onStart).toHaveBeenCalledOnce()
    expect(conversation.onEnd).not.toHaveBeenCalled()
  })

  it('keeps native Stop actionable while the microphone opens, without inert controls', async () => {
    const conversation = native({ ...inactive('starting'), active: true })
    renderControls({ conversation, disabled: true })
    const stop = screen.getByRole('button', { name: 'Stop' }) as HTMLButtonElement
    expect(stop.disabled).toBe(false)
    expect(screen.getAllByRole('button')).toHaveLength(1)
    expect(screen.getByRole('status').textContent).toBe('Getting ready')
    fireEvent.pointerMove(stop, { pointerType: 'mouse' })
    expect((await screen.findByRole('tooltip')).textContent).toContain('End voice conversation')
    fireEvent.click(stop)
    expect(conversation.onEnd).toHaveBeenCalledOnce()
    expect(conversation.onStopTurn).not.toHaveBeenCalled()
  })

  it('keeps unmute distinct from Stop and preserves the passive muted status in a compact native row', () => {
    const conversation = native({ ...inactive('ready'), modelAvailability: 'available', active: true, capturing: true, muted: true, ready: true, phase: 'listening' })
    renderControls({ conversation, minimal: true })
    const mic = screen.getByRole('button', { name: 'Unmute microphone' })
    expect(mic.getAttribute('aria-pressed')).toBe('true')
    const muted = screen.getByRole('status')
    expect(muted.getAttribute('aria-label')).toBe('Muted')
    expect(muted.querySelector('[data-slot="duplex-level-backdrop"]')).toBeNull()
    expect(screen.getAllByRole('button')).toHaveLength(2)
    fireEvent.click(mic)
    expect(conversation.onToggleMute).toHaveBeenCalledOnce()
    expect(conversation.onEnd).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Stop' }))
    expect(conversation.onEnd).toHaveBeenCalledOnce()
  })

  it('preserves distinct stop-listening and end actions for ordinary chained voice', () => {
    const conversation = { active: true, level: 0, muted: false, status: 'listening' as const, onEnd: vi.fn(), onStart: vi.fn(), onStopTurn: vi.fn(), onToggleMute: vi.fn() }
    renderControls({ conversation })
    fireEvent.click(screen.getByRole('button', { name: 'Stop listening and send' }))
    expect(conversation.onStopTurn).toHaveBeenCalledOnce()
    expect(conversation.onEnd).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'End voice conversation' }))
    expect(conversation.onEnd).toHaveBeenCalledOnce()
  })
})

describe('HUD mode', () => {
  it('keeps voice settings keyboard-accessible beside Send in the docked composer', async () => {
    renderControls()
    expect(screen.queryByLabelText('Voice dictation')).toBeNull()
    expect(screen.queryByLabelText('Exit HUD mode')).toBeNull()
    expect(screen.queryByLabelText('Reset HUD size and position')).toBeNull()
    fireEvent.keyDown(screen.getByRole('button', { name: 'Voice' }), { key: 'Enter' })
    expect(await screen.findByRole('menuitemcheckbox', { name: 'Read replies aloud' })).toBeTruthy()
    expect(screen.getByRole('menuitemcheckbox', { name: /Wake word/i })).toBeTruthy()
  })

  it('folds them into one menu and offers the way out in the HUD', () => {
    $hudMode.set(true)
    renderControls()

    expect(screen.getByLabelText('Voice')).toBeTruthy()
    expect(screen.getByLabelText('Reset HUD size and position')).toBeTruthy()
    expect(screen.getByLabelText('Exit HUD mode')).toBeTruthy()

    // Folded away, not duplicated — the whole point is the row's width back.
    expect(screen.queryByLabelText('Voice dictation')).toBeNull()
    expect(screen.queryByLabelText('Read replies aloud')).toBeNull()
  })

  // A collapsed menu that looked idle while the mic was open would be a worse
  // trade than the space it saves, so the trigger reports the live state.
  it('keeps voice settings beside the direct stop action', () => {
    $hudMode.set(true)
    renderControls({ voiceStatus: 'recording' })

    expect(screen.getByLabelText('Stop dictation')).toBeTruthy()
    expect(screen.getByLabelText('Voice')).toBeTruthy()
  })
})

// Model controls can fold away. Keep the microphone settings alongside the primary action.
describe('narrow tiles', () => {
  it('folds the voice controls into one menu without entering HUD mode', () => {
    renderControls()

    expect(screen.getByLabelText('Voice')).toBeTruthy()
    expect(screen.queryByLabelText('Voice dictation')).toBeNull()
    expect(screen.queryByLabelText('Read replies aloud')).toBeNull()

    expect(screen.getByLabelText('Voice').querySelector('[data-slot="voice-settings-waveform"]')).toBeTruthy()
    expect(screen.getByLabelText('Send')).toBeTruthy()

    expect(screen.queryByLabelText('Exit HUD mode')).toBeNull()
  })

  it('keeps Send and waveform settings at the tightest width', () => {
    renderControls({ minimal: true })

    expect(screen.getByLabelText('Send')).toBeTruthy()
    expect(screen.getByLabelText('Voice')).toBeTruthy()
  })

  it('keeps Stop reachable mid-turn at the tightest width', () => {
    renderControls({ busy: true, busyAction: 'stop', hasComposerPayload: false, minimal: true })

    expect(screen.getByLabelText('Stop')).toBeTruthy()
  })
})

describe('ComposerControls shortcut tooltips', () => {
  it('dictates directly from the empty primary action without submitting', () => {
    const onDictate = vi.fn()
    renderControls({ hasComposerPayload: false, canSubmit: false, onDictate,
      state: { ...state, voice: { active: false, enabled: true } } })
    const mic = screen.getByLabelText('Voice dictation') as HTMLButtonElement
    expect(mic.type).toBe('button')
    expect(screen.queryByLabelText('Send')).toBeNull()
    fireEvent.click(mic)
    expect(onDictate).toHaveBeenCalledOnce()
    expect(screen.getByLabelText('Voice').querySelector('[data-slot="voice-settings-waveform"]')).toBeTruthy()
  })

  it('keeps Stop dictation reachable even if connectivity drops during recording', () => {
    const onDictate = vi.fn()
    renderControls({ minimal: true, voiceStatus: 'recording', disabled: true, onDictate })
    fireEvent.click(screen.getByLabelText('Stop dictation'))
    expect(onDictate).toHaveBeenCalledOnce()
  })

  it('disables the microphone while disconnected', () => {
    renderControls({ hasComposerPayload: false, disabled: true })
    expect((screen.getByLabelText('Voice dictation') as HTMLButtonElement).disabled).toBe(true)
  })

  it('labels busy Send with the effective configured action', async () => {
    renderControls({ busy: true, busyAction: 'steer' })

    await expectShortcutTooltip('Steer the current run', '↵')
  })

  it('shows Stop only when the composer is empty mid-turn', async () => {
    renderControls({ busy: true, busyAction: 'stop', canSubmit: true, hasComposerPayload: false })

    await expectShortcutTooltip('Stop', '↵')
  })

  it('answers a waiting card with Send when the draft has text, and offers no Queue', () => {
    renderControls({ busy: true, busyAction: 'queue', cardWaiting: true, hasComposerPayload: true })

    expect(screen.getByLabelText('Send')).toBeTruthy()
    expect(screen.queryByLabelText('Stop')).toBeNull()
    expect(screen.queryByLabelText('Queue message')).toBeNull()
  })

  it('keeps Stop enabled while a card waits and the draft is empty', () => {
    renderControls({ busy: true, busyAction: 'stop', canSubmit: true, cardWaiting: true, hasComposerPayload: false })

    expect(screen.getByLabelText('Stop').hasAttribute('disabled')).toBe(false)
  })

  it('shows Ctrl+Enter for Queue as the secondary mid-turn action', async () => {
    renderControls({ busy: true, busyAction: 'interrupt' })

    await expectShortcutTooltip('Queue message', 'Ctrl+↵')
  })

  it('hides Queue while idle even if the composer has a payload', () => {
    renderControls({ busy: false, busyAction: 'queue', hasComposerPayload: true })

    expect(screen.queryByLabelText('Queue message')).toBeNull()
    expect(screen.getByLabelText('Send')).toBeTruthy()
  })
})

describe('wake-word ear visibility', () => {
  afterEach(() => {
    resetWakeWordState()
  })

  const findEar = async () => {
    const trigger = screen.getByRole('button', { name: /Voice|Wake word/i })
    fireEvent.keyDown(trigger, { key: 'Enter' })

    return screen.findByRole('menuitemcheckbox', { name: /Wake word/i })
  }

  it('stays reachable during a busy agent turn', async () => {
    applyWakeStatus({ available: true, enabled: true, listening: true, phrase: 'hey hermes' })
    renderControls({ busy: true, busyAction: 'stop' })

    expect((await findEar()).getAttribute('aria-checked')).toBe('true')
  })

  it('stays reachable (enabled in config) even when a start was refused', async () => {
    applyWakeStatus({ available: true, enabled: true, listening: false, phrase: 'hey hermes' })
    // Transient refusal marks available false but enabled keeps it mounted.
    applyWakeStartResult({ hint: 'mic busy', reason: 'unavailable', started: false })
    renderControls()

    expect((await findEar()).getAttribute('aria-checked')).toBe('false')
  })

  it('stays reachable (never hides) even when unavailable and not enabled', async () => {
    applyWakeStatus({ available: false, enabled: false, listening: false, phrase: 'hey hermes' })
    applyWakeStartResult({ hint: 'run `hermes tools` (Voice section)', reason: 'unavailable', started: false })
    renderControls()

    expect((await findEar()).getAttribute('aria-disabled')).not.toBe('true')
  })

  it('shows a disabled paused ear inside the voice-conversation pill', () => {
    applyWakeStatus({ available: true, enabled: true, listening: true, phrase: 'hey hermes' })
    renderControls({
      conversation: {
        active: true,
        level: 0,
        muted: false,
        onEnd: vi.fn(),
        onStart: vi.fn(),
        onStopTurn: vi.fn(),
        onToggleMute: vi.fn(),
        status: 'listening'
      }
    })

    const ear = screen.getByLabelText('Wake word: "hey hermes" — paused during voice chat')
    expect((ear as HTMLButtonElement).disabled).toBe(true)
  })
})
