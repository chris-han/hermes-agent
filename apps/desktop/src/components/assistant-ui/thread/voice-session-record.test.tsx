import { act, cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { recordCanonicalOwner } from '@/api/canonical-protocol'
import { useVoiceSessionRecords } from '@/app/chat/use-voice-session-records'
import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import type { HermesGateway } from '@/hermes'
import { toChatMessages } from '@/lib/chat-messages'
import { toRuntimeMessage } from '@/lib/chat-runtime'
import type { VoiceSessionRecord } from '@/lib/voice-session-record'
import type { SessionMessage } from '@/types/hermes'

import { stubThreadEnvironment, stubThreadViewportSize, ThreadRuntime } from '../test-utils'

import { TranscriptWindowProvider } from './transcript-window'
import { VoiceSessionRecordRow } from './voice-session-record'

import { Thread } from '.'

stubThreadEnvironment()
stubThreadViewportSize()
afterEach(cleanup)

const receipt: VoiceSessionRecord = {
  epoch: 'a'.repeat(32), ended_at: 1780000000, started_at: 1779999990, retain_original: false,
  status: 'partial', partial: true, segments: [
    { channel: 'microphone', offset_ms: 100, text: 'user secret fixture', boundary_known: false },
    { channel: 'assistant_playback', offset_ms: 1400, text: 'assistant fixture', boundary_known: true }
  ]
}

describe('Voice session Canvas record', () => {
  it.each([
    ['queued', /Queued for transcription|等待转写/],
    ['transcribing', /Transcribing in background|后台转写中/],
    ['completed', /No speech detected|未检测到语音/],
    ['busy', /Local transcription was busy|本地转写繁忙/],
    ['unavailable', /Local transcription unavailable|本地转写不可用/],
    ['cancelled', /Transcription cancelled|转写已取消/],
    ['failed', /Transcription failed|转写失败/]
  ] as const)('distinguishes %s from an empty final result', (status, label) => {
    const { container, getByRole } = render(
      <VoiceSessionRecordRow record={{ ...receipt, status, partial: false, segments: [] }} />
    )

    const toggle = getByRole('button', { name: label })

    expect(toggle.getAttribute('aria-expanded')).toBe('false')
    fireEvent.click(toggle)
    expect(/No transcript segments|没有可显示的语音片段/.test(container.textContent ?? ''))
      .toBe(status !== 'queued' && status !== 'transcribing')
  })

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

function wireRecord(record: VoiceSessionRecord) {
  return {
    role: 'system', display_kind: 'native_voice_session', record_id: 'native_voice_session:' + record.epoch,
    timestamp: record.ended_at, content: '', display_metadata: { native_voice_session: record }
  }
}

const liveSession = 'stored-live'
const binding = {}

const queued: VoiceSessionRecord = {
  ...receipt, status: 'queued', partial: false, segments: [], duration_ms: 10600
}

const complete: VoiceSessionRecord = {
  ...queued, status: 'completed', provider: 'sensevoice', model: 'sensevoice-small-int8',
  segments: [...receipt.segments].reverse()
}

function direct(id: number, epoch: string, text: string, state = 'drained'): SessionMessage {
  return {
    role: 'assistant', id, timestamp: queued.ended_at - 8 + id, content: text,
    display_metadata: JSON.stringify({ native_playback: { kind: 'direct', epoch, generation: 1, origin: 41, state } })
  }
}

function mixedHistory(rows: SessionMessage[], records: VoiceSessionRecord[], historical = false) {
  return <ThreadRuntime messages={toChatMessages(rows).map(toRuntimeMessage)}>
    <TranscriptWindowProvider value={{
      olderAvailable: false, expandWindow: () => {}, isHistorical: historical,
      voiceHistory: { records, hasOlderPhysical: false, hasOlder: false, loading: false, error: false,
        loadOlder: async () => false }
    }}>
      <Thread sessionId="runtime-live" sessionKey={liveSession} />
    </TranscriptWindowProvider>
  </ThreadRuntime>
}

describe('stopped Live sessions in ordinary Chat history', () => {
  it('groups direct replies by epoch, preserves delegated turns and expands two calls independently', async () => {
    const next = { ...complete, epoch: 'b'.repeat(32), ended_at: queued.ended_at + 10 }

    const rows: SessionMessage[] = [
      { role: 'user', id: 1, content: 'delegated question', timestamp: queued.ended_at - 8 },
      { role: 'assistant', id: 2, content: 'same answer', timestamp: queued.ended_at - 7 },
      direct(3, queued.epoch, 'same answer', 'interrupted'),
      { ...direct(4, next.epoch, 'second reply'), timestamp: queued.ended_at + 1 }
    ]

    const { container, rerender } = render(mixedHistory(rows, [next, queued]))
    const cards = () => [...container.querySelectorAll('[data-slot=native-voice-session]')]
    await waitFor(() => expect(cards()).toHaveLength(2))
    expect(container.textContent).toContain('delegated question')
    expect(container.textContent?.match(/same answer/g)).toHaveLength(1)
    expect(container.textContent).not.toContain('second reply')
    expect(container.querySelectorAll('[data-slot=aui_message-group]')).toHaveLength(1)

    fireEvent.click(cards()[0].querySelector('button')!)
    expect(cards()[0].textContent).toContain('same answer')
    expect(cards()[0].textContent).toMatch(/interrupted|打断/i)
    expect(cards()[1].textContent).not.toContain('second reply')
    rerender(mixedHistory(rows, [next, complete]))
    await waitFor(() => expect(cards()[0].textContent).toContain('user secret fixture'))
    fireEvent.click(cards()[1].querySelector('button')!)
    fireEvent.click(cards()[0].querySelector('button')!)
    expect(cards()[1].textContent).toContain('second reply')
    expect(cards()[0].textContent).not.toContain('same answer')
    expect(toChatMessages(rows).map(row => row.rowId)).toEqual([1, 2, 3, 4])
  })

  it('leaves malformed, unmatched and off-page replies readable in their physical turn', async () => {
    const rows = [
      direct(1, queued.epoch, 'outside this page'),
      direct(2, 'c'.repeat(32), 'missing record'),
      direct(3, queued.epoch, 'bad receipt', 'bogus')
    ]

    const { container, rerender } = render(mixedHistory(rows, [complete], true))
    await waitFor(() => expect(container.textContent).toContain('outside this page'))
    rerender(mixedHistory(rows, [complete]))
    await waitFor(() => expect(container.textContent).not.toContain('outside this page'))
    expect(container.textContent).toContain('missing record')
    expect(container.textContent).toContain('bad receipt')
  })
})

// The gateway fixture supplies only the same ordered, display-only page read by
// an attached pane. The real hook, wire validator, Canvas and receipt own the view.
function historyFixture() {
  let row = queued
  let listener: ((event: object) => void) | undefined
  const read = vi.fn(async (session_id: string) => ({ session_id, records: [wireRecord(row)], next_cursor: null }))

  const gateway = {
    nativeVoiceHistoryEpoch: () => '1:1',
    nativeVoiceRecords: read,
    on: (type: string, notify: (event: object) => void) => {
      expect(type).toBe('session.updated')
      listener = notify

      return () => { listener = undefined }
    }
  } as unknown as HermesGateway

  return {
    gateway, read,
    store: (record: VoiceSessionRecord) => { row = record },
    announce: (session = liveSession, owner: string | null = 'work') => {
      const event = { session_id: session, profile: 'work', payload: { native_voice_records_changed: true } }

      if (owner) { recordCanonicalOwner(event, owner) }
      listener?.(event)
    }
  }
}

function Canvas({ gateway }: { gateway: HermesGateway }) {
  const history = useVoiceSessionRecords({
    gateway, storedId: liveSession, runtimeId: 'runtime-live', profile: 'work', connectionId: 'local', enabled: true, binding
  })

  return <ThreadRuntime messages={[]}>
    <TranscriptWindowProvider value={{
      olderAvailable: false, expandWindow: () => {}, voiceHistory: { ...history, hasOlderPhysical: false }
    }}>
      <Thread sessionId="runtime-live" sessionKey={liveSession} />
    </TranscriptWindowProvider>
  </ThreadRuntime>
}

describe('Live-only Chat history', () => {
  it('refreshes one collapsed row for its own notifications, deduplicates End and reopens in playback order', async () => {
    const fixture = historyFixture()
    const view = render(<Canvas gateway={fixture.gateway} />)
    const first = await view.findByRole('button', { name: /Queued for transcription|等待转写/ })

    expect(fixture.read).toHaveBeenCalledWith(liveSession, 'work', null, expect.any(AbortSignal))
    act(() => {
      fixture.announce('foreign')
      fixture.announce(liveSession, 'other')
      fixture.announce(liveSession, null)
    })
    expect(fixture.read).toHaveBeenCalledTimes(1)
    fixture.store({ ...queued, status: 'transcribing' })
    act(() => fixture.announce())
    expect(await view.findByRole('button', { name: /Transcribing in background|后台转写中/ })).toBe(first)
    fixture.store(complete)
    act(() => {
      fixture.announce()
      fixture.announce()
    })
    expect(await view.findByRole('button', { name: /Transcription complete|转写完成/ })).toBe(first)
    expect(first.getAttribute('aria-expanded')).toBe('false')
    expect(view.container.querySelectorAll('[data-slot="native-voice-session"]')).toHaveLength(1)
    expect(view.container.querySelector('[data-role="user"], [data-role="assistant"]')).toBeNull()
    view.unmount()

    const fresh = render(<Canvas gateway={fixture.gateway} />)
    const toggle = await fresh.findByRole('button', { name: /Transcription complete|转写完成/ })

    expect(toggle.getAttribute('aria-expanded')).toBe('false')
    expect(toggle.textContent).toContain('0:10')
    expect(fresh.queryByText('user secret fixture')).toBeNull()
    fireEvent.click(toggle)
    const lines = fresh.getAllByRole('listitem')

    expect(lines).toHaveLength(2)
    expect(lines[0].textContent).toMatch(/User microphone input|用户麦克风输入/)
    expect(lines[0].textContent).toContain('user secret fixture')
    expect(lines[1].textContent).toMatch(/Assistant playback audio|助手播放音频/)
    expect(lines[1].textContent).toContain('assistant fixture')
  })

  it('retires a hidden pane read and never replaces a reopened failure with stale private text', async () => {
    const fixture = historyFixture()
    let finish!: () => void
    fixture.read.mockImplementationOnce(session_id => new Promise(resolve => {
      finish = () => resolve({ session_id, records: [wireRecord(complete)], next_cursor: null })
    }))

    const pane = (visible: boolean) => <PaneVisibleContext.Provider value={visible}>
      <Canvas gateway={fixture.gateway} />
    </PaneVisibleContext.Provider>

    const view = render(pane(true))

    await waitFor(() => expect(fixture.read).toHaveBeenCalledTimes(1))
    view.rerender(pane(false))
    fixture.store({ ...queued, status: 'failed' })
    act(() => fixture.announce())
    expect(fixture.read).toHaveBeenCalledTimes(1)
    view.rerender(pane(true))
    const failed = await view.findByRole('button', { name: /Transcription failed|转写失败/ })

    await act(async () => { finish() })
    expect(view.getByRole('button', { name: /Transcription failed|转写失败/ })).toBe(failed)
    fireEvent.click(failed)
    expect(view.queryByText('user secret fixture')).toBeNull()
    expect(view.container.querySelectorAll('[data-slot="native-voice-session"]')).toHaveLength(1)
  })
})
