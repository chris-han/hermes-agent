import { cleanup, render, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { ComposerActivityAnchor, ComposerActivityProvider } from '@/components/chat/composer-activity'

import { stubThreadEnvironment } from '../test-utils'

import { NativeVoiceSpeaking } from './native-voice-speaking'

stubThreadEnvironment()
afterEach(cleanup)

function Harness({ speaking=false, preparing=false, active=false, pending=false, enabled=true, row, mounted }: {
  row?: number; mounted?: number
  speaking?: boolean; preparing?: boolean; active?: boolean; pending?: boolean; enabled?: boolean
}) {
  return <ComposerActivityProvider>
    <ComposerActivityAnchor nativeAssistantPreparing={preparing} nativeAssistantRow={row} nativeAssistantSpeaking={speaking} nativeTranscriptPending={pending} voiceActive={active} />
    <div data-slot="aui_thread-content">
      {mounted && <div data-agent-response="" data-chat-row={mounted} data-slot="aui_assistant-message-root">
        <span data-slot="aui_assistant-avatar" />
        <div data-slot="aui_assistant-message-content">Answer</div>
      </div>}
      <NativeVoiceSpeaking enabled={enabled} />
    </div>
  </ComposerActivityProvider>
}

describe('native Canvas live identity', () => {
  it('uses only the exact mounted answer avatar even when history catches up during playback', async () => {
    const { container, rerender } = render(<Harness active mounted={37} preparing row={38} />)
    const avatars = () => container.querySelectorAll('[data-slot="aui_assistant-avatar"]')
    const attached = () => container.querySelector('[data-chat-row="38"] [data-slot="aui_assistant-message-content"] [data-voice-linked]')
    expect(avatars()).toHaveLength(2)
    rerender(<Harness active mounted={38} row={38} speaking />)
    await waitFor(() => expect(attached()).toBeTruthy())
    expect(avatars()).toHaveLength(1)
    expect(attached()?.textContent).toMatch(/reply playing|回复播放中/)
    rerender(<Harness active mounted={39} row={38} speaking />)
    await waitFor(() => expect(avatars()).toHaveLength(2))
    expect(container.querySelector('[data-voice-linked]')).toBeNull()
    rerender(<Harness mounted={38} />)
    expect(avatars()).toHaveLength(1)
    expect(container.querySelector('[data-voice-reply]')).toBeNull()
  })
  it('shows identity only on actual active native assistant playback, not listener or history', () => {
    const { container, rerender } = render(<Harness active />)
    expect(container.querySelector('[data-slot="native-voice-speaking"]')).toBeNull()
    rerender(<Harness active preparing />)
    expect(container.textContent).toMatch(/preparing playback|准备播报/)
    expect(container.textContent).not.toMatch(/reply playing|回复播放中/)
    rerender(<Harness active speaking />)
    expect(container.textContent).toMatch(/reply playing|回复播放中/)
    expect(container.querySelector('[data-slot="native-voice-speaking"]')).not.toBeNull()
    rerender(<Harness active enabled={false} speaking />)
    expect(container.querySelector('[data-slot="native-voice-speaking"]')).toBeNull()
    rerender(<Harness speaking />)
    expect(container.querySelector('[data-slot="native-voice-speaking"]')).toBeNull()
  })
  it('anchors one current identity through preparation, playback and a concurrent old transcription', () => {
    const { container, rerender } = render(<Harness active pending preparing />)
    const status = () => container.querySelector('[role="status"][data-slot="native-voice-speaking"]')
    expect(status()?.hasAttribute('data-voice-reply')).toBe(true)
    rerender(<Harness active pending speaking />)
    expect(status()?.hasAttribute('data-voice-reply')).toBe(true)
    expect(container.querySelector('[data-role="assistant"]')).toBeNull()
    expect(container.querySelector('[data-slot="aui_assistant-message-root"]')).toBeNull()
    rerender(<Harness pending />)
    expect(status()?.hasAttribute('data-voice-reply')).toBe(false)
    expect(status()?.querySelector('[data-slot="aui_assistant-avatar"]')).toBeNull()
  })
  it('shows only a transient pending status, no assistant avatar or normal turn', () => {
    const { container } = render(<Harness pending />)
    expect(container.querySelector('[data-slot="native-voice-speaking"]')).not.toBeNull()
    expect(container.querySelector('[data-slot="aui_assistant-avatar"]')).toBeNull()
    expect(container.querySelector('[data-role="assistant"]')).toBeNull()
  })
})
