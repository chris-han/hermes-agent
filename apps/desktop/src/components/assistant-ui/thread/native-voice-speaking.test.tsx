import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { ComposerActivityAnchor, ComposerActivityProvider } from '@/components/chat/composer-activity'

import { stubThreadEnvironment } from '../test-utils'

import { NativeVoiceSpeaking } from './native-voice-speaking'

stubThreadEnvironment()
afterEach(cleanup)
function Harness({ speaking=false, preparing=false, active=false, pending=false, enabled=true }: {
  speaking?: boolean; preparing?: boolean; active?: boolean; pending?: boolean; enabled?: boolean
}) {
  return <ComposerActivityProvider>
    <ComposerActivityAnchor nativeAssistantPreparing={preparing} nativeAssistantSpeaking={speaking} nativeTranscriptPending={pending} voiceActive={active} />
    <NativeVoiceSpeaking enabled={enabled} />
  </ComposerActivityProvider>
}
describe('native Canvas live identity', () => {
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
