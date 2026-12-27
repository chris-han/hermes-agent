import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { iconSize, Loader2 } from '@/lib/icons'
import { cn } from '@/lib/utils'

import { PRIMARY_ICON_BTN } from './control-classes'
import type { VoiceStatus } from './types'

/** Stop and transcription keep priority over the idle microphone preference. */
export function MicrophoneButton({ disabled, onPress, conversation, voiceStatus, unavailableReason }: {
  disabled: boolean
  onPress?: () => void
  conversation: boolean
  voiceStatus: VoiceStatus
  unavailableReason?: string
}) {
  const { t } = useI18n()
  const c = t.composer
  const recording = voiceStatus === 'recording'
  const transcribing = voiceStatus === 'transcribing'

  const micLabel = recording ? c.stopDictation : transcribing ? c.transcribingDictation
    : conversation ? c.startVoice : c.voiceDictation

  const blocked = !recording && (disabled || transcribing)
  const label = blocked && unavailableReason ? `${micLabel} — ${unavailableReason}` : micLabel

  const button = (
      <Button
        aria-label={label}
        className={PRIMARY_ICON_BTN}
        data-shape="round"
        data-tour="chat-composer-send"
        disabled={blocked}
        onClick={onPress}
        type="button"
      >
        {recording ? (
          <span className="block size-2.5 rounded-[0.1875rem] bg-current" />
        ) : transcribing ? (
          <Loader2 className={cn('motion-safe:animate-spin', iconSize.sm)} />
        ) : (
          <Codicon name="mic" size="1rem" />
        )}
      </Button>
  )

  return (
    <Tip label={label} placement="control">
      {blocked && unavailableReason
        ? <span aria-label={label} className="inline-flex shrink-0" tabIndex={0}>{button}</span>
        : button}
    </Tip>
  )
}
