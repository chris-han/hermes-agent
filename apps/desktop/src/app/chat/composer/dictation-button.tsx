import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { iconSize, Loader2 } from '@/lib/icons'
import { cn } from '@/lib/utils'

import { PRIMARY_ICON_BTN } from './control-classes'
import type { VoiceStatus } from './types'

export function DictationButton({ disabled, onDictate, voiceStatus }: {
  disabled: boolean
  onDictate?: () => void
  voiceStatus: VoiceStatus
}) {
  const { t } = useI18n()
  const c = t.composer
  const recording = voiceStatus === 'recording'
  const transcribing = voiceStatus === 'transcribing'
  const micLabel = recording ? c.stopDictation : transcribing ? c.transcribingDictation : c.voiceDictation

  return (
    <Tip label={micLabel} placement="control">
      <Button
        aria-label={micLabel}
        className={PRIMARY_ICON_BTN}
        data-shape="round"
        data-tour="chat-composer-send"
        disabled={!recording && (disabled || transcribing)}
        onClick={onDictate}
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
    </Tip>
  )
}
