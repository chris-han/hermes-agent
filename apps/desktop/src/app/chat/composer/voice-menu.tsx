import { useStore } from '@nanostores/react'

import { Button } from '@/components/ui/button'
import {
  DropdownMenu,
  DropdownMenuCheckboxItem,
  DropdownMenuContent,
  dropdownMenuRow,
  DropdownMenuSeparator,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { nativeModelLabel } from '@/i18n/native-voice'
import { triggerHaptic } from '@/lib/haptics'
import { AudioLines, Ear, EarOff, iconSize, Volume2, VolumeX } from '@/lib/icons'
import type { NativeView } from '@/lib/local-voice-live'
import { nativeVoiceProjection } from '@/lib/native-duplex-contract'
import { cn } from '@/lib/utils'
import { $wakeWord, toggleWakeWord } from '@/store/wake-word'

import { GHOST_ICON_BTN } from './control-classes'
import type { ChatBarState, VoiceStatus } from './types'
import { VoiceEngineRows } from './voice-engine-rows'

export interface VoiceMenuProps {
  autoSpeak: boolean
  local?: boolean
  native?: NativeView
  disabled: boolean
  state: ChatBarState
  voiceStatus: VoiceStatus
  onToggleAutoSpeak: () => void
}

/** Settings select the primary microphone action. Only that button starts capture. */
export function VoiceMenu({
  autoSpeak,
  disabled,
  local,
  native,
  state,
  voiceStatus,
  onToggleAutoSpeak
}: VoiceMenuProps) {
  const { locale, t } = useI18n()
  const c = t.composer
  const wake = useStore($wakeWord)

  const phrase = wake.phrase || 'hey hermes'
  const dictating = state.voice.active || voiceStatus !== 'idle'
  const wakeListening = wake.listening
  const speakingReplies = !native && autoSpeak
  const connected = nativeVoiceProjection(native).modelAvailable

  const wakeLabel = wakeListening ? c.wakeWordListening(phrase) : c.wakeWordOff(phrase)
  const triggerLabel = native ? nativeModelLabel(locale, native) : wakeListening ? wakeLabel : c.voiceControls
  const waveform = connected ? 'text-white' : 'text-(--ui-text-tertiary)'

  return (
    <DropdownMenu>
      <Tip label={!native && wake.notice && !dictating ? `${triggerLabel} — ${wake.notice}` : triggerLabel} placement="control">
        <DropdownMenuTrigger asChild>
          <Button
            aria-label={triggerLabel}
            className={cn(
              GHOST_ICON_BTN, 'p-0',
              connected && 'bg-foreground hover:bg-foreground/90 dark:bg-transparent dark:hover:bg-(--chrome-action-hover)'
            )}
            size="icon"
            type="button"
            variant="ghost"
          >
            <AudioLines className={cn(iconSize.sm, waveform)} data-slot="voice-settings-waveform" />
          </Button>
        </DropdownMenuTrigger>
      </Tip>
      <DropdownMenuContent align="end" className="min-w-52">
        <VoiceEngineRows disabled={disabled || dictating} local={local} />
        <DropdownMenuSeparator />
        <DropdownMenuCheckboxItem
          checked={speakingReplies}
          className={dropdownMenuRow}
          disabled={disabled || Boolean(native)}
          onSelect={event => {
            event.preventDefault()
            triggerHaptic(autoSpeak ? 'close' : 'open')
            onToggleAutoSpeak()
          }}
        >
          {speakingReplies ? <Volume2 className={iconSize.sm} /> : <VolumeX className={iconSize.sm} />}
          {speakingReplies ? c.stopSpeakingReplies : c.speakReplies}
        </DropdownMenuCheckboxItem>
        <DropdownMenuCheckboxItem
          checked={wakeListening}
          className={dropdownMenuRow}
          disabled={disabled || wake.pending || Boolean(native && !wakeListening)}
          onSelect={event => {
            event.preventDefault()
            triggerHaptic(wakeListening ? 'close' : 'open')
            void toggleWakeWord()
          }}
        >
          {wakeListening ? <Ear className={iconSize.sm} /> : <EarOff className={iconSize.sm} />}
          {wakeLabel}
        </DropdownMenuCheckboxItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
