import { useStore } from '@nanostores/react'
import { useState } from 'react'

import {
  DropdownMenuLabel, DropdownMenuRadioGroup, DropdownMenuRadioItem, dropdownMenuRow, DropdownMenuSeparator,
  DropdownMenuSub, DropdownMenuSubContent, DropdownMenuSubTrigger
} from '@/components/ui/dropdown-menu'
import { useI18n } from '@/i18n'
import { nativeCopy } from '@/i18n/native-voice'
import { triggerHaptic } from '@/lib/haptics'
import { voicePreference } from '@/lib/native-duplex-contract'
import {
  $savingVoiceChoice, $voiceLiveStatus, selectedVoiceChatMode, setNativeVoicePreference, setVoiceChatMode, setVoiceInputMode
} from '@/store/voice-live'

/** The microphone action, engine and speech language are independent profile choices. */
export function VoiceEngineRows({ disabled, local = false }: { disabled: boolean; local?: boolean }) {
  const { t, locale } = useI18n()
  const c = t.composer
  const copy = nativeCopy(locale)
  const status = useStore($voiceLiveStatus)
  const [failed, setFailed] = useState(false)
  const saving = useStore($savingVoiceChoice)

  if (!status) { return null }
  const mode = selectedVoiceChatMode(status)
  const preference = status.preference ?? 'follow-ui'

  const blocked = disabled || saving

  const save = (change: Promise<unknown>) => {
    triggerHaptic('open')
    setFailed(false)
    void change.then(result => setFailed(!result), () => setFailed(true))
  }

  return (
    <>
      <DropdownMenuRadioGroup
        aria-label={c.voiceControls}
        onValueChange={value => {
          if (value !== status.inputMode && (value === 'dictation' || value === 'conversation')) {
            save(setVoiceInputMode(value))
          }
        }}
        value={status.inputMode}
      >
        <DropdownMenuRadioItem className={dropdownMenuRow} disabled={blocked} onSelect={event => event.preventDefault()} value="dictation">
          {c.voiceDictation}
        </DropdownMenuRadioItem>
        <DropdownMenuRadioItem className={dropdownMenuRow} disabled={blocked} onSelect={event => event.preventDefault()} value="conversation">
          {t.settings.subpages.voiceConversation}
        </DropdownMenuRadioItem>
      </DropdownMenuRadioGroup>
      <DropdownMenuSeparator />
      <DropdownMenuLabel>{c.voiceEngine}</DropdownMenuLabel>
      <DropdownMenuRadioGroup
        onValueChange={value => {
          if (value === 'chained' || value === 'gpt-live' || (local && value === 'local-duplex')) {
            save(setVoiceChatMode(value))
          }
        }}
        value={mode}
      >
        {(local || mode === 'local-duplex') && (
          <DropdownMenuRadioItem className={dropdownMenuRow} disabled={blocked || !local} value="local-duplex">
            {copy.engine}
          </DropdownMenuRadioItem>
        )}
        <DropdownMenuRadioItem className={dropdownMenuRow} disabled={blocked} value="chained">
          {c.voiceEngineChained}
        </DropdownMenuRadioItem>
        <DropdownMenuRadioItem className={dropdownMenuRow} disabled={blocked || !status.available} value="gpt-live">
          <span className="flex min-w-0 flex-col">
            <span>{c.voiceEngineLive}</span>
            {!status.available && mode !== 'local-duplex' && (
              <span className="text-muted-foreground truncate text-xs">
                {status.reason ?? c.voiceEngineLiveNeedsKey}
              </span>
            )}
          </span>
        </DropdownMenuRadioItem>
      </DropdownMenuRadioGroup>
      {mode === 'local-duplex' && local && (
        <DropdownMenuSub>
          <DropdownMenuSubTrigger className={dropdownMenuRow} disabled={blocked}>
            {copy.language}
            <span className="text-muted-foreground ms-auto ps-3 text-xs">
              {preference === 'follow-ui' ? copy.follow : copy[preference]}
            </span>
          </DropdownMenuSubTrigger>
          <DropdownMenuSubContent>
            <DropdownMenuRadioGroup
              onValueChange={value => { if (voicePreference(value)) { save(setNativeVoicePreference(value)) } }}
              value={preference}
            >
              {(['follow-ui', 'zh', 'en'] as const).map(value => (
                <DropdownMenuRadioItem className={dropdownMenuRow} disabled={blocked} key={value} value={value}>
                  {value === 'follow-ui' ? copy.follow : copy[value]}
                </DropdownMenuRadioItem>
              ))}
            </DropdownMenuRadioGroup>
          </DropdownMenuSubContent>
        </DropdownMenuSub>
      )}
      {failed && <DropdownMenuLabel role="status">{c.voiceEngineChangeFailed}</DropdownMenuLabel>}
    </>
  )
}
