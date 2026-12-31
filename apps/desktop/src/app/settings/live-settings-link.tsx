import { useContext, useLayoutEffect } from 'react'

import { Button } from '@/components/ui/button'
import { useSemanticControl } from '@/contrib/semantic-controls'
import { useI18n } from '@/i18n'
import type { HeardReply } from '@/lib/local-voice-live'

import { LiveSettingsContext } from './live-settings-context'
import { liveVoiceControl } from './live-settings-contract'

/** A normal user-operated shortcut to the current call's settings. The route
 * and destination belong to Settings, independently of how the link is used. */
export function LiveSettingsLink({ offer, end }: { offer?: HeardReply; end(): void }) {
  const navigation = useContext(LiveSettingsContext)
  const release = navigation?.release
  const { locale } = useI18n()
  const zh = locale.startsWith('zh')

  const open = () => { if (offer && navigation) { navigation.open(offer, end) } }

  const ref = useSemanticControl(offer && navigation ? {
    id: 'nav.liveVoice', value: 'chat', revision: offer.id,
    help: zh ? '打开语音设置，查看当前实时语音。不会更改音色或麦克风。'
      : 'Open Voice in Settings to check Live. Your voice and microphone settings stay unchanged.',
    terms: ['Live voice', 'Voice settings', '实时语音', '语音设置'],
    allowed: !navigation.active && !offer.signal.aborted,
    action: {
      id: 'open', run: open,
      effect: { id: liveVoiceControl, value: 'displayed', destination: navigation.destination }
    }
  } : undefined)

  useLayoutEffect(() => () => release?.(end), [end, release])

  if (!offer || !navigation || navigation.active) { return null }

  return (
    <Button onClick={open} ref={ref} size="sm" type="button" variant="ghost">
      {zh ? '语音设置 · Live' : 'Voice settings · Live'}
    </Button>
  )
}
