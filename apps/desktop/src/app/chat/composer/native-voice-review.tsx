import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { nativeCopy } from '@/i18n/native-voice'
import type { NativeView } from '@/lib/local-voice-live'

import type { useComposerVoice } from './hooks/use-composer-voice'
import { LiveSettingsGuide } from './live-settings-guide'

export function NativeVoiceActions({ native, main }: { native: ReturnType<typeof useComposerVoice>['native']; main: boolean }) {
  const { view } = native

  if (!view?.active) { return null }

  return <>
    {main && <LiveSettingsGuide end={native.end} offer={view.review || view.controlHint ? undefined : view.guide} />}
    <NativeVoiceReview decide={native.review} view={view} />
  </>
}

/** A model control proposal can affect only the correlated task after confirmation. */
export function NativeVoiceReview({ view, decide }: {
  view?: NativeView
  decide: (accept: boolean | 'review') => void
}) {
  const { locale } = useI18n()

  if (!view?.active || (!view.review && !view.notice && !view.controlHint)) { return null }
  const copy = nativeCopy(locale)
  const proposal = view.review

  if (!proposal && view.controlHint) {
    return (
      <div className="flex min-w-0 flex-wrap items-center gap-1 px-1 text-xs">
        <div className="text-muted-foreground min-w-0 grow basis-48" role="status">
          {view.notice === 'taskInChat' && <div>{copy.taskInChat}</div>}
          {copy.controlHint}
        </div>
        <Button disabled={view.controlHint.requested} onClick={() => decide('review')} size="sm" type="button" variant="ghost">
          {copy.reviewCancel}
        </Button>
      </div>
    )
  }

  if (!proposal) {
    return <div className="text-muted-foreground px-1 text-xs" role="status">{view.notice && copy[view.notice]}</div>
  }

  const steer = proposal.action === 'steer'

  return (
    <div className="flex min-w-0 flex-wrap items-center gap-1 px-1 text-xs">
      <div className="min-w-0 grow basis-48" role="status">
        <span className="text-muted-foreground">{steer ? copy.checkSteer : copy.check}</span>
        {proposal.text && <div className="max-h-24 overflow-auto break-words" dir="auto">{proposal.text}</div>}
      </div>
      <div className="flex flex-wrap items-center gap-1">
        <Button onClick={() => decide(false)} size="sm" type="button" variant="ghost">
          {steer ? copy.skipSteer : copy.keepTask}
        </Button>
        <Button onClick={() => decide(true)} size="sm" type="button">
          {steer ? copy.sendSteer : copy.stopTask}
        </Button>
      </div>
    </div>
  )
}
