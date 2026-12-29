import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { nativeCopy } from '@/i18n/native-voice'
import type { NativeView } from '@/lib/local-voice-live'

/** A model control proposal can affect only the correlated task after confirmation. */
export function NativeVoiceReview({ view, decide }: {
  view?: NativeView
  decide: (accept: boolean) => void
}) {
  const { locale } = useI18n()

  if (!view?.active || (!view.review && !view.notice)) { return null }
  const copy = nativeCopy(locale)
  const proposal = view.review

  if (!proposal) {
    return <div className="text-muted-foreground px-1 text-xs" role="status">{view.notice && copy[view.notice]}</div>
  }

  const steer = proposal.action === 'steer'

  return (
    <div className="flex min-w-0 flex-wrap items-center gap-1 px-1 text-xs">
      <div className="min-w-0 grow basis-48" role="status">
        <span className="text-muted-foreground">{steer ? copy.checkSteer : copy.check}</span>
        <div className="max-h-24 overflow-auto break-words" dir="auto">{proposal.text}</div>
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
