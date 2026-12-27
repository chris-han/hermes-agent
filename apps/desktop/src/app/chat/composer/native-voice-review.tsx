import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { nativeCopy } from '@/i18n/native-voice'
import type { NativeView } from '@/lib/local-voice-live'

/** A correction can only enter the editable draft. The socket never accepts
 * renderer-provided text or substitutes a suggestion for the recorded turn. */
export function NativeVoiceReview({ view, decide, insert }: {
  view?: NativeView
  decide: (accept: boolean) => void
  insert: (text: string) => void
}) {
  const { locale } = useI18n()

  if (!view?.active || (!view.review && !view.notice)) { return null }
  const copy = nativeCopy(locale)
  const proposal = view.review

  if (!proposal) {
    return <div className="text-muted-foreground px-1 text-xs" role="status">{view.notice && copy[view.notice]}</div>
  }

  return (
    <div className="flex min-w-0 flex-wrap items-center gap-1 px-1 text-xs">
      <div className="min-w-0 grow basis-48" role="status">
        <span className="text-muted-foreground">{copy.check}</span>
        <div className="max-h-24 overflow-auto break-words" dir="auto">{proposal.text}</div>
      </div>
      <div className="flex flex-wrap items-center gap-1">
        <Button onClick={() => decide(false)} size="sm" type="button" variant="ghost">{copy.discard}</Button>
        <Button
          onClick={() => {
            decide(false)
            insert(proposal.text)
          }}
          size="sm"
          type="button"
          variant="ghost"
        >
          {copy.edit}
        </Button>
        <Button onClick={() => decide(true)} size="sm" type="button">{copy.send}</Button>
      </div>
    </div>
  )
}
