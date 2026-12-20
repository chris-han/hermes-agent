import { useEffect, useRef } from 'react'

import { COMPOSER_INPUT, COMPOSER_ROOT_RADIUS, COMPOSER_SURFACE_BODY, ComposerEntryRow, ComposerSurface } from '@/app/chat/composer/composer-surface'
import { PRIMARY_ICON_BTN } from '@/app/chat/composer/control-classes'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { cn } from '@/lib/utils'

export type OperationsPreviewChatComposerProps = {
  value: string
  onChange: (value: string) => void
  onSend: () => void
  inputLabel: string
  placeholder: string
  sendLabel: string
}

// Uses the native Composer presentation without mounting its session owner.
// Task rehearsal has no attachment, voice, provider, or live-send capability.
export function OperationsPreviewChatComposer({
  inputLabel, onChange, onSend, placeholder, sendLabel, value
}: OperationsPreviewChatComposerProps) {
  const input = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    input.current?.focus({ preventScroll: true })
  }, [])

  return (
    <form
      className="min-w-0 shrink-0 p-(--asimov-panel-pad)"
      data-slot="operations-task-composer"
      onSubmit={event => {
        event.preventDefault()

        if (value.trim()) {onSend()}
      }}
    >
      <div className={cn('w-full [--composer-fill:var(--dt-card)]', COMPOSER_ROOT_RADIUS)}>
        <ComposerSurface>
          <div className={cn(COMPOSER_SURFACE_BODY, 'overflow-visible')}>
            <ComposerEntryRow
              controls={(
                <Button aria-label={sendLabel} className={PRIMARY_ICON_BTN} disabled={!value.trim()} type="submit">
                  <Codicon name="arrow-up" size="0.875rem" />
                </Button>
              )}
              input={(
                <textarea
                  aria-label={inputLabel}
                  className={cn(COMPOSER_INPUT, 'block w-full resize-none rounded-md [field-sizing:content] placeholder:text-(--ui-text-tertiary) focus-visible:bg-(--dt-muted)')}
                  onChange={event => onChange(event.currentTarget.value)}
                  onKeyDown={event => {
                    if (event.key !== 'Enter' || event.shiftKey || event.nativeEvent.isComposing || event.keyCode === 229) {return}
                    event.preventDefault()

                    if (value.trim()) {event.currentTarget.form?.requestSubmit()}
                  }}
                  placeholder={placeholder}
                  ref={input}
                  rows={1}
                  value={value}
                />
              )}
            />
          </div>
        </ComposerSurface>
      </div>
    </form>
  )
}
