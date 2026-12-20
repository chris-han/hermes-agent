import { useEffect, useId, useRef } from 'react'

import { COMPOSER_INPUT, COMPOSER_ROOT_RADIUS, COMPOSER_SURFACE_BODY, ComposerEntryRow, ComposerSurface } from '@/app/chat/composer/composer-surface'
import { PRIMARY_ICON_BTN } from '@/app/chat/composer/control-classes'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import { Popover, PopoverContent, PopoverTrigger } from '@/components/ui/popover'
import { cn } from '@/lib/utils'

export type OperationsPreviewChatComposerProps = {
  value: string
  onChange: (value: string) => void
  onSend: (value: string) => void
  inputLabel: string
  placeholder: string
  voiceLabel: string
  voiceUnavailable: string
}

// This rehearsal reuses the native Composer surface but has no live Chat or
// Voice session. The configuration slot explains that boundary, without a mic
// permission prompt, changing profile settings, or simulated engine toggles.
export function OperationsPreviewChatComposer({
  inputLabel, onChange, onSend, placeholder, value, voiceLabel, voiceUnavailable
}: OperationsPreviewChatComposerProps) {
  const input = useRef<HTMLTextAreaElement>(null)
  const voiceDescription = useId()

  useEffect(() => {
    input.current?.focus({ preventScroll: true })
  }, [])

  return (
    <div
      className="min-w-0 shrink-0 p-(--asimov-panel-pad)"
      data-slot="operations-task-composer"
    >
      <div className={cn('w-full [--composer-fill:var(--dt-card)]', COMPOSER_ROOT_RADIUS)}>
        <ComposerSurface>
          <div className={cn(COMPOSER_SURFACE_BODY, 'overflow-visible')}>
            <ComposerEntryRow
              controls={(
                <Popover>
                  <PopoverTrigger asChild>
                    <Button aria-label={voiceLabel} className={PRIMARY_ICON_BTN} title={voiceLabel} type="button" variant="ghost">
                      <Codicon name="mic" size="0.875rem" />
                    </Button>
                  </PopoverTrigger>
                  <PopoverContent align="end" aria-describedby={voiceDescription} aria-label={voiceLabel} className="max-w-60" variant="menu">
                    <p className="px-2 py-1 text-xs font-medium">{voiceLabel}</p>
                    <p className="px-2 py-1 text-xs text-muted-foreground" id={voiceDescription}>{voiceUnavailable}</p>
                  </PopoverContent>
                </Popover>
              )}
              input={(
                <textarea
                  aria-keyshortcuts="Enter"
                  aria-label={inputLabel}
                  className={cn(COMPOSER_INPUT, 'block w-full resize-none rounded-md [field-sizing:content] placeholder:text-(--ui-text-tertiary) focus-visible:bg-(--dt-muted)')}
                  enterKeyHint="send"
                  onChange={event => onChange(event.currentTarget.value)}
                  onKeyDown={event => {
                    if (event.key !== 'Enter' || event.shiftKey || event.nativeEvent.isComposing || event.keyCode === 229) {return}

                    event.preventDefault()

                    if (event.metaKey || event.ctrlKey || event.altKey || event.repeat) {return}

                    // Match main Chat's live-editor read; do not submit a draft
                    // one render behind a newly committed composition.
                    const message = event.currentTarget.value.trim()

                    if (message) {onSend(message)}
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
    </div>
  )
}
