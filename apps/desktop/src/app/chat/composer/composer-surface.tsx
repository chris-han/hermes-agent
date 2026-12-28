import { type ComponentPropsWithRef, type ReactNode, useLayoutEffect, useRef, useState } from 'react'

import { composerInputBacking } from '@/components/chat/composer-dock'
import { useI18n } from '@/i18n'
import { cn } from '@/lib/utils'

import { composerPlainText } from './rich-editor'
import type { VoiceActivityState } from './types'
import { VoiceActivity } from './voice-activity'

export const COMPOSER_ROOT_RADIUS = 'rounded-(--dt-radius-control)'
export const COMPOSER_INPUT = 'min-h-[1.625rem] min-h-(--composer-input-min-height) max-h-[min(var(--composer-input-max-height),35dvh)] cursor-text overflow-y-auto whitespace-pre-wrap break-words [overflow-wrap:anywhere] bg-transparent pb-1 pr-1 pt-1 leading-normal text-foreground outline-none disabled:cursor-not-allowed'
export const COMPOSER_SURFACE_BODY = 'relative z-1 flex min-h-0 w-full flex-col gap-(--composer-row-gap) overflow-hidden rounded-[inherit] px-(--composer-surface-pad-x) py-(--composer-surface-pad-y)'

export function ComposerSurface({ className, children, ...props }: ComponentPropsWithRef<'div'>) {
  return (
    <div
      className={cn(
        // A zero-minimum track prevents a narrow pane from clipping its actions.
        'group/composer-surface relative z-4 isolate grid grid-cols-[minmax(0,1fr)] grid-rows-[auto_1fr] overflow-hidden rounded-[inherit] border border-[color-mix(in_srgb,var(--dt-composer-ring)_calc(18%*var(--composer-ring-strength)),var(--dt-input))]',
        className
      )}
      data-slot="composer-surface"
      {...props}
    >
      <div aria-hidden className={composerInputBacking} />
      {children}
    </div>
  )
}

// Full Chat and the contextual Chat tab share one entry. Only the editor
// binding and available actions come from the conversation owner.
export function AdaptiveComposer({ approval, input, controls, leading, hintId, voice, hasText }: {
  approval?: ReactNode
  input: ReactNode
  controls: ReactNode
  leading: ReactNode
  hintId: string
  voice: VoiceActivityState
  hasText: boolean
}) {
  const { t } = useI18n()
  // Native duplex owns the existing floating activity dock, never the editor.
  const active = !voice.native && voice.status !== 'idle'
  // Chat restores focus on mount and after dictation. Only a direct pointer
  // interaction with the prompt should turn on the writing guide.
  const [showGuide, setShowGuide] = useState(false)
  const measureRef = useRef<HTMLSpanElement>(null)

  // Measure the original inline column even while the editor spans the row.
  // This keeps soft wraps stable and leaves the live editor and selection alone.
  useLayoutEffect(() => {
    const measure = measureRef.current
    const row = measure?.parentElement
    const field = row?.querySelector<HTMLElement>('[data-slot="composer-rich-input"], [data-slot="composer-prompt"] textarea')

    if (!measure || !row || !field || typeof ResizeObserver === 'undefined') {return}

    const sync = () => {
      const text = field instanceof HTMLTextAreaElement ? field.value : composerPlainText(field)
      measure.textContent = text.slice(0, 1024) + '\u200b'
    }

    const resize = new ResizeObserver(([entry]) => {
      row.toggleAttribute('data-multiline', entry.contentRect.height > 20 || entry.contentRect.width < 128)
    })

    const mutations = new MutationObserver(sync)
    mutations.observe(field, { childList: true, subtree: true, characterData: true })
    field.addEventListener('input', sync)
    sync()
    resize.observe(measure)

    return () => {
      field.removeEventListener('input', sync)
      mutations.disconnect()
      resize.disconnect()
    }
  }, [])

  return (
    <div className="min-w-0 w-full [container:prompt-entry/inline-size]">
      {active && hasText && <VoiceActivity state={voice} />}
      <div data-slot="composer-entry">
        <span aria-hidden="true" data-slot="composer-measure" ref={measureRef} />
        <div className="flex min-w-0 items-center gap-(--composer-control-gap) [grid-area:menu]">
          {leading}
        </div>
        <div
          className="relative min-w-0 [grid-area:input]"
          data-slot="composer-prompt"
          data-writing-guide={showGuide && !active ? '' : undefined}
          onBlurCapture={() => setShowGuide(false)}
          onPointerDownCapture={event => {
            if (event.button === 0) {setShowGuide(true)}
          }}
        >
          {active && !hasText && (
            <div className="pointer-events-none absolute inset-0 grid items-center">
              <VoiceActivity state={voice} />
            </div>
          )}
          <div className={cn(active && !hasText && 'opacity-0')}>{input}</div>
        </div>
        <div className="flex min-w-0 items-center justify-end gap-(--composer-control-gap) [grid-area:controls]" data-slot="composer-actions">
          <span className="sr-only left-0" data-slot="composer-newline-hint" id={hintId}>
            {t.composer.hotkeyDescs['composer.newlineHint'] || 'Shift+Enter for a new line'}
          </span>
          {approval}
          {controls}
        </div>
      </div>
    </div>
  )
}
