import type { ComponentPropsWithRef, ReactNode } from 'react'

import { composerInputBacking } from '@/components/chat/composer-dock'
import { cn } from '@/lib/utils'

export const COMPOSER_ROOT_RADIUS = 'rounded-2xl'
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

export function ComposerEntryRow({ input, controls, leading, stacked = false, sidebar = false }: {
  input: ReactNode
  controls: ReactNode
  leading?: ReactNode
  stacked?: boolean
  sidebar?: boolean
}) {
  return (
    <div
      className={cn(
        'grid w-full',
        sidebar ? 'asimov-composer-entry' : !leading
          ? 'grid-cols-[minmax(0,1fr)_auto] items-end gap-(--composer-control-gap) [grid-template-areas:"input_controls"]'
          : stacked
            ? 'grid-cols-[auto_1fr] gap-(--composer-row-gap) [grid-template-areas:"input_input"_"menu_controls"]'
            : 'grid-cols-[auto_1fr_auto] items-end gap-(--composer-control-gap) [grid-template-areas:"menu_input_controls"]'
      )}
      data-slot="composer-entry"
    >
      {leading && (
        <div className={sidebar ? 'asimov-composer-attach' : 'flex translate-y-[3px] items-start gap-(--composer-control-gap) self-start [grid-area:menu]'}>
          {leading}
        </div>
      )}
      <div className="min-w-0 [grid-area:input]">{input}</div>
      <div className={sidebar ? 'asimov-prompt-actions min-w-0 [grid-area:actions]' : 'flex min-w-0 items-center justify-end gap-(--composer-control-gap) [grid-area:controls]'}>
        {controls}
      </div>
    </div>
  )
}
