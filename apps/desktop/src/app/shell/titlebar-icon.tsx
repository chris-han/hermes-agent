import { Codicon } from '@/components/ui/codicon'
import { cn } from '@/lib/utils'

import { titlebarIconSizeCss } from './titlebar'

/** Titlebar-cluster glyph — 13.9px inline (see titlebarIconSizeCss). */
export function TitlebarIcon({
  className,
  name,
  size = titlebarIconSizeCss(),
  spinning
}: {
  className?: string
  name: string
  size?: number | string
  spinning?: boolean
}) {
  return <Codicon className={cn('leading-none', className)} name={name} size={size} spinning={spinning} />
}

/** Directional open-state fill, clipped inside the existing neutral lane glyph. */
export function LaneToggleIcon({ open, side }: { open: boolean; side: 'left' | 'right' }) {
  return (
    <span
      className="relative inline-flex size-[14px] items-center justify-center"
      data-asimov-lane-indicator={side}
      data-open={open}
    >
      <span
        aria-hidden="true"
        className={cn(
          'pointer-events-none absolute top-[4px] h-[6px] w-[3px] rounded-[0.5px] bg-[var(--theme-primary)] transition-opacity duration-[220ms] motion-reduce:transition-none [transition-timing-function:cubic-bezier(0.22,1,0.36,1)]',
          side === 'left' ? 'left-[3px]' : 'right-[3px]'
        )}
        data-asimov-lane-fill={side}
        data-open={open}
        style={{ opacity: open ? 1 : 0 }}
      />
      <TitlebarIcon
        className="relative z-[1]"
        name={side === 'left' ? 'layout-sidebar-left' : 'layout-sidebar-right'}
      />
    </span>
  )
}
