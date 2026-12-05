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

/** Outline and directional fill share one vector coordinate system. */
export function LaneToggleIcon({ open, side }: { open: boolean; side: 'left' | 'right' }) {
  const divider = side === 'left' ? 5.25 : 10.75

  return (
    <svg
      aria-hidden="true"
      className="size-[14px] shrink-0"
      data-asimov-lane-indicator={side}
      data-open={open}
      fill="none"
      focusable="false"
      viewBox="0 0 16 16"
    >
      <rect
        className="transition-opacity duration-[220ms] motion-reduce:transition-none [transition-timing-function:cubic-bezier(0.22,1,0.36,1)]"
        data-asimov-lane-fill={side}
        data-open={open}
        fill="var(--theme-primary)"
        height={10}
        opacity={open ? 1 : 0}
        width={3.75}
        x={side === 'left' ? 1.5 : divider}
        y={3}
      />
      <rect height={11} rx={0.5} stroke="currentColor" width={14} x={1} y={2.5} />
      <path d={`M${divider} 2.5V13.5`} stroke="currentColor" />
    </svg>
  )
}
