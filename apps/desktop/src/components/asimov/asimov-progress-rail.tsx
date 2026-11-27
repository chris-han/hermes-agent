import type { HTMLAttributes } from 'react'

import { LedProgressBar } from './led-progress-bar'

export type AsimovProgressRailState = 'idle' | 'active' | 'complete'

export interface AsimovProgressRailProps extends Omit<HTMLAttributes<HTMLDivElement>, 'children'> {
  /** Normalized progress in the range 0..1. */
  value?: number
  /** Number of persistent LED segments. */
  segments?: number
  state?: AsimovProgressRailState
  label?: string
}

/** Persistent monochrome machine-progress telemetry for compact shell/status surfaces. */
export function AsimovProgressRail({
  value,
  segments = 24,
  state = 'idle',
  label = 'Progress',
  className,
  ...rest
}: AsimovProgressRailProps) {
  const normalizedValue = typeof value === 'number' ? Math.min(1, Math.max(0, value)) : 0
  const percent = Math.round(normalizedValue * 100)

  return (
    <div aria-label={label} className={className} data-slot="asimov-progress-rail" data-state={state} {...rest}>
      <LedProgressBar
        className="h-[10px]"
        label={label}
        totalSegments={segments}
        value={state === 'active' && value === undefined ? undefined : percent}
      />
    </div>
  )
}
