import { motion, useReducedMotion } from 'motion/react'
import { useId } from 'react'

import type { IconComponent } from '@/lib/icons'
import { cn } from '@/lib/utils'

export interface SegmentedControlOption<T extends string> {
  id: T
  label: string
  icon?: IconComponent
}

interface SegmentedControlProps<T extends string> {
  options: readonly SegmentedControlOption<T>[]
  value: T
  onChange: (id: T) => void
  className?: string
  /** Dims the whole track and blocks selection (e.g. gated behind a prerequisite). */
  disabled?: boolean
  animated?: boolean
  variant?: 'asimov-rail'
}

/**
 * Grouped one-row toggle used for small mutually-exclusive choices
 * (color mode, tool-call display, usage period, etc.). Flat by design —
 * no per-option borders, just a tinted track with a raised active pill.
 */
export function SegmentedControl<T extends string>({
  animated = false,
  className,
  disabled = false,
  onChange,
  options,
  value,
  variant
}: SegmentedControlProps<T>) {
  const indicatorId = useId()
  const rail = variant === 'asimov-rail'
  const reducedMotion = useReducedMotion()

  return (
    <div
      className={cn(
        'inline-grid w-fit auto-cols-fr grid-flow-col gap-0.5 rounded-[5px] bg-(--ui-bg-tertiary) p-0.5',
        rail &&
          'h-[22px] rounded-(--dt-radius-control) border border-(--ui-stroke-secondary) bg-(--ui-control-active-background) p-[2px]',
        disabled && 'opacity-50',
        className
      )}
      data-slot="segmented-control"
    >
      {options.map(({ id, label, icon: Icon }) => {
        const active = value === id

        return (
          <button
            aria-pressed={active}
            className={cn(
              'relative isolate flex min-w-0 items-center justify-center gap-1 rounded-[3px] px-2.5 py-0.5 text-[0.6875rem] font-medium whitespace-nowrap transition-colors disabled:cursor-default',
              active
                ? animated
                  ? rail
                    ? 'text-foreground'
                    : 'text-primary-foreground'
                  : 'bg-background text-foreground shadow-sm'
                : 'text-muted-foreground hover:text-foreground',
              rail &&
                'rounded-(--dt-radius-inset) px-2 py-0 font-mono text-[10px] focus-visible:outline-2 focus-visible:outline-(--ui-focus-ring)'
            )}
            disabled={disabled}
            key={id}
            onClick={() => onChange(id)}
            type="button"
          >
            {animated && active && (
              <motion.span
                aria-hidden
                className={cn('absolute inset-0 -z-10 rounded-[inherit]', rail ? 'bg-(--ui-bg-card)' : 'bg-primary')}
                data-slot="segmented-control-indicator"
                layoutId={`segmented-control-${indicatorId}`}
                transition={reducedMotion ? { duration: 0 } : { type: 'spring', stiffness: 500, damping: 35 }}
              />
            )}
            {Icon && <Icon className="size-3 shrink-0" />}
            {/* A squeezed track ellipsizes a label inside its own cell; it never
                wraps or paints across the neighbouring option. */}
            <span className="min-w-0 truncate">{label}</span>
          </button>
        )
      })}
    </div>
  )
}
