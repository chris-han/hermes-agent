import { cn } from '@hermes/plugin-sdk'
import type { ComponentPropsWithoutRef, DragEvent, ReactNode } from 'react'

export function startKanbanCardDrag(event: DragEvent<HTMLElement>, id: string) {
  event.dataTransfer.setData('text/plain', id)
  event.dataTransfer.effectAllowed = 'move'
  event.dataTransfer.setDragImage(event.currentTarget, event.nativeEvent.offsetX, event.nativeEvent.offsetY)
}

export function kanbanCardClass(selected: boolean, ...classes: (string | false)[]) {
  return cn(
    'group relative flex flex-col gap-2 rounded-md border border-(--ui-stroke-tertiary) border-l-2 bg-(--ui-bg-elevated) p-2.5',
    'transition-colors hover:bg-primary/[0.06]',
    selected && 'border-(--dt-composer-ring) bg-[color-mix(in_srgb,var(--dt-composer-ring)_7%,transparent)]',
    ...classes
  )
}

export function KanbanCardContent({ title, summary }: { title: string; summary?: string | null }) {
  return (
    <>
      <span className="line-clamp-2 text-[0.8125rem] font-medium leading-snug text-foreground">{title}</span>
      {summary && (
        <span className="line-clamp-2 text-[0.6875rem] leading-snug text-(--ui-text-tertiary)">{summary}</span>
      )}
    </>
  )
}

type ColumnProps = ComponentPropsWithoutRef<'section'> & {
  label: string
  count: number
  tone?: string
  heading?: ReactNode
  action?: ReactNode
}

export function KanbanColumnSurface({
  label,
  count,
  tone,
  heading,
  action,
  className,
  children,
  ...props
}: ColumnProps) {
  return (
    <section
      aria-label={label}
      {...props}
      className={cn('group/col flex h-full w-64 shrink-0 flex-col rounded-lg p-2 transition-colors', className)}
    >
      <header className="mb-1.5 flex h-5 items-center gap-1.5 px-1">
        {tone && <span className="size-1.5 rounded-full" style={{ backgroundColor: tone }} />}
        <h2 className="text-[0.6875rem] font-medium uppercase tracking-wide text-(--ui-text-tertiary)">
          {heading ?? label}
        </h2>
        <span className="text-[0.625rem] tabular-nums text-(--ui-text-quaternary)">{count}</span>
        {action}
      </header>
      <div className="relative flex min-h-0 flex-1 flex-col gap-2 overflow-y-auto">{children}</div>
    </section>
  )
}

export function KanbanCollapsedLane({
  label,
  count,
  tone,
  className,
  ...props
}: ComponentPropsWithoutRef<'button'> & {
  label: string
  count: number
  tone?: string
}) {
  return (
    <button
      {...props}
      className={cn(
        'flex h-full w-8 shrink-0 flex-col items-center gap-1.5 rounded-lg p-2 transition-colors hover:bg-(--ui-bg-quinary)',
        className
      )}
      type="button"
    >
      <span className="grid h-5 shrink-0 place-items-center">
        {tone && <span className="size-1.5 rounded-full" style={{ backgroundColor: tone }} />}
      </span>
      <span className="text-[0.6875rem] font-medium uppercase tracking-wide text-(--ui-text-tertiary) [writing-mode:vertical-rl]">
        {label}
      </span>
      {count > 0 && <span className="text-[0.625rem] tabular-nums text-(--ui-text-quaternary)">{count}</span>}
    </button>
  )
}
