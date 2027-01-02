import './asimov-allocated-rail.css'

import { MagnifyingGlass } from '@phosphor-icons/react'
import { type CSSProperties, type KeyboardEvent, type ReactNode, type Ref, useId, useLayoutEffect, useRef, useState } from 'react'

type RailOption<Value extends string> = { value: Value; label: string; accessibleLabel?: string; disabled?: boolean }

/** One persistent indicator: allocate equal hit cells, move by cell index, never by label width. */
export function AsimovRailIndicator({ count, selected }: { count: number; selected: number }) {
  if (count < 2 || selected < 0 || selected >= count) {return null}

  const style = {
    '--rail-tab-width': `${100 / count}%`,
    '--rail-tab-offset': `${100 * selected}%`,
  } as CSSProperties

  return <span aria-hidden="true" data-slot="tab-indicator" style={style} />
}

/** The intrinsic visual slot extends to its neighboring label-gap midpoints.
 * The outer two boundaries use the adjacent half-gap, clipped to the rail. */
export function intrinsicRailGeometry(rail: HTMLElement, selected: number) {
  const cells = Array.from(rail.querySelectorAll<HTMLElement>('[data-asimov-rail-cell]'))
  const label = cells[selected]?.querySelector<HTMLElement>('[data-slot="line-tab-label"]')

  if (!label) {return null}

  const bounds = rail.getBoundingClientRect()

  const labels = cells.flatMap(cell => {
    const element = cell.querySelector<HTMLElement>('[data-slot="line-tab-label"]')

    if (!element) {return []}
    const rect = element.getBoundingClientRect()

    return rect.width > 0 ? [{element, rect}] : []
  }).sort((a, b) => a.rect.left - b.rect.left)

  const index = labels.findIndex(item => item.element === label)
  const text = labels[index]?.rect

  if (!text || bounds.width <= 0) {return null}

  const previous = labels[index - 1]?.rect
  const next = labels[index + 1]?.rect

  const leadingHalf = previous ? Math.max(0, text.left - previous.right) / 2
    : next ? Math.max(0, next.left - text.right) / 2 : 0

  const trailingHalf = next ? Math.max(0, next.left - text.right) / 2
    : previous ? Math.max(0, text.left - previous.right) / 2 : 0

  const left = Math.max(bounds.left, text.left - leadingHalf)
  const right = Math.min(bounds.right, text.right + trailingHalf)

  return right > left ? { offset: left - bounds.left, width: right - left } : null
}

/** The same persistent Asimov underline, following both optical-slot offset
 * and width in the global navigation. Resize/locale retarget this same node. */
export function AsimovIntrinsicRailIndicator({ count, selected }: {
  count: number
  selected: number
}) {
  const indicator = useRef<HTMLSpanElement>(null)
  const [geometry, setGeometry] = useState<{ offset: number; width: number } | null>(null)

  useLayoutEffect(() => {
    const root = indicator.current?.parentElement

    if (!root || count < 2 || selected < 0 || selected >= count) {
      setGeometry(null)

      return
    }

    const measure = () => {
      const next = intrinsicRailGeometry(root, selected)
      setGeometry(previous => previous?.offset === next?.offset && previous?.width === next?.width
        ? previous : next)
    }

    measure()
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(measure)
    observer?.observe(root)

    for (const cell of root.querySelectorAll<HTMLElement>('[data-asimov-rail-cell], [data-slot="line-tab-label"]')) {
      observer?.observe(cell)
    }

    return () => observer?.disconnect()
  }, [count, selected])

  if (count < 2) {return null}

  const style = {
    '--rail-tab-width': `${geometry?.width ?? 0}px`,
    '--rail-tab-offset': `${geometry?.offset ?? 0}px`,
  } as CSSProperties

  return <span aria-hidden="true" data-indicator-positioned={geometry !== null} data-intrinsic-rail-indicator="" data-slot="tab-indicator"
    ref={indicator} style={style} />
}

/** Portable tab semantics with allocated equal interactive cells. */
export function AsimovRailTabs<Value extends string = string>({
  label, options, value, onValueChange, activationMode = 'automatic', className, panel,
}: {
  label: string
  options: readonly RailOption<Value>[]
  value: Value
  onValueChange: (value: Value) => void
  activationMode?: 'manual' | 'automatic'
  className?: string
  panel?: ReactNode
}) {
  const id = useId()
  const list = useRef<HTMLDivElement>(null)

  if (!options.length) {return null}
  const selected = options.findIndex(option => option.value === value)
  const firstEnabled = options.findIndex(option => !option.disabled)
  const focusIndex = selected >= 0 && !options[selected]?.disabled ? selected : firstEnabled

  function onKeyDown(event: KeyboardEvent<HTMLButtonElement>, index: number) {
    if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) {return}

    if (firstEnabled < 0) {return}

    const enabled = options.map((option, i) => option.disabled ? -1 : i).filter(i => i >= 0)
    const from = enabled.indexOf(index)
    const reverse = document.defaultView?.getComputedStyle(event.currentTarget).direction === 'rtl'
    const forward = (event.key === 'ArrowRight') !== reverse

    const next = event.key === 'Home' ? enabled[0] : event.key === 'End' ? enabled.at(-1)
      : enabled[(from + (forward ? 1 : -1) + enabled.length) % enabled.length]

    if (next === undefined) {return}
    const target = options[next]

    if (!target) {return}

    event.preventDefault()
    list.current?.querySelectorAll<HTMLButtonElement>('[role="tab"]')[next]?.focus({ preventScroll: true })

    if (activationMode === 'automatic' && target.value !== value) {onValueChange(target.value)}
  }

  return <div className={className}>
    <div aria-label={label} data-asimov-allocated-rail="" data-slot="asimov-rail-tablist" ref={list} role="tablist">
      {options.map((option, index) => (
        <button
          aria-controls={panel !== undefined ? `${id}-panel` : undefined}
          aria-label={option.accessibleLabel}
          aria-selected={index === selected}
          data-asimov-rail-cell=""
          disabled={option.disabled}
          id={`${id}-tab-${index}`}
          key={option.value}
          onClick={() => {if (option.value !== value) {onValueChange(option.value)}}}
          onKeyDown={event => onKeyDown(event, index)}
          role="tab"
          tabIndex={index === focusIndex ? 0 : -1}
          title={option.label}
          type="button"
        >
          <span data-slot="line-tab-label">{option.label}</span>
        </button>
      ))}
      <AsimovRailIndicator count={options.length} selected={selected} />
    </div>
    {panel !== undefined && <div aria-labelledby={selected >= 0 ? `${id}-tab-${selected}` : undefined}
      data-slot="asimov-rail-tabpanel" id={`${id}-panel`} role="tabpanel" tabIndex={0}>{panel}</div>}
  </div>
}

/** The host selects the dataset and actions; the rail geometry does not change owners. */
export function AsimovOperationsRail({ tabs, controlsRef, scope, children }: {
  tabs: ReactNode
  controlsRef: Ref<HTMLDivElement>
  scope?: string
  children?: ReactNode
}) {
  return <div data-slot="asimov-operations-rail">
    {tabs}
    <div data-slot="asimov-operations-rail-controls" ref={controlsRef} />
    {scope && <p data-slot="asimov-operations-rail-scope">{scope}</p>}
    {children && <div data-slot="asimov-operations-rail-actions">{children}</div>}
  </div>
}

export function AsimovRailSearchField({ label, placeholder = label, value, onValueChange }: {
  label: string
  placeholder?: string
  value: string
  onValueChange: (value: string) => void
}) {
  return <label data-slot="asimov-rail-search">
    <MagnifyingGlass aria-hidden="true" size={14} />
    <input aria-label={label} onChange={event => onValueChange(event.target.value)}
      placeholder={placeholder} type="search" value={value} />
  </label>
}

/** Operations objects only. Destinations and presentations live in the center footer. */
export function OperationsObjectTabs({ organization, zh, onChange, available = true, resources = false, onResources }: {
  organization: boolean
  zh: boolean
  onChange: (organization: boolean) => void
  available?: boolean
  resources?: boolean
  onResources?: () => void
}) {
  return <AsimovRailTabs
    activationMode="automatic"
    label={zh ? '运营' : 'Operations'}
    onValueChange={value => {
      if (value === 'resources') { onResources?.(); return }
      if (resources || organization !== (value === 'organization')) {onChange(value === 'organization')}
    }}
    options={[
      { value: 'tasks', label: zh ? '任务' : 'Tasks' },
      { value: 'organization', label: zh ? '组织' : 'Organization', disabled: !available },
      { value: 'resources', label: zh ? '资源' : 'Resources', disabled: !onResources },
    ]}
    value={resources ? 'resources' : organization ? 'organization' : 'tasks'}
  />
}
