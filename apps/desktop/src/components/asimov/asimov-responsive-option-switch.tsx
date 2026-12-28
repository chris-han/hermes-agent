import { useLayoutEffect, useRef, useState } from 'react'

import { AsimovLineTabs } from './asimov-line-tabs'
import { AsimovSelect, type AsimovSelectOption } from './asimov-select'

/** Observe allocated width and an always-mounted intrinsic measurement. */
export function useAsimovIntrinsicFit(onChange?: () => void) {
  const rootRef = useRef<HTMLDivElement>(null)
  const measureRef = useRef<HTMLDivElement>(null)
  const [compact, setCompact] = useState(false)
  const last = useRef(false)

  useLayoutEffect(() => {
    const container = rootRef.current
    const intrinsic = measureRef.current
    if (!container || !intrinsic) {return}
    const update = () => {
      const available = container.clientWidth
      const required = Math.max(intrinsic.scrollWidth, intrinsic.getBoundingClientRect().width)
      if (!available || !required) {return}
      const next = available < required
      if (next !== last.current) {
        last.current = next
        onChange?.()
        setCompact(next)
      }
    }
    update()
    if (typeof ResizeObserver === 'undefined') {return}
    const observer = new ResizeObserver(update)
    observer.observe(container)
    observer.observe(intrinsic)
    return () => observer.disconnect()
  }, [onChange])
  return { rootRef, measureRef, compact }
}

/** Adapted from Workspace AsimovResponsiveOptionSwitch. The intrinsic list
 * stays measurable in compact mode so the switch can grow back into tabs. */
export function AsimovResponsiveOptionSwitch({
  label,
  options,
  value,
  onValueChange
}: {
  label: string
  options: readonly AsimovSelectOption[]
  value: string
  onValueChange: (value: string) => void
}) {
  const { rootRef, measureRef, compact } = useAsimovIntrinsicFit()

  return (
    <div
      className="relative flex h-full min-w-0 items-center justify-end"
      data-presentation={compact ? 'dropdown' : 'tabs'}
      ref={rootRef}
    >
      <div aria-hidden="true" className="pointer-events-none invisible absolute inset-0 overflow-hidden">
        <div className="flex w-max gap-3" ref={measureRef}>
          {options.map(option => (
            <span className="asimov-native-tab" key={option.value}>
              {option.label}
            </span>
          ))}
        </div>
      </div>
      {compact ? (
        <AsimovSelect
          className="w-full max-w-[166px]"
          label={label}
          onValueChange={onValueChange}
          options={options}
          value={value}
        />
      ) : (
        <AsimovLineTabs className="w-full min-w-0" label={label} onValueChange={onValueChange} options={options} value={value} />
      )}
    </div>
  )
}
