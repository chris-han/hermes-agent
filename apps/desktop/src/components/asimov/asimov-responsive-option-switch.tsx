import { useEffect, useRef, useState } from 'react'

import { Tabs, TabsList, TabsTrigger } from '@/components/ui/tabs'

import { AsimovSelect, type AsimovSelectOption } from './asimov-select'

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
  const rootRef = useRef<HTMLDivElement>(null)
  const measureRef = useRef<HTMLDivElement>(null)
  const [compact, setCompact] = useState(false)

  useEffect(() => {
    const container = rootRef.current
    const intrinsic = measureRef.current

    if (!container || !intrinsic) {
      return
    }

    const update = () => setCompact(container.clientWidth < intrinsic.scrollWidth)
    update()
    const observer = new ResizeObserver(update)
    observer.observe(container)
    observer.observe(intrinsic)

    return () => observer.disconnect()
  }, [])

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
        <Tabs activationMode="manual" className="h-full" onValueChange={onValueChange} value={value}>
          <TabsList aria-label={label} className="h-full w-max gap-3 rounded-none bg-transparent p-0">
            {options.map(option => (
              <TabsTrigger
                className="asimov-native-tab"
                disabled={option.disabled}
                key={option.value}
                value={option.value}
              >
                <span data-slot="line-tab-label">{option.label}</span>
              </TabsTrigger>
            ))}
          </TabsList>
        </Tabs>
      )}
    </div>
  )
}
