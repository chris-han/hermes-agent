import type { ReactNode } from 'react'

import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { cn } from '@/lib/utils'

import type { AsimovSelectOption } from './asimov-select'

export function AsimovLineTabs({
  label, options, value, onValueChange, distribution = 'intrinsic', activationMode = 'manual', panel,
}: {
  label: string
  options: readonly (AsimovSelectOption & { accessibleLabel?: string })[]
  value: string
  onValueChange: (value: string) => void
  distribution?: 'intrinsic' | 'equal'
  activationMode?: 'manual' | 'automatic'
  panel?: ReactNode
}) {
  const equal = distribution === 'equal'

  return (
    <Tabs activationMode={activationMode} className={equal ? undefined : 'h-full'} onValueChange={onValueChange} value={value}>
      <TabsList
        aria-label={label}
        className={cn('rounded-none bg-transparent p-0', equal ? 'h-8 w-full gap-0' : 'h-full w-max gap-3')}
        data-asimov-tab-distribution={distribution}
      >
        {options.map(option => (
          <TabsTrigger
            aria-label={option.accessibleLabel}
            className={cn('asimov-native-tab', equal && 'min-w-0 flex-1')}
            disabled={option.disabled}
            key={option.value}
            value={option.value}
          >
            <span className={equal ? 'truncate' : undefined} data-slot="line-tab-label">{option.label}</span>
          </TabsTrigger>
        ))}
      </TabsList>
      {panel && <TabsContent className="min-w-0 outline-none" value={value}>{panel}</TabsContent>}
    </Tabs>
  )
}
