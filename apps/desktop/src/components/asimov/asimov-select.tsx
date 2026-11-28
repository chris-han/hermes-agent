import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { CheckCircle2, ChevronDown } from '@/lib/icons'
import { cn } from '@/lib/utils'

export interface AsimovSelectOption {
  value: string
  label: string
  disabled?: boolean
}

/** Workspace AsimovSelect presentation on Desktop's existing Radix Select. */
export function AsimovSelect({
  className,
  label,
  options,
  value,
  onValueChange
}: {
  className?: string
  label: string
  options: readonly AsimovSelectOption[]
  value: string
  onValueChange: (value: string) => void
}) {
  return (
    <Select onValueChange={onValueChange} value={value}>
      <SelectTrigger aria-label={label} chevron={<ChevronDown aria-hidden className="size-2.5 shrink-0 transition-transform group-data-[state=open]:rotate-180" />} className={cn('asimov-native-select group max-w-full px-2', className)}>
        <SelectValue className="min-w-0 truncate" placeholder={label} />
      </SelectTrigger>
      <SelectContent align="start" className="asimov-native-select-popup w-(--radix-select-trigger-width) min-w-0" sideOffset={-24}>
        {options.map(option => (
          <SelectItem className="asimov-native-select-option" disabled={option.disabled} indicator={<CheckCircle2 aria-hidden className="size-3.5" /> } key={option.value} value={option.value}>
            {option.label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}
