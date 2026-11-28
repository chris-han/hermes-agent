import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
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
      <SelectTrigger aria-label={label} className={cn('asimov-native-select max-w-full', className)}>
        <SelectValue className="min-w-0 truncate" placeholder={label} />
      </SelectTrigger>
      <SelectContent align="start" sideOffset={0}>
        {options.map(option => (
          <SelectItem disabled={option.disabled} key={option.value} value={option.value}>
            {option.label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}
