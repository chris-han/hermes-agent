import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'

export interface AsimovSelectOption {
  value: string
  label: string
  disabled?: boolean
}

/** Workspace AsimovSelect presentation on Desktop's existing Radix Select. */
export function AsimovSelect({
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
  return (
    <Select onValueChange={onValueChange} value={value}>
      <SelectTrigger aria-label={label} className="asimov-native-select max-w-full">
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
