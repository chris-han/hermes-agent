import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { ChevronDown } from '@/lib/icons'
import { cn } from '@/lib/utils'

export interface AsimovSelectOption {
  value: string
  label: string
  disabled?: boolean
}

/** Workspace AsimovSelect presentation on Desktop's existing Radix Select. */
export function AsimovSelect({
  className,
  disabled,
  label,
  placeholder = label,
  placement = 'attached',
  options,
  value,
  onValueChange
}: {
  className?: string
  disabled?: boolean
  label: string
  placeholder?: string
  placement?: 'attached' | 'adjacent'
  options: readonly AsimovSelectOption[]
  value: string
  onValueChange: (value: string) => void
}) {
  return (
    <Select disabled={disabled} onValueChange={onValueChange} value={value}>
      <SelectTrigger
        aria-label={label}
        chevron={
          <ChevronDown
            aria-hidden
            className="size-2.5 shrink-0 transition-transform group-data-[state=open]:rotate-180"
          />
        }
        className={cn('asimov-native-select group max-w-full px-2', className)}
      >
        <SelectValue className="min-w-0 truncate" placeholder={placeholder} />
      </SelectTrigger>
      <SelectContent
        align="start"
        className="asimov-native-select-popup w-max min-w-[min(var(--radix-select-trigger-width),var(--radix-select-content-available-width))] max-w-(--radix-select-content-available-width) whitespace-normal [overflow-wrap:anywhere] [&_[data-radix-select-viewport]]:min-w-0"
        sideOffset={placement === 'adjacent' ? 4 : -24}
      >
        {options.map(option => (
          <SelectItem disabled={option.disabled} key={option.value} value={option.value}>
            {option.label}
          </SelectItem>
        ))}
      </SelectContent>
    </Select>
  )
}
