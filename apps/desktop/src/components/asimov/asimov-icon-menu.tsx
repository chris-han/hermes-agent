import type { ReactNode } from 'react'

import { Button } from '@/components/ui/button'
import { DropdownMenu, DropdownMenuContent, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { ChevronDown } from '@/lib/icons'

/** Desktop adapter of the Workspace AsimovIconMenu using the native Radix menu. */
export function AsimovIconMenu({
  align = 'end',
  children,
  compact = false,
  icon,
  label
}: {
  align?: 'start' | 'end'
  children: ReactNode
  compact?: boolean
  icon: ReactNode
  label: string
}) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button aria-label={label} className={compact ? "size-6 shrink-0 p-0" : "asimov-native-select h-6 shrink-0"} size="xs" title={label} variant="ghost">
          {icon}
          {!compact && <ChevronDown aria-hidden className="size-2.5 opacity-60" />}
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align={align} sideOffset={0}>
        {children}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
