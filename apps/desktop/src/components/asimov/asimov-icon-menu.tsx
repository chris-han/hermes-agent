import type { ReactNode, Ref } from 'react'

import { Button } from '@/components/ui/button'
import { DropdownMenu, DropdownMenuContent, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { cn } from '@/lib/utils'

/** Desktop adapter of the Workspace AsimovIconMenu using the native Radix menu. */
export function AsimovIconMenu({
  align = 'end',
  children,
  compact = false,
  triggerClassName,
  triggerRef,
  onCloseAutoFocus,
  icon,
  label
}: {
  align?: 'start' | 'end'
  children: ReactNode
  compact?: boolean
  triggerClassName?: string
  triggerRef?: Ref<HTMLButtonElement>
  onCloseAutoFocus?: (event: Event) => void
  icon: ReactNode
  label: string
}) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button aria-label={label} className={cn(compact ? "size-6 shrink-0 p-0" : "asimov-native-icon-menu-trigger size-6 shrink-0 p-0", triggerClassName)} data-icon-face="compact" ref={triggerRef} size="xs" title={label} variant="utility">
          {icon}
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align={align} className="asimov-native-icon-menu-popup" onCloseAutoFocus={onCloseAutoFocus} sideOffset={0}>
        {children}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
