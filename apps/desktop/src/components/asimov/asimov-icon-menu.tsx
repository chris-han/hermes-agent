import type { ReactNode } from 'react'

import { Button } from '@/components/ui/button'
import { DropdownMenu, DropdownMenuContent, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'

/** Desktop adapter of the Workspace AsimovIconMenu using the native Radix menu. */
export function AsimovIconMenu({
  children,
  icon,
  label
}: {
  children: ReactNode
  icon: ReactNode
  label: string
}) {
  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button aria-label={label} size="icon-titlebar" title={label} variant="ghost">
          {icon}
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="end" sideOffset={0}>
        {children}
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
