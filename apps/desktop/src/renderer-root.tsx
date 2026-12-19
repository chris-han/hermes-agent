import { QueryClientProvider } from '@tanstack/react-query'
import type { ReactNode } from 'react'
import { StrictMode } from 'react'

import { HapticsProvider } from './components/haptics-provider'
import { RootTooltipProvider } from './components/ui/tooltip'
import { ProfileI18nProvider as I18nProvider } from './i18n/profile-provider'
import { queryClient } from './lib/query-client'
import { ThemeProvider } from './themes/context'

/** Shared providers around the Desktop renderer's host-supplied router. */
export function DesktopRendererProviders({ children }: { children: ReactNode }) {
  return (
    <StrictMode>
      <QueryClientProvider client={queryClient}>
        <I18nProvider>
          <ThemeProvider>
            <HapticsProvider>
              <RootTooltipProvider>{children}</RootTooltipProvider>
            </HapticsProvider>
          </ThemeProvider>
        </I18nProvider>
      </QueryClientProvider>
    </StrictMode>
  )
}
