import { createContext } from 'react'

import type { useLiveSettingsNavigation } from './live-settings-navigation'

/** Owned by one renderer. Reading call state must not initialize the Settings catalog. */
export const LiveSettingsContext = createContext<ReturnType<typeof useLiveSettingsNavigation> | null>(null)
