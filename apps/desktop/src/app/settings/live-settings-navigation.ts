import { useCallback, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { type Location, useLocation, useNavigate } from 'react-router'

import type { HeardReply } from '@/lib/local-voice-live'

import { navigateToWorkspacePage, routeSessionId, SETTINGS_ROUTE } from '../routes'

import { settingsSearchTargetQuery } from './settings-search'

// A field deep link consumes its query on mount, replacing the route key
// and focusing the field. The Live page itself has a stable owner.
export const liveSettingsPath = SETTINGS_ROUTE + '?' + settingsSearchTargetQuery({ view: 'config:voice', subpage: 'live' })

type End = () => void
interface Call { id: string; chat: Location; end: End }

/** Keep only the originating Chat mounted under this particular Settings overlay.
 * Direct routes, other overlays and browser history cannot reconstruct a call. */
export function useLiveSettingsNavigation() {
  const location = useLocation()
  const navigate = useNavigate()
  const [call, setCall] = useState<Call>()
  const [slot, setSlot] = useState<HTMLSpanElement | null>(null)
  const overlay = useRef<string | null>(null)
  const showing = location.pathname + location.search + location.hash === liveSettingsPath
  const active = showing && (!overlay.current || overlay.current === location.key) ? call : undefined

  useLayoutEffect(() => {
    if (active) { overlay.current = location.key }
    else if (call && (overlay.current || location.key !== call.chat.key)) {
      overlay.current = null
      setCall(undefined)
    }
  }, [active, call, location.key])

  const release = useCallback((end: End) => {
    setCall(current => current?.end === end ? undefined : current)
  }, [])

  return useMemo(() => ({
    active, release, setSlot, destination: liveSettingsPath,
    surface: active && slot ? { slot, id: active.id, key: location.key } : undefined,
    open(offer: Pick<HeardReply, 'scope' | 'signal' | 'id'>, end: End) {
      if (call || offer.signal.aborted || routeSessionId(location.pathname) !== offer.scope.session) {
        throw new Error('Inactive Live source')
      }

      overlay.current = null
      setCall({ id: offer.id, chat: location, end })
      navigateToWorkspacePage(navigate, liveSettingsPath)
    }
  }), [active, call, location, navigate, release, slot])
}
