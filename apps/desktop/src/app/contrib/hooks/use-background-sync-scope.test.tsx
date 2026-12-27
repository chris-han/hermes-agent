import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { useSessionListActions } from '@/app/session/hooks/use-session-list-actions'
import { $changeEventsAvailable, $sessionsChangeTick } from '@/store/live-sync'
import { $sessions, $sessionsLoadError, $sessionsLoading, setSessions } from '@/store/session'
import { makeSessionInfo } from '@/test/session-info'

import { assertWorkspaceScope } from '../../../../../shared/src/workspace-session'
import { useBackgroundSync } from './use-background-sync'

const sidebar = vi.hoisted(() => vi.fn())

vi.mock('@/hermes', async original => ({
  ...(await original<Record<string, unknown>>()),
  listSidebarSessions: sidebar,
  getCronJobs: vi.fn(async () => [])
}))

const noop = () => undefined

afterEach(() => {
  cleanup()
  $changeEventsAvailable.set(false)
  $sessionsChangeTick.set(0)
  setSessions([])
  vi.unstubAllGlobals()
})

it('keeps a refused sidebar refresh scoped on connect and change, then recovers on reconnect', async () => {
  vi.stubGlobal('hermesDesktop', undefined)
  $changeEventsAvailable.set(true)
  $sessionsChangeTick.set(0)
  setSessions([])
  const expected = { userId: 'a', workspaceId: 'wa', organizationId: 'oa' }
  let owner = 'b'

  sidebar.mockImplementation(async () => {
    const row = makeSessionInfo({ id: owner, profile: 'default' })
    assertWorkspaceScope(
      {
        authenticated: true,
        user: { user_id: owner, workspace_id: 'w' + owner },
        workspace: { id: 'w' + owner },
        organization_id: 'o' + owner
      },
      expected
    )
    return { recents: { sessions: [row] }, cron: { sessions: [] }, messaging: { sessions: [] } }
  })

  const requestGateway = vi.fn().mockResolvedValue({ sessions: [] })
  const updateSessionState = vi.fn()
  const hook = renderHook(
    (connection: string) => {
      // Use the real async callback. Wrapping it in a spy observes its rejection before the caller can drop it.
      const { refreshSessions } = useSessionListActions({ profileScope: 'default' })
      useBackgroundSync({
        activeConnectionId: connection,
        activeGatewayProfile: 'default',
        activeIsMessaging: false,
        activeSessionId: null,
        activeStoredSessionId: null,
        freshDraftReady: false,
        gatewayState: 'open',
        refreshActiveTranscript: noop,
        refreshCronJobs: noop,
        refreshCurrentModel: noop,
        refreshHermesConfig: noop,
        refreshMessagingSessions: noop,
        refreshSessions,
        requestGateway,
        updateSessionState
      })
    },
    { initialProps: 'original' }
  )

  await act(async () => undefined)
  expect(sidebar).toHaveBeenCalledTimes(1)
  expect($sessionsLoadError.get()).toBe(true)
  expect($sessionsLoading.get()).toBe(false)
  expect($sessions.get()).toEqual([])

  await act(async () => {
    $sessionsChangeTick.set(1)
  })
  expect(sidebar).toHaveBeenCalledTimes(2)
  expect($sessionsLoadError.get()).toBe(true)
  expect($sessionsLoading.get()).toBe(false)
  expect($sessions.get()).toEqual([])

  owner = 'a'
  hook.rerender('reconnected')
  await act(async () => undefined)
  expect(sidebar).toHaveBeenCalledTimes(3)
  expect($sessions.get().map(row => row.id)).toEqual(['a'])
  expect($sessionsLoadError.get()).toBe(false)
  expect($sessionsLoading.get()).toBe(false)
})
