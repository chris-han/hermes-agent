import { host, SidebarAccountMenu, useQuery, useValue } from '@hermes/plugin-sdk'
import { useState } from 'react'

import { $openBotChat, $selectedRosterKey, parseRosterKey } from './bot-state'
import { ensureBotMetadata } from './canonical-chat'
import { botSelectionKey } from './data'
import { EditProfileDialog } from './edit-profile-dialog'
import { useBots } from './i18n'
import type { RosterRow } from './types'

export function MainAgentProfile({
  collapsed,
  wingman,
  statusbar = false
}: {
  collapsed: boolean
  wingman: boolean
  statusbar?: boolean
}) {
  const mainOwner = useValue(host.state.focusedSessionOwner)
  const selected = useValue($selectedRosterKey)
  const opened = useValue($openBotChat)
  const selection = parseRosterKey(opened?.key === selected ? selected : null)
  const owner = wingman ? { connectionId: selection.connectionId, profile: selection.name } : mainOwner

  const { data: bot, refetch } = useQuery({
    queryKey: ['main-agent-profile', owner?.connectionId, owner?.profile],
    enabled: Boolean(owner?.connectionId && owner.profile),
    queryFn: async (): Promise<RosterRow | null> => {
      const routes = await host.profileRoutes()

      const route = routes.find(
        candidate => candidate.connectionId === owner?.connectionId && candidate.profile === owner.profile
      )

      if (!route) {
        return null
      }

      const result = await host.requestProfile<{ profiles?: RosterRow[] }>(route, 'profiles.list', {
        include_sessions: false
      })

      const profile = result.profiles?.find(candidate => candidate.name === (route.targetProfile || route.profile))

      return profile
        ? {
            ...profile,
            name: route.profile,
            connectionId: route.connectionId,
            targetProfile: route.targetProfile,
            route,
            sourceScoped: true
          }
        : null
    }
  })

  return <ScopedAccountMenu bot={bot} collapsed={collapsed} onClose={() => void refetch()} statusbar={statusbar} />
}

function ScopedAccountMenu({
  bot,
  collapsed,
  onClose,
  statusbar
}: {
  bot?: RosterRow | null
  collapsed: boolean
  onClose: () => void
  statusbar: boolean
}) {
  const [editing, setEditing] = useState<string>()
  const b = useBots()

  return (
    <>
      <SidebarAccountMenu
        collapsed={collapsed}
        onEditAgent={
          bot
            ? () => {
                void ensureBotMetadata(bot)
                  .then(() => setEditing(botSelectionKey(bot)))
                  .catch(error => host.notifyError?.(error, b.bot.loadFailed))
              }
            : undefined
        }
        statusbar={statusbar}
      />
      {bot && editing === botSelectionKey(bot) && (
        <EditProfileDialog
          bot={bot}
          onClose={() => {
            setEditing(undefined)
            onClose()
          }}
          open
        />
      )}
    </>
  )
}
