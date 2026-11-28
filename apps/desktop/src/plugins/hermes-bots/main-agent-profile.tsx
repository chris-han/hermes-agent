import { Button, Codicon, host, useQuery, useValue } from '@hermes/plugin-sdk'
import { useState } from 'react'

import { ensureBotMetadata } from './canonical-chat'
import { botSelectionKey } from './data'
import { EditProfileDialog } from './edit-profile-dialog'
import { useBots } from './i18n'
import type { RosterRow } from './types'

export function MainAgentProfile() {
  const owner = useValue(host.state.focusedSessionOwner)

  const { data: bot, refetch } = useQuery({
    queryKey: ['main-agent-profile', owner?.connectionId, owner?.profile],
    enabled: Boolean(owner?.connectionId && owner.profile),
    queryFn: async (): Promise<RosterRow | null> => {
      const routes = await host.profileRoutes()

      const route = routes.find(candidate =>
        candidate.connectionId === owner?.connectionId && candidate.profile === owner.profile
      )

      if (!route) {
        return null
      }

      const result = await host.requestProfile<{ profiles?: RosterRow[] }>(route, 'profiles.list', {
        include_sessions: false
      })

      const profile = result.profiles?.find(candidate => candidate.name === (route.targetProfile || route.profile))

      return profile ? {
        ...profile,
        name: route.profile,
        connectionId: route.connectionId,
        targetProfile: route.targetProfile,
        route,
        sourceScoped: true
      } : null
    }
  })

  return bot ? <MainProfileEdit bot={bot} key={botSelectionKey(bot)} onClose={() => void refetch()} /> : null
}

function MainProfileEdit({ bot, onClose }: { bot: RosterRow; onClose: () => void }) {
  const [open, setOpen] = useState(false)
  const b = useBots()

  return (
    <div className="flex shrink-0 items-center gap-2 px-2.5 py-1" data-main-agent-profile={bot.name}>
      <span className="min-w-0 flex-1 truncate text-xs text-muted-foreground">
        {bot.title || bot.display_name || bot.name}
      </span>
      <Button aria-label={b.bot.editTitle} onClick={() => {
        void ensureBotMetadata(bot)
          .then(() => setOpen(true))
          .catch(error => host.notifyError?.(error, b.bot.loadFailed))
      }} size="icon-xs" variant="ghost">
        <Codicon name="edit" />
      </Button>
      {open && <EditProfileDialog bot={bot} onClose={() => {
        setOpen(false)
        onClose()
      }} open />}
    </div>
  )
}
