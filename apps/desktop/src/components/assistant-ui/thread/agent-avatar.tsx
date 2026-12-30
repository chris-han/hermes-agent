import type { FC } from 'react'

// Resolve the existing compact artwork only in paired Semantier builds.
export const [AgentAvatar] = Object.values(
  import.meta.glob<FC<{ artworkId: 'fidelis-greeting'; color: string; index: number; size: number }>>(
    '../../../../../../../hermes-workspace/src/screens/gateway/components/agent-avatar.tsx',
    { eager: true, import: 'AgentAvatar' }
  )
)

export function DirectAgentAvatar() {
  if (!AgentAvatar) { return null }
  return <span aria-hidden="true" data-slot="aui_assistant-avatar">
    <AgentAvatar artworkId="fidelis-greeting" color="var(--ui-text-primary)" index={0} size={26} />
  </span>
}
