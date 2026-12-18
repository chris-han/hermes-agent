import { describe, expect, it } from 'vitest'

import type { WorkspaceIdentity } from '../../electron/semantier-workspace-client'

import { workspaceAccountScope } from './semantier-workspace-connection'

describe('workspaceAccountScope', () => {
  it('uses the authenticated context workspace as scope instead of requiring a duplicate user workspace id', () => {
    const identity = {
      authenticated: true,
      user: { user_id: 'user-a' },
      workspace: { id: 'workspace-a' },
      organization_id: 'org-a'
    } as WorkspaceIdentity

    expect(workspaceAccountScope(identity)).toEqual({
      userId: 'user-a',
      workspaceId: 'workspace-a',
      organizationId: 'org-a'
    })
  })

  it('does not resolve scope for unauthenticated or incomplete account context', () => {
    expect(workspaceAccountScope({ authenticated: false })).toBeNull()
    expect(
      workspaceAccountScope({ authenticated: true, user: { user_id: 'user-a', workspace_id: 'workspace-a' } })
    ).toBeNull()
  })
})
