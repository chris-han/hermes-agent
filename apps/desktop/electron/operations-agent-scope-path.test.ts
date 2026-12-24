import { describe, expect, it } from 'vitest'

import { desktopOperationsOwnerPath } from './semantier-workspace-client'

describe('signed Operations native agent scope route', () => {
  it('allows only the exact collection path, never arbitrary query or proxy routes', () => {
    const base = 'https://workspace.invalid'
    expect(desktopOperationsOwnerPath(new URL('/api/work-agent-scopes', base))).toBe('/api/work-agent-scopes')

    for (const bad of ['/api/work-agent-scopes?organization=foreign', '/api/work-agent-scopes/foreign', '/api/work-agent-scopes?work=other']) {
      expect(desktopOperationsOwnerPath(new URL(bad, base))).toBeNull()
    }
  })
})
