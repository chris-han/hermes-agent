import { expect, it, vi } from 'vitest'

import { createSemantierWorkspaceClient } from './semantier-workspace-client'

it('uses the saved origin, signed owner and CSRF without retrying uncertain internal review writes', async () => {
  const transport = vi.fn<typeof fetch>().mockRejectedValue(new TypeError('unknown'))
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  const path = '/api/geo/reviews?project=p_12345678&revision=1&task_revision=1&session=s'
  const scope = { userId: 'actor', organizationId: 'org', workspaceId: 'workspace' }
  const body = { decision: 'observe', channel: null, selected: 'a'.repeat(64), version: 'b'.repeat(64), note: '' }

  await expect(client.hostedProjectOperation(path, 'POST', scope, body)).rejects.toThrow()
  await expect(client.hostedProjectOperation(path, 'POST', scope, { ...body, send: true })).rejects.toThrow()
  expect(transport).toHaveBeenCalledTimes(1)
  expect(transport).toHaveBeenCalledWith('https://cloud.example/api/semantier-proxy' + path, expect.objectContaining({
    method: 'POST', credentials: 'include', cache: 'no-store', redirect: 'error',
    headers: expect.objectContaining({
      'X-Semantier-CSRF': '1', Origin: 'https://cloud.example',
      'X-Semantier-User-Id': 'actor', 'X-Semantier-Organization-Id': 'org', 'X-Semantier-Workspace-Id': 'workspace'
    })
  }))
})
