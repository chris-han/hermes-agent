import { expect, it, vi } from 'vitest'

import { createSemantierWorkspaceClient } from './semantier-workspace-client'

it('uses the saved origin, signed owner and CSRF without retrying uncertain internal review writes', async () => {
  const transport = vi.fn<typeof fetch>().mockRejectedValue(new TypeError('unknown'))
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  const path = '/api/plugins/example/v1/example.review/reviews?project=p_12345678&revision=1&task_revision=1&session=s'
  const scope = { userId: 'actor', organizationId: 'org', workspaceId: 'workspace' }
  const body = { decision: 'observe', channel: null, selected: 'a'.repeat(64), version: 'b'.repeat(64), note: '' }

  await expect(client.applicationProject(scope, 'example', 'r1', path, 'POST', body)).rejects.toThrow()
  await expect(client.applicationProject(scope, 'foreign', 'r1', path, 'POST', body)).rejects.toThrow()
  expect(transport).toHaveBeenCalledTimes(1)
  expect(transport).toHaveBeenCalledWith('https://cloud.example/api/semantier-proxy' + path, expect.objectContaining({
    method: 'POST', credentials: 'include', cache: 'no-store', redirect: 'error',
    headers: expect.objectContaining({
      'X-Semantier-CSRF': '1', Origin: 'https://cloud.example',
      'X-Semantier-User-Id': 'actor', 'X-Semantier-Organization-Id': 'org', 'X-Semantier-Workspace-Id': 'workspace'
    })
  }))
})

it('checks Workspace app module bytes, rejects an unknown route and keeps the signed binding', async () => {
  const transport = vi.fn<typeof fetch>().mockImplementation(async () => new Response('draft'))
  const client = createSemantierWorkspaceClient('https://cloud.example', transport)
  const scope = { userId: 'actor', organizationId: 'org', workspaceId: 'workspace' }
  const hash = '7743ce348d9284d677a185f33295b92266cc435a5b5f775029b300066d26693a'
  await expect(client.applicationModule(scope, '../foreign', hash)).rejects.toThrow()
  await expect(client.applicationProject(scope,'example','r1','/api/plugins/other','GET')).rejects.toThrow()
  expect(transport).not.toHaveBeenCalled()
  expect(await client.applicationModule(scope,'example',hash)).toBe('draft')
  await expect(client.applicationModule(scope,'example','b'.repeat(64))).rejects.toThrow()
  transport.mockResolvedValueOnce(Response.json({ cases: [] }))
  await client.applicationProject(scope,'example','r1','/api/plugins/example/v1/example.read/cases?project=p_12345678&revision=1','GET')
  expect(transport.mock.calls[2][1]?.headers).toMatchObject({
    'X-Semantier-User-Id': 'actor', 'X-Semantier-Workspace-Id': 'workspace',
    'X-Semantier-Installation':'r1','X-Semantier-Application':'example'
  })
})
