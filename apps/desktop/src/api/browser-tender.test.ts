import { createHash, webcrypto } from 'node:crypto'

import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { browserTenderOperation } from './browser-tender'

const scope = { userId: 'user', workspaceId: 'workspace', organizationId: 'org' }

const identity = {
  authenticated: true,
  user: { user_id: scope.userId, workspace_id: scope.workspaceId },
  workspace: { id: scope.workspaceId },
  organization_id: scope.organizationId
}

beforeEach(() => vi.stubGlobal('window', { location: { origin: 'https://workspace.test' } }))
afterEach(() => vi.unstubAllGlobals())

it('lists managed sessions through the signed Workspace route', async () => {
  const requests = vi.fn(async (path: string, init: RequestInit) => {
    expect(path).toBe('/api/semantier-proxy/api/sessions?limit=500')
    expect(init.method).toBe('GET')
    expect(init.credentials).toBe('same-origin')
    expect(new Headers(init.headers).get('X-Semantier-User-Id')).toBe(scope.userId)
    expect(new Headers(init.headers).get('X-Semantier-Workspace-Id')).toBe(scope.workspaceId)
    expect(new Headers(init.headers).get('X-Semantier-Organization-Id')).toBe(scope.organizationId)

    return Response.json({ sessions: [{ id: 'session-1', title: 'Tender QA' }] })
  })

  vi.stubGlobal('fetch', requests)

  await expect(browserTenderOperation(
    '/api/plugins/tender_journey/managed-session', {}, scope, async () => identity
  )).resolves.toEqual({
    scope: { user_id: scope.userId, organization_id: scope.organizationId, workspace_id: scope.workspaceId },
    sessions: [{ key: 'session-1', title: 'Tender QA' }]
  })
  expect(requests).toHaveBeenCalledOnce()
})

it.each([true, false])('verifies prepared bytes inside the selected signed session (matching bytes: %s)', async matches => {
  vi.stubGlobal('crypto', webcrypto)
  const mediaType = 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
  const bytes = 'source bytes'
  const hash = 'sha256:' + createHash('sha256').update(bytes).digest('hex')

  const context = {
    session_ref: 'workspace:session',
    material_context_revision: 3,
    source_identity_ref: 'governed-source:source1',
    source_hash: hash,
    document_name: 'Tender.docx',
    media_type: mediaType
  }

  const requests = vi.fn(async (path: string, init: RequestInit) => {
    expect(new Headers(init.headers).get('X-Workbench-Session-Ref')).toBe('session')
    expect(new Headers(init.headers).get('X-Semantier-Workspace-Id')).toBe(scope.workspaceId)
    expect(init.credentials).toBe('same-origin')

    if (path.endsWith('/api/tender-review/context')) {return Response.json(context)}

    expect(path).toBe('/api/semantier-proxy/api/contextgraph/source-documents/governed-source%3Asource1/content?representation=original')

    return new Response(matches ? bytes : 'another revision', { headers: { 'Content-Type': mediaType } })
  })

  vi.stubGlobal('fetch', requests)

  const read = browserTenderOperation('/api/plugins/tender_journey/prepared-source?session_ref=session', {
    method: 'POST',
    body: {
      source_identity_ref: context.source_identity_ref,
      source_hash: hash,
      material_context_revision: 3
    }
  }, scope, async () => identity)

  if (matches) {
    await expect(read).resolves.toMatchObject({
      content_base64: Buffer.from(bytes).toString('base64'),
      source_hash: hash,
      filename: 'Tender.docx'
    })
    expect(requests).toHaveBeenCalledTimes(3)
  } else {
    await expect(read).rejects.toThrow('The prepared source bytes do not match')
    expect(requests).toHaveBeenCalledTimes(2)
  }
})

it('does not expose a prepared read in a changed Workspace scope', async () => {
  const requests = vi.fn()
  vi.stubGlobal('fetch', requests)

  await expect(browserTenderOperation('/api/plugins/tender_journey/context?session_ref=session', {}, scope, async () => ({
    ...identity, workspace: { id: 'changed' }
  }))).rejects.toThrow('The Semantier account or workspace changed')
  expect(requests).not.toHaveBeenCalled()
})

it.each(['REAL', 'DEVELOPMENT'])('presents the signed %s scenario capability', async dataset => {
  vi.stubGlobal('fetch', async () => Response.json({ session_ref: 'workspace:session' }))

  const read = (operation: string) => browserTenderOperation(
    '/api/plugins/tender_journey/' + operation + '?session_ref=session', {}, scope,
    async () => ({ ...identity, dataset_type: dataset })
  )

  await expect(read('context')).resolves.toMatchObject({ scenario_comparison: dataset === 'DEVELOPMENT' })

  if (dataset === 'REAL') {
    await expect(read('saved-comparisons')).rejects.toThrow('DEVELOPMENT')
  }
})
