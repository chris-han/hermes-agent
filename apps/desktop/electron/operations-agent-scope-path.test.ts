import { describe, expect, it } from 'vitest'

import { createSemantierWorkspaceClient, desktopOperationsOwnerPath, workspaceDesktopRead } from './semantier-workspace-client'

describe('signed Operations native agent scope route', () => {
  it('allows only the exact collection path, never arbitrary query or proxy routes', () => {
    const base = 'https://workspace.invalid'
    expect(desktopOperationsOwnerPath(new URL('/api/work-agent-scopes', base))).toBe('/api/work-agent-scopes')

    for (const bad of ['/api/work-agent-scopes?organization=foreign', '/api/work-agent-scopes/foreign', '/api/work-agent-scopes?work=other']) {
      expect(desktopOperationsOwnerPath(new URL(bad, base))).toBeNull()
    }
  })
})

it('limits signed receipt reads to one canonical Demo Work, never an effect lookup', () => {
  const path = '/api/work-items/demo-' + 'a'.repeat(32) + '/operations-receipt'
  const check = (value: string) => desktopOperationsOwnerPath(new URL(value, 'https://workspace.invalid'))

  expect(check(path)).toBe(path)

  for (const bad of [path + '/', path + '?effect_id=other', path + '#foreign',
    path.replace('demo-', 'work-'), path.replace('demo-', 'demo-%2f'), path + '/foreign']) {
    expect(check(bad)).toBeNull()
  }
})

it('uses one signed no-store GET and never substitutes a different owner or follows aliases', async () => {
  const path = '/api/work-items/demo-' + 'a'.repeat(32) + '/operations-receipt'
  const scope = { userId: 'user', workspaceId: 'workspace', organizationId: 'org' }
  const calls: string[] = []

  const client = createSemantierWorkspaceClient('https://workspace.invalid', async (url, init) => {
    calls.push(url)
    expect(init).toMatchObject({ method: 'GET', credentials: 'include', cache: 'no-store', redirect: 'error',
      headers: { 'X-Semantier-User-Id': 'user', 'X-Semantier-Workspace-Id': 'workspace', 'X-Semantier-Organization-Id': 'org' } })
    expect(init?.body).toBeUndefined()

    return new Response(null, { status: 404 })
  })

  await expect(workspaceDesktopRead(client, '/foo/..' + path, 'default', scope)).rejects.toThrow()
  await expect(workspaceDesktopRead(client, path, 'default', scope)).resolves.toBeNull()
  expect(calls).toEqual(['https://workspace.invalid' + path])
})

it.each(['SUCCESS', 'EFFECT_UNKNOWN'])('preserves the signed receipt response %s without dispatch', async state => {
  const work = 'demo-' + 'a'.repeat(32)
  const path = '/api/work-items/' + work + '/operations-receipt'
  const effect = 'effect_' + 'b'.repeat(32)

  const proof = { schema_version: 'operations_demo_receipt.v1', work_id: work, run_id: 'c'.repeat(32),
    revision: state === 'SUCCESS' ? 1 : 0, effect_id: effect, state,
    receipt_ref: state === 'SUCCESS' ? 'demo:' + effect : null }

  const calls: string[] = []

  const client = createSemantierWorkspaceClient('https://workspace.invalid', async (url, init) => {
    calls.push(url)
    expect(init?.method).toBe('GET')
    expect(init?.body).toBeUndefined()

    return Response.json(proof)
  })

  const scope = { userId: 'actor', workspaceId: 'ws', organizationId: 'org' }

  await expect(workspaceDesktopRead(client, path, 'default', scope)).resolves.toEqual(proof)
  expect(calls).toEqual(['https://workspace.invalid' + path])
})

describe('isolated signed Operations command', () => {
  const scope = { userId: 'user', workspaceId: 'workspace', organizationId: 'org' }
  const path = '/api/work-items/demo-' + 'a'.repeat(32) + '/operations-demo'
  const origin = 'http://127.0.0.1:3198'
  const input = { path, method: 'POST', workspaceScope: scope }

  const identity = { authenticated: true, user: { user_id: 'user', workspace_id: 'workspace' },
    workspace: { id: 'workspace' }, organization_id: 'org' }

  it('sends only a fixed empty command between two same-account checks', async () => {
    const calls: string[] = []

    const client = createSemantierWorkspaceClient(origin, async (url, init) => {
      calls.push(url)

      if (url === origin + '/auth/context') {return Response.json(identity)}

      expect(init).toMatchObject({ method: 'POST', credentials: 'include', body: '{}',
        cache: 'no-store', redirect: 'error', headers: { 'X-Semantier-CSRF': '1', Origin: origin,
          'X-Semantier-User-Id': 'user', 'X-Semantier-Workspace-Id': 'workspace', 'X-Semantier-Organization-Id': 'org' } })

      return Response.json({ accepted: true }, { status: 202 })
    })

    await expect(client.runOperationsDemo(input, scope, 'default')).resolves.toEqual({ accepted: true })
    expect(calls).toEqual([origin + '/auth/context', origin + path, origin + '/auth/context'])
  })

  it('never turns a renderer request into an arbitrary mutation or a hosted demo', async () => {
    const calls: string[] = []

    const send = async (url: string) => {
      calls.push(url)

      return Response.json(identity)
    }

    const client = createSemantierWorkspaceClient(origin, send)

    for (const bad of [{ body: {} }, { upload: {} }, { method: 'GET' }, { path: path + '?mode=1' },
      { path: '/other/..' + path }, { path: path.replace('operations-demo', 'execute') },
      { workspaceScope: undefined }, { workspaceScope: { ...scope, userId: 'other' } }]) {
      await expect(client.runOperationsDemo({ ...input, ...bad }, scope, 'default')).rejects.toThrow()
    }

    await expect(client.runOperationsDemo(input, scope, 'foreign')).rejects.toThrow()
    await expect(createSemantierWorkspaceClient('https://workspace.invalid', send)
      .runOperationsDemo(input, scope, 'default')).rejects.toThrow()
    expect(calls).toEqual([])
  })

  it.each([0, 1])('refuses an owner change at check %d without replay', async failed => {
    let checks = 0
    let effects = 0

    const client = createSemantierWorkspaceClient(origin, async url => {
      if (url === origin + '/auth/context') {
        return Response.json(checks++ === failed ? { ...identity, organization_id: 'other' } : identity)
      }

      effects++

      return Response.json({ accepted: true }, { status: 202 })
    })

    await expect(client.runOperationsDemo(input, scope, 'default')).rejects.toThrow(/changed/)
    expect(effects).toBe(failed)
  })
})
