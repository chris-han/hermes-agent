import { readTenderPreparedSource } from '../../../shared/src/tender-prepared-source'
import { tenderPluginPath, tenderWorkspaceOperation } from '../../../shared/src/tender-workspace-operation'
import {
  assertWorkspaceScope,
  type WorkspaceIdentity,
  type WorkspaceScope
} from '../../../shared/src/workspace-session'

import type { PluginRestOptions } from './plugins'

function equalJson(left: unknown, right: unknown): boolean {
  if (Object.is(left, right)) {
    return true
  }

  if (Array.isArray(left)) {
    return (
      Array.isArray(right) && left.length === right.length && left.every((item, index) => equalJson(item, right[index]))
    )
  }

  if (!left || !right || typeof left !== 'object' || typeof right !== 'object' || Array.isArray(right)) {
    return false
  }

  const a = left as Record<string, unknown>
  const b = right as Record<string, unknown>
  const keys = Object.keys(a)

  return keys.length === Object.keys(b).length && keys.every(key => Object.hasOwn(b, key) && equalJson(a[key], b[key]))
}

async function encodeBytes(response: Response) {
  const bytes = new Uint8Array(await response.arrayBuffer())
  const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', bytes))
  let binary = ''

  for (let offset = 0; offset < bytes.length; offset += 8192) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + 8192))
  }

  return {
    content_hash: 'sha256:' + Array.from(digest, byte => byte.toString(16).padStart(2, '0')).join(''),
    content_base64: btoa(binary)
  }
}

export async function browserTenderOperation(
  address: string,
  options: PluginRestOptions,
  scope: WorkspaceScope,
  identity: () => Promise<WorkspaceIdentity>
): Promise<unknown> {
  const target = new URL(address, window.location.origin)

  if (target.origin !== window.location.origin || target.hash || !target.pathname.startsWith(tenderPluginPath + '/')) {
    throw new Error('Invalid Tender plugin route.')
  }

  const authorize = async () => {
    const status = await identity()
    assertWorkspaceScope(status, scope)

    return status.dataset_type
  }

  const cloud = async (path: string, session?: string, body?: Record<string, unknown>, method?: 'PUT') => {
    await authorize()

    const response = await fetch('/api/semantier-proxy' + path, {
      method: method ?? (body === undefined ? 'GET' : 'POST'),
      credentials: 'same-origin',
      cache: 'no-store',
      redirect: 'error',
      signal: AbortSignal.timeout(options.timeoutMs ?? (body === undefined ? 60_000 : 120_000)),
      headers: {
        'X-Semantier-User-Id': scope.userId,
        'X-Semantier-Workspace-Id': scope.workspaceId,
        'X-Semantier-Organization-Id': scope.organizationId,
        ...(session ? { 'X-Workbench-Session-Ref': session } : {}),
        ...(body === undefined ? {} : { 'Content-Type': 'application/json', 'X-Semantier-CSRF': '1' })
      },
      body: body === undefined ? undefined : JSON.stringify(body)
    })

    if (!response.ok) {
      const error = (await response.json().catch(() => ({}))) as { detail?: unknown }
      throw new Error(
        typeof error.detail === 'string' ? error.detail : `Tender Workspace request failed (${response.status}).`
      )
    }

    await authorize()

    return response
  }

  const tender = (path: string, method: string, body?: unknown) =>
    tenderWorkspaceOperation(
      path,
      method,
      body,
      { scope, authorize, cloud },
      {
        equal: equalJson,
        newRequestId: () => crypto.randomUUID(),
        readExport: encodeBytes
      }
    )

  const method = (options.method ?? 'GET').toUpperCase()

  if (target.pathname === tenderPluginPath + '/prepared-source' && method === 'POST') {
    return readTenderPreparedSource(
      address,
      options.body,
      tender,
      async (_scope, session, source) => {
        if (!/^governed-source:[A-Za-z0-9_-]+$/.test(source.sourceIdentityRef)) {
          throw new Error('A pinned prepared source is required.')
        }

        const response = await cloud(
          '/api/contextgraph/source-documents/' +
            encodeURIComponent(source.sourceIdentityRef) +
            '/content?representation=original',
          session
        )

        const { content_hash, content_base64 } = await encodeBytes(response)
        const mediaType = response.headers.get('content-type')?.split(';')[0].trim()

        if (content_hash !== source.sourceHash || mediaType !== source.mediaType) {
          throw new Error('The prepared source bytes do not match the document revision.')
        }

        return content_base64
      },
      scope
    )
  }

  return tender(address, method, options.body)
}
