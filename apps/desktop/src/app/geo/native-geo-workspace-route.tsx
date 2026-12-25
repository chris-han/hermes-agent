import { useStore } from '@nanostores/react'
import { type ComponentType, lazy, Suspense, useEffect, useMemo, useState } from 'react'
import { loadWorkspaceGeo } from 'virtual:semantier-workspace-geo'

import { hermesApiAs } from '@/api/client'
import type { createTaskPanes } from '@/components/pane-shell/task-panes'
import { useI18n } from '@/i18n'
import { getRendererHost } from '@/renderer-host'
import { $connection } from '@/store/session'

import { hostedProjectOwnerPath } from '../../../../shared/src/hosted-project-transport'

type View = {
  panes: ReturnType<typeof createTaskPanes>
  signedScope: string
  request: (path: string, init?: RequestInit) => Promise<Response>
}
export type NativeGeoWorkspaceLoader = () => Promise<{ NativeGeoWorkbenchView: ComponentType<View> }>

const Shared = loadWorkspaceGeo ? lazy(async () => ({ default: (await loadWorkspaceGeo!()).NativeGeoWorkbenchView })) : null

export function NativeGeoWorkspaceRoute() {
  const connection = useStore($connection)
  const { locale } = useI18n()
  const zh = locale.startsWith('zh')
  const panes = getRendererHost()?.workspaceTaskPanes
  const [epoch, refresh] = useState(0)

  useEffect(() => window.hermesDesktop?.workspace?.onIdentityChanged?.(() => refresh(n => n + 1)), [])
  const port = useMemo(() => {
    if (connection?.transport !== 'semantier-workspace-http' || !connection.connectionId ||
        (connection.profile && connection.profile !== 'default')) {return null}
    const scope = connection.workspaceScope
    if (!scope?.userId || !scope.workspaceId || !scope.organizationId) {return null}
    const signedScope = JSON.stringify([scope.userId, scope.workspaceId, scope.organizationId])
    const owner = { connectionId: connection.connectionId, profile: 'default' }
    const request: View['request'] = async (resource, init = {}) => {
      const check = () => {
        init.signal?.throwIfAborted()
        if ($connection.get() !== connection) {throw Error('Workspace changed')}
      }
      check()
      if (!resource.startsWith('/api/semantier-proxy/api/geo/')) {throw Error('Invalid GEO path')}
      const path = resource.slice('/api/semantier-proxy'.length)
      const method = init.method ?? 'GET'
      const body = typeof init.body === 'string' ? JSON.parse(init.body) : undefined
      if ((method !== 'GET' && method !== 'POST') || hostedProjectOwnerPath(path, method, body) !== resource) {
        throw Error('Unsupported GEO operation')
      }
      const result = await hermesApiAs<unknown>(owner, { path, method, body, workspaceScope: scope })
      check()
      if (path.startsWith('/api/geo/reviews/')) {
        const doc = result as { bytes: ArrayBuffer; contentType: string }
        if (doc.contentType !== 'text/markdown' || !(doc.bytes instanceof ArrayBuffer)) {throw Error('Invalid review document')}
        return new Response(doc.bytes, { headers: { 'content-type': doc.contentType } })
      }
      return Response.json(result)
    }
    return { key: JSON.stringify([connection.connectionId, connection.baseUrl, signedScope, epoch]), signedScope, request }
  }, [connection, epoch])

  if (!port || !Shared || !panes) {
    return <p role="alert">{zh ? '请连接已授权的司序云工作区。' : 'Connect an authorized Semantier Cloud Workspace.'}</p>
  }
  return <Suspense fallback={<p role="status">{zh ? '正在打开 GEO…' : 'Opening GEO…'}</p>}>
    <Shared key={port.key} signedScope={port.signedScope} request={port.request} panes={panes}/>
  </Suspense>
}
