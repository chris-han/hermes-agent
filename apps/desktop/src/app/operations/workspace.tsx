import { useStore } from '@nanostores/react'
import { lazy, Suspense, useCallback, useMemo, useState } from 'react'
import { useNavigate } from 'react-router'

import { hermesApiAs } from '@/api/client'
import type { BrowserWorkspaceRouteProps } from '@/browser-main'
import { revealTaskPane } from '@/components/pane-shell/reveal-task-pane'
import { useI18n } from '@/i18n'
import { getRendererHost } from '@/renderer-host'
import { $connection } from '@/store/session'

import { OperationsPreviewChatComposer } from '../contrib/operations-preview-chat-composer'
import { $operationsPreviewChatRail, $operationsPreviewInspectorRail, bindOperationsPreviewChatMenu, useOperationsChatRail } from '../contrib/operations-preview-rail'
import { signedOperationsTaskChat } from '../contrib/operations-task-chat'
import { NATIVE_OPERATIONS_ROUTE } from '../routes'

import { OperationsDemoControl, readDemoOffer } from './demo'
import { desktopOperationsOwner, desktopOperationsScope } from './navigation'

const revealInspector = () => { revealTaskPane('inspector') }

export function SignedWorkspaceOperations({ search, scope, controls }: { search: string; scope: string; controls: HTMLDivElement | null }) {
  const { locale } = useI18n()
  const navigate = useNavigate()
  const inspector = useStore($operationsPreviewInspectorRail)
  const chatRail = useStore($operationsPreviewChatRail)
  const { revealOperationsPreviewChat, dismissOperationsPreviewChat } = useOperationsChatRail(true)
  const load = getRendererHost()?.nativeWorkspaceOperations
  const [demo, setDemo] = useState<ReturnType<typeof readDemoOffer>>(null)
  const [revision, refresh] = useState(0)

  const SharedOperations = useMemo(() => load
    ? lazy(async () => ({ default: (await load()).NativeOperationsReadView }))
    : null, [load])

  const read = useCallback<NonNullable<BrowserWorkspaceRouteProps['operationsRead']>>(async (target, signal) => {
    signal?.throwIfAborted()
    const owner = $connection.get()

    if (desktopOperationsOwner(owner, Boolean(load)) !== 'workspace' ||
        !owner?.connectionId || desktopOperationsScope(owner) !== scope) {
      throw new Error('The signed Operations owner changed.')
    }

    if (typeof target === 'object' && 'agentScopeRef' in target) {throw new Error('Local Profile read is not a signed Workspace operation.')}

    const path = target === 'tasks' ? '/api/work-items?limit=25' : target === 'monitoring' ? '/api/scheduled-work'
      : target === 'agents' ? '/api/work-agent-scopes' : '/api/work-items/' + encodeURIComponent(target.workId) + (target.receipt ? '/operations-receipt' : '')

    const payload = await hermesApiAs<unknown>({ connectionId: owner.connectionId, profile: 'default' }, { path })
    signal?.throwIfAborted()

    if (desktopOperationsScope($connection.get()) !== scope) {
      throw new Error('The signed Operations owner changed.')
    }

    if (target === 'tasks') {setDemo(readDemoOffer(payload, owner.baseUrl))}

    return payload
  }, [load, scope])

  const chat = useMemo<BrowserWorkspaceRouteProps['operationsTaskChat']>(() => {
    const host = getRendererHost()
    const port = host?.workspace
    const send = port?.send

    if (!host || !port || !send) {return}

    const exactOwner = (sessionId: string, signal: AbortSignal) => {
      signal.throwIfAborted()
      const owner = $connection.get()

      if (host !== getRendererHost() || !/^[A-Za-z0-9_.:-]{1,128}$/.test(sessionId) ||
          desktopOperationsOwner(owner, Boolean(load)) !== 'workspace' ||
          !owner?.workspaceScope || desktopOperationsScope(owner) !== scope || owner.profile !== 'default') {
        throw new Error('The original signed Chat or Workspace changed.')
      }

      return { origin: owner.baseUrl, scope: owner.workspaceScope }
    }

    return signedOperationsTaskChat(port, exactOwner)
  }, [load, scope])

  async function runDemo(id: string) {
    const owner = $connection.get()

    if (!owner?.connectionId || owner.profile !== 'default' || desktopOperationsScope(owner) !== scope ||
        desktopOperationsOwner(owner, Boolean(load)) !== 'workspace' || !demo?.ready || demo.id !== id) {
      throw new Error('The signed Operations owner changed.')
    }

    await hermesApiAs({ connectionId: owner.connectionId, profile: 'default' },
      { method: 'POST', path: '/api/work-items/' + id + '/operations-demo' })

    if (desktopOperationsScope($connection.get()) !== scope) {throw new Error('The signed Operations owner changed.')}
  }

  if (!SharedOperations) {return null}

  return <section className="flex h-full min-h-0 min-w-0 flex-col" data-operations-owner="workspace">
    {demo && <OperationsDemoControl key={demo.id} offer={demo} refresh={() => refresh(count => count + 1)}
      run={runDemo} zh={locale.startsWith('zh')} />}
    <Suspense fallback={<p className="p-4 text-sm text-muted-foreground" role="status">
      {locale.startsWith('zh') ? '正在加载工作区运营…' : 'Loading Workspace Operations…'}
    </p>}>
      <SharedOperations
        bindOperationsPreviewChatMenu={bindOperationsPreviewChatMenu}
        dismissOperationsPreviewChat={dismissOperationsPreviewChat}
        key={revision}
        navigate={(path, replace) => navigate(path, { replace })}
        onSearchChange={(next, replace) => navigate(NATIVE_OPERATIONS_ROUTE + next, { replace })}
        operationsLocale={locale}
        operationsPreviewChatRail={chatRail}
        operationsPreviewInspectorRail={inspector}
        operationsPreviewRail={controls}
        operationsRead={read}
        operationsTaskChat={demo ? undefined : chat}
        OperationsTaskComposer={demo ? undefined : OperationsPreviewChatComposer}
        revealOperationsPreviewChat={revealOperationsPreviewChat}
        revealOperationsPreviewInspector={revealInspector}
        search={search}
      />
    </Suspense>
  </section>
}
