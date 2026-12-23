import { useStore } from '@nanostores/react'
import { lazy, Suspense, useCallback, useMemo } from 'react'
import { useNavigate } from 'react-router'

import { hermesApiAs } from '@/api/client'
import type { BrowserWorkspaceRouteProps } from '@/browser-main'
import { revealTaskPane } from '@/components/pane-shell/reveal-task-pane'
import { useI18n } from '@/i18n'
import { getRendererHost } from '@/renderer-host'
import { $connection } from '@/store/session'

import { $operationsPreviewInspectorRail, $operationsPreviewRail } from '../contrib/operations-preview-rail'
import { NATIVE_OPERATIONS_ROUTE } from '../routes'

import { desktopOperationsOwner, desktopOperationsScope } from './navigation'

const revealInspector = () => { revealTaskPane('inspector') }

export function SignedWorkspaceOperations({ search, scope }: { search: string; scope: string }) {
  const { locale } = useI18n()
  const navigate = useNavigate()
  const rail = useStore($operationsPreviewRail)
  const inspector = useStore($operationsPreviewInspectorRail)
  const load = getRendererHost()?.nativeWorkspaceOperations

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

    const path = target === 'tasks' ? '/api/work-items?limit=25' : target === 'monitoring' ? '/api/scheduled-work'
      : '/api/work-items/' + encodeURIComponent(target.workId)

    const payload = await hermesApiAs<unknown>({ connectionId: owner.connectionId, profile: 'default' }, { path })
    signal?.throwIfAborted()

    if (desktopOperationsScope($connection.get()) !== scope) {
      throw new Error('The signed Operations owner changed.')
    }

    return payload
  }, [load, scope])

  if (!SharedOperations) {return null}

  return <section className="flex h-full min-h-0 min-w-0 flex-col" data-operations-owner="workspace">
    <Suspense fallback={<p className="p-4 text-sm text-muted-foreground" role="status">
      {locale.startsWith('zh') ? '正在加载工作区运营…' : 'Loading Workspace Operations…'}
    </p>}>
      <SharedOperations
        navigate={(path, replace) => navigate(path, { replace })}
        onSearchChange={(next, replace) => navigate(NATIVE_OPERATIONS_ROUTE + next, { replace })}
        operationsLocale={locale}
        operationsPreviewInspectorRail={inspector}
        operationsPreviewRail={rail}
        operationsRead={read}
        revealOperationsPreviewInspector={revealInspector}
        search={search}
      />
    </Suspense>
  </section>
}
