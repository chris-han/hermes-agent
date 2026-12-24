import { useStore } from '@nanostores/react'
import { lazy, Suspense, useCallback, useMemo, useRef } from 'react'
import { useNavigate } from 'react-router'

import { revealTaskPane } from '@/components/pane-shell/reveal-task-pane'
import { getProfiles } from '@/hermes'
import { useI18n } from '@/i18n'
import { $boardSlug, fetchBoard, fetchTask, kanbanConnectionScope } from '@/plugins/kanban/api'
import { getRendererHost } from '@/renderer-host'
import { $profileScope } from '@/store/profile'
import { $connection } from '@/store/session'

import { $operationsPreviewChatRail, $operationsPreviewInspectorRail, useOperationsChatRail } from '../contrib/operations-preview-rail'
import { NativeProfileOperationsMonitor } from '../cron'
import { NATIVE_OPERATIONS_ROUTE } from '../routes'

import { createLocalAgentRead } from './local-agent-scope'
import { desktopOperationsOwner, desktopOperationsScope, operationsSearch } from './navigation'

const nativeOwner = () => {
  const owner = $connection.get()

  return desktopOperationsOwner(owner, false) === 'native'
    ? JSON.stringify([desktopOperationsScope(owner, $profileScope.get()), kanbanConnectionScope(), $boardSlug.get()])
    : ''
}

const revealInspector = () => revealTaskPane('inspector')

export function LocalProfileOperations({ search, controls }: { search: string; controls: HTMLDivElement | null }) {
  const { locale } = useI18n()
  const navigate = useNavigate()
  const inspector = useStore($operationsPreviewInspectorRail)
  const chatRail = useStore($operationsPreviewChatRail)
  const { revealOperationsPreviewChat, dismissOperationsPreviewChat } = useOperationsChatRail(true)
  const connection = useStore($connection)
  const profileScope = useStore($profileScope)
  const board = useStore($boardSlug)
  const searchRef = useRef(search)
  // Exact current selection is read before and after asynchronous native data reads.
  searchRef.current = search
  const selected = () => new URLSearchParams(searchRef.current).get('agent-scope') ?? ''
  const owner = JSON.stringify([desktopOperationsScope(connection, profileScope), kanbanConnectionScope(), board])
  const load = getRendererHost()?.nativeWorkspaceOperations

  const SharedOperations = useMemo(() => load
    ? lazy(async () => ({ default: (await load()).NativeOperationsReadView }))
    : null, [load])

  const read = useMemo(() => createLocalAgentRead({
    owner, ownerNow: nativeOwner, selected,
    fetchProfiles: async () => (await getProfiles()).profiles,
    fetchBoard: () => fetchBoard(false),
    fetchTask,
    digest: bytes => crypto.subtle.digest('SHA-256', bytes),
  }), [owner])

  const changeSearch = useCallback((next: string, replace: boolean) =>
    navigate(NATIVE_OPERATIONS_ROUTE + next, { replace }), [navigate])

  const renderMonitor = useCallback((profile: string, destination: 'schedules' | 'execution-history') => {
    const scopedRef = new URLSearchParams(search).get('agent-scope')

    const assertOwner = async () => {
      if (nativeOwner() !== owner || !scopedRef || selected() !== scopedRef) {throw new Error('Native Operations owner changed.')}
      const { profiles } = await getProfiles()

      if (nativeOwner() !== owner || selected() !== scopedRef ||
          !profiles.some(row => !row.is_default && row.name === profile && row.name !== 'default'))
        {throw new Error('Native Profile is unavailable.')}
    }

    return <NativeProfileOperationsMonitor chooseJob={id => changeSearch(operationsSearch(search, destination, id), false)} destination={destination}
      ensureOwner={assertOwner} key={scopedRef}
      profile={profile}
      requestedJob={new URLSearchParams(search).get('job')}
      showHistory={id => changeSearch(operationsSearch(search, 'execution-history', id), false)} />
  }, [owner, search, changeSearch])

  if (!SharedOperations) {return <p role="status">{locale.startsWith('zh') ? '原生运营范围不可用。' : 'Native Operations scope is unavailable.'}</p>}

  return <Suspense fallback={<p role="status">{locale.startsWith('zh') ? '正在读取原生运营…' : 'Reading native Operations…'}</p>}>
    <SharedOperations dismissOperationsPreviewChat={dismissOperationsPreviewChat} navigate={(path, replace) => navigate(path, { replace })}
      onSearchChange={changeSearch} operationsLocale={locale} operationsLocalMonitor={renderMonitor}
      operationsNativeProfile operationsPreviewChatRail={chatRail} operationsPreviewInspectorRail={inspector}
      operationsPreviewRail={controls} operationsRead={read} revealOperationsPreviewChat={revealOperationsPreviewChat}
      revealOperationsPreviewInspector={revealInspector} search={search} />
  </Suspense>
}
