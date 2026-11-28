import { useCallback, useEffect, useRef, useState } from 'react'

import { AsimovIconMenu } from '@/components/asimov/asimov-icon-menu'
import { AvatarChip } from '@/components/ui/avatar-chip'
import { Codicon } from '@/components/ui/codicon'
import { DropdownMenuItem, DropdownMenuSeparator } from '@/components/ui/dropdown-menu'
import { useI18n } from '@/i18n'
import { semantierWorkspaceCopy } from '@/i18n/semantier-workspace'
import { authenticateWorkspace, DEFAULT_SEMANTIER_WORKSPACE_ORIGIN as origin } from '@/lib/semantier-workspace-connection'

import type { WorkspaceIdentity } from '../../../../electron/semantier-workspace-client'

export function SidebarAccountMenu({ collapsed, onEditAgent }: {
  collapsed: boolean
  onEditAgent?: () => void
}) {
  const { locale, t } = useI18n()
  const copy = semantierWorkspaceCopy(locale)
  const zh = locale.startsWith('zh')
  const signIn = zh ? '登录' : 'Sign in'
  const editAccount = zh ? '编辑用户账号' : 'Edit user account'
  const editAgent = zh ? '编辑智能体配置' : 'Edit agent profile'
  const api = window.hermesDesktop.workspace
  const [identity, setIdentity] = useState<WorkspaceIdentity | null>(null)
  const [busy, setBusy] = useState(false)
  const [failedImage, setFailedImage] = useState<string>()
  const [error, setError] = useState('')
  const revision = useRef(0)
  const mounted = useRef(false)

  const refresh = useCallback(() => {
    const current = ++revision.current

    return api?.identity(origin).then(value => {
      if (current === revision.current) {setIdentity(value.authenticated ? value : null)}
    }).catch(() => {
      if (current === revision.current) {setIdentity(null)}
    })
  }, [api])

  const dispose = useCallback(() => {
    mounted.current = false
    ++revision.current
  }, [])

  // This ref tracks mount lifetime, independently of reactive state.
  // eslint-disable-next-line no-restricted-syntax
  useEffect(() => {
    mounted.current = true

    const unsubscribe = api?.onIdentityChanged?.(changedOrigin => {
      if (changedOrigin === origin) {
        setIdentity(null)
        void refresh()
      }
    })

    const onFocus = () => void refresh()
    window.addEventListener('focus', onFocus)
    void refresh()

    return () => {
      dispose()
      unsubscribe?.()
      window.removeEventListener('focus', onFocus)
    }
  }, [api, dispose, refresh])

  const run = async (action: () => Promise<unknown>, failure = copy.failed) => {
    setBusy(true)
    setError('')

    try {
      await action()
    } catch {
      if (mounted.current) {setError(failure)}
    } finally {
      if (mounted.current) {
        await refresh()
        setBusy(false)
      }
    }
  }

  const user = identity?.user
  const name = user?.name?.trim() || copy.signedIn
  const label = user ? name : zh ? '登录' : 'Login'
  const photo = user?.avatar_url && /^https:\/\//i.test(user.avatar_url) ? user.avatar_url : undefined

  const scope = user?.user_id && identity?.workspace?.id && identity.organization_id &&
    user.workspace_id === identity.workspace.id
    ? { userId: user.user_id, workspaceId: identity.workspace.id, organizationId: identity.organization_id }
    : null

  return (
    <div className={collapsed ? 'grid shrink-0 place-items-center pb-1' : 'shrink-0 px-2 pb-1'} data-sidebar-account="">
      <AsimovIconMenu
        align="start"
        compact
        icon={<>
          <AvatarChip aria-hidden className="size-6 overflow-hidden rounded-full" name={user?.name || ''}>
            {photo && photo !== failedImage
              ? <img alt="" className="size-full object-cover" onError={() => setFailedImage(photo)} referrerPolicy="no-referrer" src={photo} />
              : user?.name?.trim() ? undefined : <Codicon name="account" size={16} />}
          </AvatarChip>
          {!collapsed && <span className="truncate">{label}</span>}
        </>}
        label={label}
        triggerClassName={collapsed ? 'size-9' : 'h-8 w-full justify-start gap-2 px-1'}
      >
        {user ? (
          <DropdownMenuItem disabled={!scope || busy || !api?.editAccount} onSelect={() => {
            if (scope && api) {void run(() => api.editAccount(origin, scope), zh ? '无法打开用户账号设置。' : 'Could not open User Account settings.')}
          }}>{editAccount}</DropdownMenuItem>
        ) : (
          <DropdownMenuItem disabled={busy || !api} onSelect={() => void run(() =>
            authenticateWorkspace(origin, () => mounted.current)
          )}>{signIn}</DropdownMenuItem>
        )}
        <DropdownMenuItem disabled={!onEditAgent} onSelect={onEditAgent}>{editAgent}</DropdownMenuItem>
        {user && <>
          <DropdownMenuSeparator />
          <DropdownMenuItem disabled={busy || !api} onSelect={() => {
            setIdentity(null)

            if (api) {void run(() => api.logout(origin))}
          }}>{copy.signOut}</DropdownMenuItem>
        </>}
      </AsimovIconMenu>
      {error && <span className={collapsed ? 'sr-only' : 'block text-xs text-destructive'} role="alert">{error}</span>}
      {busy && <span className="sr-only" role="status">{t.common.loading}</span>}
    </div>
  )
}
