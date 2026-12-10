import { useCallback, useEffect, useRef, useState } from 'react'
import { useNavigate } from 'react-router'

import { SETTINGS_ROUTE } from '@/app/routes'
import { AsimovIconMenu } from '@/components/asimov/asimov-icon-menu'
import { AvatarChip } from '@/components/ui/avatar-chip'
import { Button } from '@/components/ui/button'
import { Codicon } from '@/components/ui/codicon'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuItem,
  DropdownMenuLabel,
  DropdownMenuSeparator,
  DropdownMenuSub,
  DropdownMenuSubContent,
  DropdownMenuSubTrigger,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { Tip } from '@/components/ui/tooltip'
import { useI18n } from '@/i18n'
import { semantierWorkspaceCopy } from '@/i18n/semantier-workspace'
import { UserCircle } from '@/lib/icons'
import {
  DEFAULT_SEMANTIER_WORKSPACE_ORIGIN as origin,
  workspaceAccountScope
} from '@/lib/semantier-workspace-connection'
import { $previewTabs, closeRightRailTab, openBrowserTab, openPreview } from '@/store/preview'

import type { WorkspaceIdentity } from '../../../../electron/semantier-workspace-client'

import { CloudAccountDialog } from './cloud-account-dialog'

export function SidebarAccountMenu({
  collapsed,
  onEditAgent,
  statusbar = false,
  settingsItems = []
}: {
  collapsed: boolean
  onEditAgent?: () => void
  statusbar?: boolean
  settingsItems?: Array<{ id: string; label: string; to: string }>
}) {
  const { locale, t } = useI18n()
  const navigate = useNavigate()
  const copy = semantierWorkspaceCopy(locale)
  const zh = locale.startsWith('zh')
  const signIn = zh ? '登录' : 'Sign in'
  const editAccount = zh ? '编辑用户账号' : 'Edit user account'
  const editAgent = zh ? '编辑智能体配置' : 'Edit agent profile'
  const api = window.hermesDesktop.workspace
  const [identity, setIdentity] = useState<WorkspaceIdentity | null>(null)
  const [identityCheck, setIdentityCheck] = useState<'checking' | 'resolved' | 'unavailable'>(
    api ? 'checking' : 'unavailable'
  )
  const [dialog, setDialog] = useState(false)
  const [busy, setBusy] = useState(false)
  const [failedImage, setFailedImage] = useState<string>()
  const [error, setError] = useState('')
  const accountTrigger = useRef<HTMLButtonElement>(null)
  const revision = useRef(0)
  const mounted = useRef(false)

  const refresh = useCallback(() => {
    const current = ++revision.current

    return api
      ?.identity(origin)
      .then(value => {
        if (current === revision.current) {
          setIdentity(value.authenticated ? value : null)
          setIdentityCheck('resolved')

          if (!value.authenticated) {
            for (const tab of $previewTabs.get().filter(item => item.target.workspaceOrigin === origin)) {
              closeRightRailTab(tab.id)
            }
          }
        }
      })
      .catch(() => {
        if (current === revision.current) {
          setIdentity(null)
          setIdentityCheck('unavailable')
        }
      })
  }, [api])

  const closeDialog = useCallback(() => {
    setDialog(false)
    void refresh()
  }, [refresh])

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
        setIdentityCheck('checking')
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
      if (mounted.current) {
        setError(failure)
      }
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
  const openSignIn = () => setDialog(true)
  const photo = user?.avatar_url && /^https:\/\//i.test(user.avatar_url) ? user.avatar_url : undefined
  const hasAvatar = Boolean((photo && photo !== failedImage) || user?.name?.trim())

  const scope = workspaceAccountScope(identity)

  const accountTooltip = identity?.authenticated
    ? name
    : identityCheck === 'checking'
      ? copy.checking
      : identityCheck === 'unavailable'
        ? zh
          ? '账户状态不可用'
          : 'Account unavailable'
        : zh
          ? locale === 'zh-hant'
            ? '請登入'
            : '请登录'
          : 'Sign in'

  const accountDialog =
    dialog && api ? (
      <CloudAccountDialog
        api={api}
        onClose={closeDialog}
        restoreFocus={statusbar ? () => accountTrigger.current?.focus() : undefined}
      />
    ) : null

  if (statusbar) {
    return (
      <div className="grid h-full shrink-0 place-items-center" data-sidebar-account="">
        <DropdownMenu>
          <Tip boundary="viewport" delayDuration={0} label={accountTooltip}>
            <DropdownMenuTrigger asChild>
              <Button
                aria-label={user ? `${zh ? '用户账户' : 'User account'}: ${name}` : zh ? '账号菜单' : 'Account menu'}
                className={
                  !hasAvatar ? 'group size-7 rounded-full bg-transparent' : 'size-7 rounded-full bg-transparent'
                }
                data-authenticated={identity?.authenticated === true ? 'true' : undefined}
                data-icon-face={hasAvatar ? 'avatar' : 'compact'}
                ref={accountTrigger}
                size="icon-sm"
                type="button"
                variant="utility"
              >
                {hasAvatar ? (
                  <AvatarChip
                    aria-hidden
                    className="asimov-identity-face size-6 overflow-hidden rounded-full"
                    name={user?.name || ''}
                  >
                    {photo && photo !== failedImage ? (
                      <img
                        alt=""
                        className="size-full object-cover"
                        onError={() => setFailedImage(photo)}
                        referrerPolicy="no-referrer"
                        src={photo}
                      />
                    ) : undefined}
                  </AvatarChip>
                ) : (
                  <span aria-hidden className="inline-grid size-6 shrink-0 place-items-center">
                    <UserCircle className="size-3.5 text-(--ui-text-tertiary) group-hover:text-(--ui-text-primary) group-data-[state=open]:text-(--ui-text-primary)" />
                  </span>
                )}
              </Button>
            </DropdownMenuTrigger>
          </Tip>
          <DropdownMenuContent align="start" className="w-56" side="top">
            <DropdownMenuSub>
              <DropdownMenuSubTrigger>{zh ? '用户账户' : 'User account'}</DropdownMenuSubTrigger>
              <DropdownMenuSubContent className="w-56">
                <DropdownMenuLabel className="max-w-52 truncate">{name}</DropdownMenuLabel>
                {user ? (
                  <>
                    <DropdownMenuItem
                      disabled={!scope || busy}
                      onSelect={() => navigate(`${SETTINGS_ROUTE}?tab=vault&page=cloud-account`)}
                    >
                      {editAccount}
                    </DropdownMenuItem>
                    <DropdownMenuItem
                      disabled={!scope || busy || !api}
                      onSelect={() => {
                        if (scope && api) {
                          void run(async () => {
                            const workspacePartition = await api.openWorkspace(origin, scope)
                            openPreview({
                              kind: 'url',
                              label: zh ? '云工作区' : 'Cloud Workspace',
                              source: new URL('/tasks', origin).href,
                              url: new URL('/tasks', origin).href,
                              workspaceOrigin: origin,
                              workspacePartition
                            })
                            openBrowserTab()
                          })
                        }
                      }}
                    >
                      {zh ? '打开云工作区' : 'Open Cloud Workspace'}
                    </DropdownMenuItem>
                    <DropdownMenuSeparator />
                    <DropdownMenuItem
                      disabled={busy || !api}
                      onSelect={() => {
                        setIdentity(null)

                        if (api) {
                          void run(() => api.logout(origin))
                        }
                      }}
                    >
                      {copy.signOut}
                    </DropdownMenuItem>
                  </>
                ) : (
                  <DropdownMenuItem disabled={busy || !api} onSelect={openSignIn}>
                    {signIn}
                  </DropdownMenuItem>
                )}
              </DropdownMenuSubContent>
            </DropdownMenuSub>
            <DropdownMenuSub>
              <DropdownMenuSubTrigger>{zh ? '设置' : 'Settings'}</DropdownMenuSubTrigger>
              <DropdownMenuSubContent className="w-56">
                {settingsItems
                  .filter(item => item.id !== 'billing')
                  .map(item => (
                    <DropdownMenuItem key={item.id} onSelect={() => navigate(item.to)}>
                      {item.label}
                    </DropdownMenuItem>
                  ))}
              </DropdownMenuSubContent>
            </DropdownMenuSub>
            {user &&
              settingsItems
                .filter(item => item.id === 'billing')
                .map(item => (
                  <DropdownMenuItem key={item.id} onSelect={() => navigate(item.to)}>
                    {item.label}
                  </DropdownMenuItem>
                ))}
          </DropdownMenuContent>
        </DropdownMenu>
        {accountDialog}
        {error && (
          <span className="sr-only" role="alert">
            {error}
          </span>
        )}
        {busy && (
          <span className="sr-only" role="status">
            {t.common.loading}
          </span>
        )}
      </div>
    )
  }

  return (
    <div
      className={
        statusbar
          ? 'grid h-full shrink-0 place-items-center'
          : collapsed
            ? 'grid shrink-0 place-items-center pb-1'
            : 'shrink-0 px-2 pb-1'
      }
      data-sidebar-account=""
    >
      <div className={collapsed ? undefined : 'flex min-w-0 items-center'}>
        <AsimovIconMenu
          align="start"
          compact
          icon={
            <>
              {(photo && photo !== failedImage) || user?.name?.trim() ? (
                <AvatarChip aria-hidden className="size-6 overflow-hidden rounded-full" name={user?.name || ''}>
                  {photo && photo !== failedImage ? (
                    <img
                      alt=""
                      className="size-full object-cover"
                      onError={() => setFailedImage(photo)}
                      referrerPolicy="no-referrer"
                      src={photo}
                    />
                  ) : undefined}
                </AvatarChip>
              ) : (
                <span aria-hidden className="inline-grid size-6 shrink-0 place-items-center">
                  <Codicon name="account" size={20} />
                </span>
              )}
              {!collapsed && user && <span className="truncate">{label}</span>}
            </>
          }
          label={user || collapsed ? label : zh ? '账号菜单' : 'Account menu'}
          triggerClassName={
            statusbar
              ? 'size-7 px-0'
              : collapsed
                ? 'h-9 w-7 px-0'
                : user
                  ? 'h-8 w-full justify-start gap-2 px-1'
                  : 'size-8 shrink-0'
          }
        >
          {user ? (
            <>
              <DropdownMenuItem
                disabled={!scope || busy || !api}
                onSelect={() => {
                  if (scope && api) {
                    void run(async () => {
                      const workspacePartition = await api.openWorkspace(origin, scope)

                      openPreview({
                        kind: 'url',
                        label: zh ? '云工作区' : 'Cloud Workspace',
                        source: new URL('/tasks', origin).href,
                        url: new URL('/tasks', origin).href,
                        workspaceOrigin: origin,
                        workspacePartition
                      })
                      openBrowserTab()
                    })
                  }
                }}
              >
                {zh ? '打开云工作区' : 'Open Cloud Workspace'}
              </DropdownMenuItem>
              <DropdownMenuItem
                disabled={!scope || busy}
                onSelect={() => navigate(`${SETTINGS_ROUTE}?tab=vault&page=cloud-account`)}
              >
                {editAccount}
              </DropdownMenuItem>
            </>
          ) : (
            <DropdownMenuItem disabled={busy || !api} onSelect={openSignIn}>
              {signIn}
            </DropdownMenuItem>
          )}
          <DropdownMenuItem disabled={!onEditAgent} onSelect={onEditAgent}>
            {editAgent}
          </DropdownMenuItem>
          {user && (
            <>
              <DropdownMenuSeparator />
              <DropdownMenuItem
                disabled={busy || !api}
                onSelect={() => {
                  setIdentity(null)

                  if (api) {
                    void run(() => api.logout(origin))
                  }
                }}
              >
                {copy.signOut}
              </DropdownMenuItem>
            </>
          )}
        </AsimovIconMenu>
        {!collapsed && !user && (
          <button
            className="h-8 rounded px-1 text-sm hover:bg-(--ui-control-active-background) focus-visible:outline-(--ui-focus-ring)"
            disabled={busy || !api}
            onClick={openSignIn}
            type="button"
          >
            {label}
          </button>
        )}
      </div>
      {accountDialog}
      {error && (
        <span className={collapsed ? 'sr-only' : 'block text-xs text-destructive'} role="alert">
          {error}
        </span>
      )}
      {busy && (
        <span className="sr-only" role="status">
          {t.common.loading}
        </span>
      )}
    </div>
  )
}
