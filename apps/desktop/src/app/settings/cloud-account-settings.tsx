import { useEffect, useState } from 'react'

import { CloudAccountDialog } from '@/app/chat/sidebar/cloud-account-dialog'
import { Button } from '@/components/ui/button'
import { Input } from '@/components/ui/input'
import { useI18n } from '@/i18n'
import {
  DEFAULT_SEMANTIER_WORKSPACE_ORIGIN as origin,
  workspaceAccountScope
} from '@/lib/semantier-workspace-connection'

import type { WorkspaceIdentity, WorkspaceScope } from '../../../electron/semantier-workspace-client'

import { SettingsContent } from './primitives'

export function CloudAccountSettings() {
  const api = window.hermesDesktop.workspace
  const { locale, t } = useI18n()
  const zh = locale.startsWith('zh')
  const [identity, setIdentity] = useState<WorkspaceIdentity | null>()
  const [failed, setFailed] = useState(false)
  const [linkProvider, setLinkProvider] = useState<'weixin' | 'weixin_pc'>()

  useEffect(() => {
    let revision = 0

    const refresh = async () => {
      const current = ++revision

      try {
        const next = await api?.identity(origin)

        if (current === revision) {
          setFailed(!next)
          setIdentity(next ?? null)
        }
      } catch {
        if (current === revision) {
          setFailed(true)
          setIdentity(null)
        }
      }
    }

    const unsubscribe = api?.onIdentityChanged?.(changedOrigin => {
      if (changedOrigin === origin) {
        void refresh()
      }
    })

    void refresh()

    return () => {
      ++revision
      unsubscribe?.()
    }
  }, [api])

  const scope = workspaceAccountScope(identity ?? null)

  return (
    <SettingsContent>
      {scope && api && identity ? (
        <>
          <DisplayNameForm initialName={identity.user?.name ?? ''} key={JSON.stringify(scope)} scope={scope} />
          {identity.protected_weixin_account_linking &&
            (identity.user?.password_login_name || identity.user?.weixin_linked) && (
              <div className="mt-4">
                {identity.user?.weixin_linked ? (
                  <span className="text-sm">{zh ? '微信 iLink 已绑定' : 'Weixin iLink linked'}</span>
                ) : (
                  <Button onClick={() => setLinkProvider('weixin')} variant="outline">
                    {zh ? '绑定微信 iLink' : 'Link Weixin iLink'}
                  </Button>
                )}
              </div>
            )}
          {identity.protected_weixin_pc_qr && (
            <div className="mt-4 flex flex-wrap items-center gap-2">
              <span className="text-sm">
                {identity.user?.weixin_pc_connection === 'online'
                  ? zh
                    ? '个人微信 PC 已连接'
                    : 'Personal Weixin PC connected'
                  : identity.user?.weixin_pc_linked
                    ? zh
                      ? '个人微信 PC 需要重新连接'
                      : 'Personal Weixin PC needs reconnection'
                    : zh
                      ? '个人微信 PC 未绑定'
                      : 'Personal Weixin PC is unlinked'}
              </span>
              {identity.user?.weixin_pc_connection !== 'online' && (
                <Button onClick={() => setLinkProvider('weixin_pc')} variant="outline">
                  {identity.user?.weixin_pc_linked
                    ? zh
                      ? '重新连接个人微信'
                      : 'Reconnect personal Weixin'
                    : zh
                      ? '连接个人微信'
                      : 'Connect personal Weixin'}
                </Button>
              )}
            </div>
          )}
          {linkProvider && (
            <CloudAccountDialog api={api} linkProvider={linkProvider} onClose={() => setLinkProvider(undefined)} />
          )}
        </>
      ) : identity === undefined ? (
        <p role="status">{t.common.loading}</p>
      ) : (
        <p role={failed ? 'alert' : undefined}>
          {failed
            ? zh
              ? '暂时无法读取 Cloud 账号。'
              : 'Could not load the Cloud account.'
            : zh
              ? '请先从侧栏登录 Semantier Cloud。'
              : 'Sign in to Semantier Cloud from the sidebar.'}
        </p>
      )}
    </SettingsContent>
  )
}

function DisplayNameForm({ scope, initialName }: { scope: WorkspaceScope; initialName: string }) {
  const { locale } = useI18n()
  const zh = locale.startsWith('zh')
  const [savedName, setSavedName] = useState(initialName)
  const [name, setName] = useState(initialName)
  const [state, setState] = useState<'idle' | 'saving' | 'saved' | 'failed'>('idle')
  const busy = state === 'saving'

  const save = async () => {
    const api = window.hermesDesktop.workspace

    if (busy || !api || !name.trim() || name.trim() === savedName) {
      return
    }
    setState('saving')

    try {
      const identity = await api.saveAccount(origin, scope, name.trim())
      const confirmed = identity.user?.name ?? ''

      setSavedName(confirmed)
      setName(confirmed)
      setState('saved')
    } catch {
      setState('failed')
    }
  }

  return (
    <form
      className="grid max-w-md gap-3"
      onSubmit={event => {
        event.preventDefault()
        void save()
      }}
    >
      <label className="grid gap-1 text-sm">
        {zh ? '显示名称' : 'Display name'}
        <Input
          disabled={busy}
          maxLength={120}
          onChange={event => {
            setName(event.target.value)
            setState('idle')
          }}
          required
          value={name}
        />
      </label>
      <Button className="justify-self-start" disabled={busy || !name.trim() || name.trim() === savedName} type="submit">
        {busy ? (zh ? '保存中…' : 'Saving…') : zh ? '保存' : 'Save'}
      </Button>
      {state === 'saved' && (
        <p className="text-sm" role="status">
          {zh ? '显示名称已保存。' : 'Display name saved.'}
        </p>
      )}
      {state === 'failed' && (
        <p className="text-sm text-destructive" role="alert">
          {zh ? '无法保存显示名称，请重试。' : 'Could not save your display name. Try again.'}
        </p>
      )}
    </form>
  )
}
