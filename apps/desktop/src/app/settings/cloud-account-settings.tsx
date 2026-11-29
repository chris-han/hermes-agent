import { useEffect, useState } from 'react'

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
        <DisplayNameForm initialName={identity.user?.name ?? ''} key={JSON.stringify(scope)} scope={scope} />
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
