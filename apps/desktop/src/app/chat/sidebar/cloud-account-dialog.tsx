import { toDataURL } from 'qrcode'
import { useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { DEFAULT_SEMANTIER_WORKSPACE_ORIGIN as origin } from '@/lib/semantier-workspace-connection'

import type { WorkspaceIdentity, WorkspaceScope } from '../../../../electron/semantier-workspace-client'
import type { DesktopWorkspaceApi } from '../../../../electron/semantier-workspace-ipc'

export function CloudAccountDialog({ mode, identity, scope, api, onClose }: {
  mode: 'login' | 'edit'
  identity: WorkspaceIdentity | null
  scope: WorkspaceScope | null
  api: DesktopWorkspaceApi
  onClose: () => void
}) {
  const edit = mode === 'edit'
  const [name, setName] = useState(identity?.user?.name ?? '')
  const [login, setLogin] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [qr, setQr] = useState<{ state: string; image: string }>()

  const [resolution, setResolution] = useState<{
    handle: string
    action: 'switch_existing' | 'create_new_and_rebind'
  }>()

  const [scanned, setScanned] = useState(false)

  useEffect(() => {
    if (!qr) {return}

    let cancelled = false
    let timer: ReturnType<typeof setTimeout>

    const poll = async () => {
      try {
        const status = await api.weixinStatus(origin, qr.state)

        if (cancelled) {return}

        if (status.status === 'confirmed') {
          onClose()

          return
        }

        if (status.resolution && (status.status === 'existing_account_choice_required' || status.status === 'orphan_recovery_choice_required')) {
          setResolution({
            handle: status.resolution,
            action: status.status === 'existing_account_choice_required' ? 'switch_existing' : 'create_new_and_rebind'
          })
          setQr(undefined)

          return
        }

        if (status.status !== 'wait' && status.status !== 'scaned') {
          setError('The Weixin code expired or was rejected. Start a new code.')
          setQr(undefined)

          return
        }

        setScanned(status.status === 'scaned')
        timer = setTimeout(poll, 1000)
      } catch {
        if (!cancelled) {setQr(undefined); setError('Weixin sign-in status is unavailable.')}
      }
    }

    timer = setTimeout(poll, 1000)

    return () => {cancelled = true; clearTimeout(timer)}
  }, [api, onClose, qr])

  const run = async (action: () => Promise<void>, failure: string) => {
    setBusy(true)
    setError('')

    try {await action()} catch {setError(failure)} finally {setBusy(false)}
  }

  return (
    <Dialog onOpenChange={open => {if (!open && !busy) {onClose()}}} open>
      <DialogContent>
        <DialogHeader>
          <DialogTitle>{edit ? 'Edit user account' : 'Sign in to Semantier Cloud'}</DialogTitle>
          <DialogDescription>{edit ? 'Semantier Cloud account' : 'Use Weixin or your Cloud password.'}</DialogDescription>
        </DialogHeader>
        <form className="grid gap-3" onSubmit={event => {
          event.preventDefault()

          if (busy) {return}
          void run(async () => {
            if (edit && scope) {
              await api.saveAccount(origin, scope, name.trim())
            } else if (!edit) {
              setQr(undefined)
              setResolution(undefined)
              const signed = await api.passwordLogin(origin, login, password)

              if (!signed.authenticated) {throw new Error('Sign-in was not confirmed')}
            }

            setPassword('')
            onClose()
          }, edit ? 'Could not save your display name.' : 'Could not sign in with that login and password.')
        }}>
          {edit ? (
            <label className="grid gap-1 text-sm">Display name
              <Input disabled={busy} maxLength={120} onChange={event => setName(event.target.value)} required value={name} />
            </label>
          ) : (
            <>
              <label className="grid gap-1 text-sm">Login
                <Input autoComplete="username" disabled={busy} onChange={event => setLogin(event.target.value)} required value={login} />
              </label>
              <label className="grid gap-1 text-sm">Password
                <Input autoComplete="current-password" disabled={busy} onChange={event => setPassword(event.target.value)} required type="password" value={password} />
              </label>
            </>
          )}
          <Button disabled={busy || (edit && (!scope || !name.trim()))} type="submit">{edit ? 'Save' : 'Sign in with password'}</Button>
        </form>
        {edit && scope && (
          <Button disabled={busy} onClick={() => void run(
            () => api.openWorkspace(origin, scope),
            'Could not open Cloud Workspace.'
          )} variant="outline">Open Cloud Workspace</Button>
        )}
        {!edit && (
          <>
            <Button disabled={busy || !!qr} onClick={() => void run(async () => {
              setScanned(false)
              setResolution(undefined)
              const next = await api.startWeixin(origin)
              setQr({ state: next.state, image: await toDataURL(next.scanData) })
            }, 'Weixin sign-in is unavailable on this Cloud deployment.')} variant="outline">Sign in with Weixin</Button>
            {qr && <div className="grid justify-items-center gap-2">
              <img alt="Weixin sign-in QR code" className="size-40" src={qr.image} />
              <p role="status">{scanned ? 'Confirm sign-in in Weixin.' : 'Scan the code with Weixin.'}</p>
            </div>}
            {resolution && <div className="grid gap-2">
              <p>{resolution.action === 'switch_existing'
                ? 'This Weixin account is linked to an existing Cloud account.'
                : 'The old Cloud account is unavailable. You can create a new account and link Weixin to it.'}</p>
              <Button disabled={busy} onClick={() => void run(async () => {
                const signed = await api.resolveWeixin(origin, resolution.handle, resolution.action)

                if (!signed.authenticated) {throw new Error('Sign-in was not confirmed')}
                onClose()
              }, 'Could not resolve the Weixin account link.')} variant="outline">
                {resolution.action === 'switch_existing' ? 'Use existing account' : 'Create account and link Weixin'}
              </Button>
            </div>}
          </>
        )}
        {error && <p className="text-sm text-destructive" role="alert">{error}</p>}
      </DialogContent>
    </Dialog>
  )
}
