import { type FormEvent, useContext, useEffect, useId, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { DialogPortalContainerContext } from '@/components/ui/dialog-portal-context'
import { Input } from '@/components/ui/input'
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from '@/components/ui/select'
import { useI18n } from '@/i18n'
import { cloudAccountCopy, type CloudAccountCopy } from '@/i18n/cloud-account'
import { cn } from '@/lib/utils'

import {
  DEFAULT_SEMANTIER_WORKSPACE_ORIGIN, type ModelPreference, recommendedPreference, signedWorkspaceScope, type WeixinProvider
} from '../../../../electron/semantier-workspace-auth'
import type { WorkspaceIdentity } from '../../../../electron/semantier-workspace-client'
import type { DesktopWorkspaceApi } from '../../../../electron/semantier-workspace-ipc'

import { useWeixinSignIn } from './use-weixin-sign-in'

interface AccountProps {
  api: DesktopWorkspaceApi
  origin?: string
  onClose: () => void
  onSignedIn?: (identity: WorkspaceIdentity) => void
  restoreFocus?: () => void
  linkProvider?: WeixinProvider
}

function SignupModel({ api, origin, copy, preference, onChange }: {
  api: DesktopWorkspaceApi
  origin: string
  copy: CloudAccountCopy
  preference: string
  onChange: (id: string) => void
}) {
  const [models, setModels] = useState<ModelPreference[] | null>()

  useEffect(() => {
    let current = true
    void api.modelPreferences(origin).then(items => {
      if (current) {setModels(items)}
    }).catch(() => {if (current) {setModels(null)}})

    return () => {current = false}
  }, [api, origin])

  return (
    <div className="grid min-w-0 gap-1">
      <span className="text-sm">{copy.preference}</span>
      <Select onValueChange={onChange} value={preference}>
        <SelectTrigger aria-label={copy.preference} className="min-w-0 [&>span]:truncate">
          <SelectValue />
        </SelectTrigger>
        <SelectContent>
          <SelectItem value={recommendedPreference}>{copy.recommended}</SelectItem>
          {models?.map(({ id, label }) => <SelectItem key={id} value={id}>{label}</SelectItem>)}
        </SelectContent>
      </Select>
      <p className="text-xs text-muted-foreground">{models === null ? copy.preferencesUnavailable : copy.preferenceHint}</p>
    </div>
  )
}

function PasswordFields({ register, busy, copy }: { register: boolean; busy: boolean; copy: CloudAccountCopy }) {
  const loginHint = useId()
  const passwordHint = useId()
  const field = 'h-[44px] text-[16px]'

  return (
    <>
      <label className="grid min-w-0 gap-1 text-sm">{copy.login}
        <Input aria-describedby={register ? loginHint : undefined} autoComplete="username" autoFocus
          className={field} disabled={busy} name="login" required />
      </label>
      {register && <p className="text-xs text-muted-foreground" id={loginHint}>{copy.loginHint}</p>}
      <label className="grid min-w-0 gap-1 text-sm">{copy.password}
        <Input aria-describedby={register ? passwordHint : undefined} autoComplete={register ? 'new-password' : 'current-password'}
          className={field} disabled={busy} name="password" required type="password" />
      </label>
      {register && (
        <>
          <p className="text-xs text-muted-foreground" id={passwordHint}>{copy.passwordHint}</p>
          <label className="grid min-w-0 gap-1 text-sm">{copy.confirm}
            <Input autoComplete="new-password" className={field} disabled={busy} name="confirmation" required type="password" />
          </label>
        </>
      )}
    </>
  )
}

function usePasswordSignIn(api: DesktopWorkspaceApi, origin: string, copy: CloudAccountCopy, accept: (identity: WorkspaceIdentity) => void) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const pending = useRef<HTMLFormElement | null>(null)

  const submit = async (event: FormEvent<HTMLFormElement>, register: boolean, preference: string) => {
    event.preventDefault()
    event.stopPropagation()

    if (pending.current) {return}

    const form = event.currentTarget
    const fields = new FormData(form)
    const login = String(fields.get('login') ?? '').trim()
    const password = String(fields.get('password') ?? '')
    const confirmation = String(fields.get('confirmation') ?? '')

    if (register && password !== confirmation) {
      setError(copy.mismatch)
      form.querySelector<HTMLInputElement>('[name=confirmation]')?.focus()

      return
    }

    pending.current = form
    setBusy(true)
    setError('')

    try {
      const identity = register
        ? await api.passwordRegister(origin, login, password, confirmation, preference)
        : await api.passwordLogin(origin, login, password)

      if (!form.isConnected) {return}
      signedWorkspaceScope(identity)
      form.reset()
      accept(identity)
    } catch {
      if (form.isConnected) {setError(register ? copy.signupFailed : copy.refused)}
    } finally {
      pending.current = null
      setBusy(false)
    }
  }

  return { busy, error, clearError: () => setError(''), submit }
}

function QrPanel({ flow, copy, preference, link }: {
  flow: ReturnType<typeof useWeixinSignIn>
  copy: CloudAccountCopy
  preference?: string
  link: boolean
}) {
  const { qr, reset, resolve, start } = flow

  if (!qr) {return null}
  const switchAccount = qr.choice === 'switch_existing'

  return (
    <div className="grid min-w-0 gap-3">
      {qr.error ? (
        <p className="text-sm text-destructive" role="alert">{qr.error}</p>
      ) : qr.choice ? (
        <>
          <p className="text-sm" role="status">{switchAccount ? copy.switchExplanation : copy.createExplanation}</p>
          <Button loading={qr.resolving} onClick={() => void resolve()} type="button">
            {switchAccount ? copy.switchAccount : copy.rebind}
          </Button>
        </>
      ) : (
        <div className="grid min-w-0 justify-items-center gap-2 text-center">
          {qr.image && <img alt={copy.image} className="aspect-square w-48 max-w-full object-contain" onError={flow.imageFailed} src={qr.image} />}
          <p className="text-sm" role="status">{qr.scanned ? copy.scanned : qr.image ? copy.scan : copy.preparing}</p>
        </div>
      )}
      {(qr.error || (qr.image && !qr.choice)) && (
        <Button onClick={() => void start(qr.provider, preference)} type="button" variant={qr.error ? 'default' : 'outline'}>{copy.refresh}</Button>
      )}
      {!link && <Button disabled={qr.resolving} onClick={reset} type="button" variant="text">{copy.change}</Button>}
    </div>
  )
}

export function CloudAccountDialog({
  api, origin = DEFAULT_SEMANTIER_WORKSPACE_ORIGIN, onClose, onSignedIn, linkProvider, restoreFocus
}: AccountProps) {
  const { locale } = useI18n()
  const copy = cloudAccountCopy(locale)
  const [availability, setMethods] = useState<{ origin: string; password?: boolean; pc: boolean }>()
  const methods = availability?.origin === origin ? availability : undefined
  const password = !linkProvider && methods?.password === true
  const [register, setRegister] = useState(false)
  const [preference, setPreference] = useState(recommendedPreference)
  const accept = onSignedIn ?? onClose
  const { busy, error, clearError, submit } = usePasswordSignIn(api, origin, copy, accept)
  const flow = useWeixinSignIn(api, origin, copy, accept, linkProvider)
  const locked = busy || flow.qr?.resolving
  const nested = useContext(DialogPortalContainerContext) !== null

  useEffect(() => {
    if (linkProvider) {return}
    let disposed = false
    void api.identity(origin).then(identity => {
      if (disposed) {return}
      const password = typeof identity.password_login_enabled === 'boolean' ? identity.password_login_enabled : undefined
      setMethods({ origin, password, pc: identity.protected_weixin_pc_qr === true })
    }).catch(() => {
      if (!disposed) {setMethods({ origin, pc: false })}
    })

    return () => {disposed = true}
  }, [api, origin, linkProvider])

  const toggle = () => {
    clearError()
    setRegister(!register)
    setPreference(recommendedPreference)
  }

  const close = () => {
    if (locked) {return}
    flow.reset()
    onClose()
  }

  const requestQr = (provider: WeixinProvider) => {
    clearError()
    void flow.start(provider, register ? preference : undefined)
  }

  const signupModel = register && (
    <SignupModel api={api} copy={copy} onChange={setPreference} origin={origin} preference={preference} />
  )

  const title = linkProvider ? (linkProvider === 'weixin_pc' ? copy.linkPc : copy.link)
    : register ? copy.signUp : copy.signIn

  return (
    <Dialog onOpenChange={open => {if (!open) {close()}}} open>
      <DialogContent
        bodyClassName="overscroll-contain scroll-py-4 [&_button]:min-h-[44px] [&_button]:whitespace-normal"
        className={cn('w-[calc(100vw-2rem)] max-w-sm', nested && 'z-[calc(var(--z-setup)+2)]')}
        onCloseAutoFocus={restoreFocus ? event => {
          event.preventDefault()
          restoreFocus()
        } : undefined}
        overlayClassName={nested ? 'z-[calc(var(--z-setup)+1)]' : undefined}
      >
        <DialogHeader className="min-w-0 pr-5">
          <DialogTitle>{title}</DialogTitle>
          <DialogDescription className="break-all">{origin}</DialogDescription>
        </DialogHeader>
        {flow.qr ? (
          <QrPanel copy={copy} flow={flow} link={!!linkProvider} preference={register ? preference : undefined} />
        ) : (
          <>
            {!linkProvider && methods && methods.password === undefined && (
              <p className="text-sm text-muted-foreground" role="status">{copy.methodUnavailable}</p>
            )}
            {password ? (
              <form className="grid min-w-0 gap-3" key={String(register)} onSubmit={event => void submit(event, register, preference)}>
                <PasswordFields busy={busy} copy={copy} register={register} />
                {signupModel}
                {error && <p className="text-sm text-destructive" role="alert">{error}</p>}
                <Button loading={busy} type="submit">{register ? copy.registerPassword : copy.signInPassword}</Button>
              </form>
            ) : signupModel}
            {linkProvider !== 'weixin_pc' && (
              <Button disabled={busy} onClick={() => requestQr('weixin')} type="button" variant={password ? 'outline' : 'default'}>
                {register ? copy.registerWeixin : methods?.pc || linkProvider ? copy.ilink : copy.weixin}
              </Button>
            )}
            {!register && (methods?.pc || linkProvider === 'weixin_pc') && (
              <Button disabled={busy} onClick={() => requestQr('weixin_pc')} type="button" variant="outline">
                {copy.pc}
              </Button>
            )}
            {!linkProvider && (
              <Button disabled={busy} onClick={toggle} type="button" variant="text">{register ? copy.back : copy.register}</Button>
            )}
          </>
        )}
      </DialogContent>
    </Dialog>
  )
}
