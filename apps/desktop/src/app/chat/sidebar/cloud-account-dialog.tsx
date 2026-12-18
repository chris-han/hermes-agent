import { toDataURL } from 'qrcode'
import { useEffect, useState } from 'react'

import { Button } from '@/components/ui/button'
import { Dialog, DialogContent, DialogDescription, DialogHeader, DialogTitle } from '@/components/ui/dialog'
import { Input } from '@/components/ui/input'
import { useI18n } from '@/i18n'
import { DEFAULT_SEMANTIER_WORKSPACE_ORIGIN as origin } from '@/lib/semantier-workspace-connection'

import type { DesktopWorkspaceApi } from '../../../../electron/semantier-workspace-ipc'

export function CloudAccountDialog({
  api,
  onClose,
  linkProvider,
  restoreFocus
}: {
  api: DesktopWorkspaceApi
  onClose: () => void
  restoreFocus?: () => void
  linkProvider?: 'weixin' | 'weixin_pc'
}) {
  const { locale } = useI18n()
  const zh = locale.startsWith('zh')
  const [pcAvailable, setPcAvailable] = useState(false)
  const [qrImage, setQrImage] = useState('')
  const [login, setLogin] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)
  const [qr, setQr] = useState<{ state: string }>()

  const [resolution, setResolution] = useState<{
    handle: string
    action: 'switch_existing' | 'create_new_and_rebind'
  }>()

  const [scanned, setScanned] = useState(false)

  useEffect(() => {
    if (linkProvider) {
      return
    }
    let disposed = false
    void api
      .identity(origin)
      .then(identity => {
        if (!disposed) {
          setPcAvailable(identity.protected_weixin_pc_qr === true)
        }
      })
      .catch(() => {})

    return () => {
      disposed = true
    }
  }, [api, linkProvider])

  useEffect(() => {
    if (!qr) {
      return
    }

    let cancelled = false
    let transientFailures = 0
    let timer: ReturnType<typeof setTimeout>

    const poll = async () => {
      try {
        const status = await api.weixinStatus(origin, qr.state)

        if (cancelled) {
          return
        }

        if (status.status === 'retry_later') {
          transientFailures += 1

          if (transientFailures > 3) {
            throw new Error('Weixin sign-in status is unavailable')
          }

          timer = setTimeout(poll, 2000)

          return
        }

        transientFailures = 0

        if (status.status === 'confirmed' || status.status === 'linked') {
          onClose()

          return
        }

        if (
          status.resolution &&
          (status.status === 'existing_account_choice_required' || status.status === 'orphan_recovery_choice_required')
        ) {
          setResolution({
            handle: status.resolution,
            action: status.status === 'existing_account_choice_required' ? 'switch_existing' : 'create_new_and_rebind'
          })
          setQr(undefined)

          return
        }

        if (!['wait', 'scanned', 'scaned', 'scaned_but_redirect'].includes(status.status)) {
          setError('The Weixin code expired or was rejected. Start a new code.')
          setQr(undefined)

          return
        }

        if (status.qrImage) {
          setQrImage(status.qrImage)
        }
        setScanned(status.status !== 'wait')
        timer = setTimeout(poll, 1000)
      } catch {
        if (!cancelled) {
          setQr(undefined)
          setError('Weixin sign-in status is unavailable.')
        }
      }
    }

    timer = setTimeout(poll, 1000)

    return () => {
      cancelled = true
      clearTimeout(timer)
    }
  }, [api, onClose, qr])

  const run = async (action: () => Promise<void>, failure: string) => {
    setBusy(true)
    setError('')

    try {
      await action()
    } catch {
      setError(failure)
    } finally {
      setBusy(false)
    }
  }

  const start = (provider: 'weixin' | 'weixin_pc') =>
    void run(
      async () => {
        setQr(undefined)
        setQrImage('')
        setScanned(false)
        setResolution(undefined)
        const next = await api.startWeixin(origin, provider, linkProvider ? 'link' : 'login')

        if (next.status === 'linked' && linkProvider) {
          onClose()

          return
        }

        if (next.status === 'sign_in_required') {
          setError(
            zh
              ? '请重新登录 Semantier Cloud，然后重试连接。'
              : 'Sign in to Semantier Cloud again, then retry this connection.'
          )

          return
        }

        if (next.status === 'link_required') {
          setError(
            zh
              ? '请先登录已有账号，再在设置中连接个人微信。'
              : 'Sign in to your existing account, then connect personal Weixin in Settings.'
          )

          return
        }

        if (!next.state) {
          throw new Error('Weixin challenge unavailable')
        }

        if (next.scanData) {
          setQrImage(await toDataURL(next.scanData))
        }
        setQr({ state: next.state })
      },
      zh ? '暂时无法打开微信二维码。' : 'Weixin QR is unavailable on this Cloud deployment.'
    )

  return (
    <Dialog
      onOpenChange={open => {
        if (!open && !busy) {
          onClose()
        }
      }}
      open
    >
      <DialogContent
        onCloseAutoFocus={
          restoreFocus
            ? event => {
                event.preventDefault()
                restoreFocus()
              }
            : undefined
        }
      >
        <DialogHeader>
          <DialogTitle>
            {linkProvider
              ? linkProvider === 'weixin_pc'
                ? zh
                  ? '连接个人微信'
                  : 'Connect personal Weixin'
                : zh
                  ? '绑定微信登录'
                  : 'Link Weixin sign-in'
              : 'Sign in to Semantier Cloud'}
          </DialogTitle>
          <DialogDescription>
            {linkProvider
              ? zh
                ? '请扫码并在手机上确认。'
                : 'Scan and confirm on your phone.'
              : 'Use Weixin or your Cloud password.'}
          </DialogDescription>
        </DialogHeader>
        {!linkProvider && (
          <form
            className="grid gap-3"
            onSubmit={event => {
              event.preventDefault()

              if (busy) {
                return
              }
              void run(async () => {
                setQr(undefined)
                setResolution(undefined)
                const signed = await api.passwordLogin(origin, login, password)

                if (!signed.authenticated) {
                  throw new Error('Sign-in was not confirmed')
                }

                setPassword('')
                onClose()
              }, 'Could not sign in with that login and password.')
            }}
          >
            <label className="grid gap-1 text-sm">
              Login
              <Input
                autoComplete="username"
                disabled={busy}
                onChange={event => setLogin(event.target.value)}
                required
                value={login}
              />
            </label>
            <label className="grid gap-1 text-sm">
              Password
              <Input
                autoComplete="current-password"
                disabled={busy}
                onChange={event => setPassword(event.target.value)}
                required
                type="password"
                value={password}
              />
            </label>
            <Button disabled={busy} type="submit">
              Sign in with password
            </Button>
          </form>
        )}
        {linkProvider !== 'weixin_pc' && (
          <Button disabled={busy || (!!linkProvider && !!qr)} onClick={() => start('weixin')} variant="outline">
            {pcAvailable || linkProvider ? 'Weixin iLink' : 'Sign in with Weixin'}
          </Button>
        )}
        {(pcAvailable || linkProvider === 'weixin_pc') && (
          <Button disabled={busy || (!!linkProvider && !!qr)} onClick={() => start('weixin_pc')} variant="outline">
            {zh ? '个人微信 PC' : 'Personal Weixin PC'}
          </Button>
        )}
        {qr && (
          <div className="grid justify-items-center gap-2">
            {qrImage && <img alt={zh ? '微信二维码' : 'Weixin QR code'} className="size-40" src={qrImage} />}
            <p role="status">
              {scanned
                ? zh
                  ? '请在微信中确认。'
                  : 'Confirm in Weixin.'
                : qrImage
                  ? zh
                    ? '请使用微信扫码。'
                    : 'Scan the code with Weixin.'
                  : zh
                    ? '正在准备二维码…'
                    : 'Preparing QR code…'}
            </p>
          </div>
        )}
        {resolution && (
          <div className="grid gap-2">
            <p>
              {resolution.action === 'switch_existing'
                ? 'This Weixin account is linked to an existing Cloud account.'
                : 'The old Cloud account is unavailable. You can create a new account and link Weixin to it.'}
            </p>
            <Button
              disabled={busy}
              onClick={() =>
                void run(async () => {
                  const signed = await api.resolveWeixin(origin, resolution.handle, resolution.action)

                  if (!signed.authenticated) {
                    throw new Error('Sign-in was not confirmed')
                  }
                  onClose()
                }, 'Could not resolve the Weixin account link.')
              }
              variant="outline"
            >
              {resolution.action === 'switch_existing' ? 'Use existing account' : 'Create account and link Weixin'}
            </Button>
          </div>
        )}
        {error && (
          <p className="text-sm text-destructive" role="alert">
            {error}
          </p>
        )}
      </DialogContent>
    </Dialog>
  )
}
