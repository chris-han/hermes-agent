import { toString as encodeQr } from 'qrcode'
import { useCallback, useEffect, useRef, useState } from 'react'

import type { CloudAccountCopy } from '@/i18n/cloud-account'

import { signedWorkspaceScope, type WeixinChoice, type WeixinProvider, type WorkspaceAuthApi } from '../../../../electron/semantier-workspace-auth'
import type { WorkspaceIdentity } from '../../../../electron/semantier-workspace-client'

interface Challenge {
  state?: string
  timer?: ReturnType<typeof setTimeout>
}

interface QrView {
  provider: WeixinProvider
  image?: string
  scanned?: boolean
  error?: string
  choice?: WeixinChoice
  resolving?: boolean
}

export function useWeixinSignIn(api: WorkspaceAuthApi, origin: string, copy: CloudAccountCopy,
  onSignedIn: (identity: WorkspaceIdentity) => void, linkProvider?: WeixinProvider) {
  const [qr, setQr] = useState<QrView>()
  const active = useRef<Challenge | null>(null)

  const cancel = useCallback(() => {
    const attempt = active.current
    active.current = null
    clearTimeout(attempt?.timer)

    if (attempt?.state) {
      // A terminal response may already have consumed the challenge in Main.
      void api.cancelWeixin(origin, attempt.state).catch(() => undefined)
    }
  }, [api, origin])

  useEffect(() => cancel, [cancel])

  const fail = (attempt: Challenge, error: string) => {
    if (active.current !== attempt) {return}
    cancel()
    setQr(view => view && { provider: view.provider, error })
  }

  const finish = (attempt: Challenge, identity?: WorkspaceIdentity) => {
    if (active.current !== attempt) {return}

    if (!identity) {throw new Error('Missing signed account')}
    signedWorkspaceScope(identity)
    active.current = null
    onSignedIn(identity)
  }

  const poll = async (attempt: Challenge, failures = 0) => {
    if (attempt !== active.current || !attempt.state) {return}

    try {
      const status = await api.weixinStatus(origin, attempt.state)

      if (attempt !== active.current) {return}

      if (status.status === 'retry_later') {
        if (failures >= 3) {return fail(attempt, copy.failed)}
        attempt.timer = setTimeout(() => void poll(attempt, failures + 1), 2000)

        return
      }

      if (status.status === 'confirmed' || (linkProvider && status.status === 'linked')) {
        return finish(attempt, status.identity)
      }

      if (status.status === 'existing_account_choice_required' || status.status === 'orphan_recovery_choice_required') {
        if (status.resolution !== attempt.state) {return fail(attempt, copy.failed)}
        const choice = status.status === 'existing_account_choice_required' ? 'switch_existing' : 'create_new_and_rebind'
        setQr(view => view && { provider: view.provider, choice })

        return
      }

      if (!['wait', 'scanned', 'scaned', 'scaned_but_redirect'].includes(status.status)) {
        return fail(attempt, copy.expired)
      }

      setQr(view => view && { ...view, image: status.qrImage || view.image, scanned: status.status !== 'wait' })
      attempt.timer = setTimeout(() => void poll(attempt), 1000)
    } catch {
      fail(attempt, copy.failed)
    }
  }

  const start = async (provider: WeixinProvider, preference?: string) => {
    cancel()
    const attempt: Challenge = {}
    active.current = attempt
    setQr({ provider })

    try {
      const next = preference && !linkProvider
        ? await api.startWeixin(origin, provider, 'login', preference)
        : await api.startWeixin(origin, provider, linkProvider ? 'link' : 'login')

      if (attempt !== active.current) {
        if (next.state) {void api.cancelWeixin(origin, next.state).catch(() => undefined)}

        return
      }

      if (next.status === 'linked' && linkProvider) {return finish(attempt, next.identity)}

      if (next.status === 'sign_in_required') {return fail(attempt, copy.signInRequired)}

      if (next.status === 'link_required') {return fail(attempt, copy.linkRequired)}

      if (next.status !== 'wait' || !next.state) {return fail(attempt, copy.unavailable)}
      attempt.state = next.state

      if (provider === 'weixin') {
        if (!next.scanData) {return fail(attempt, copy.unavailable)}
        const svg = await encodeQr(next.scanData, { type: 'svg' })

        if (attempt !== active.current) {return}
        setQr({ provider, image: 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(svg) })
      }

      attempt.timer = setTimeout(() => void poll(attempt), 1000)
    } catch {
      fail(attempt, copy.unavailable)
    }
  }

  const resolve = async () => {
    const attempt = active.current

    if (!attempt?.state || !qr?.choice || qr.resolving) {return}
    setQr({ ...qr, resolving: true })

    try {
      finish(attempt, await api.resolveWeixin(origin, attempt.state, qr.choice))
    } catch {
      fail(attempt, copy.failed)
    }
  }

  const reset = () => {
    cancel()
    setQr(undefined)
  }

  const imageFailed = () => {
    if (active.current) {fail(active.current, copy.unavailable)}
  }

  return { qr, reset, resolve, start, imageFailed }
}
