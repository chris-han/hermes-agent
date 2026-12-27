import { type RefObject, useCallback, useEffect, useRef, useState } from 'react'

import type { WorkspaceIdentity } from '../../../../electron/semantier-workspace-client'

import { CloudAccountDialog } from './cloud-account-dialog'

// Resume the requesting surface only. It still owns its connection revision,
// project selection and navigation, including the signed-in fast path.
export function useWorkspaceSignIn(owner: string | null, trigger?: RefObject<HTMLButtonElement | null>) {
  const [origin, setOrigin] = useState<string>()
  const waiter = useRef<((result: WorkspaceIdentity | null) => void) | null>(null)
  const returnFocus = useRef<HTMLButtonElement | null>(null)
  const api = window.hermesDesktop?.workspace

  const prompt = (target: string) => new Promise<WorkspaceIdentity | null>(resolve => {
    if (!api || waiter.current) {
      resolve(null)

      return
    }

    waiter.current = resolve
    setOrigin(target)
  })

  const settle = useCallback((identity: WorkspaceIdentity | null) => {
    const resolve = waiter.current

    if (!resolve) {return}
    waiter.current = null
    setOrigin(undefined)
    resolve(identity)
  }, [])

  useEffect(() => () => settle(null), [owner, settle])

  // A closing menu must not restore its trigger over a newly opened dialog.
  const onMenuCloseAutoFocus = (event: Event) => {
    if (waiter.current) {event.preventDefault()}
  }

  const cancel = () => {
    returnFocus.current = trigger?.current ?? null
    settle(null)
  }

  const restoreFocus = () => {
    const button = returnFocus.current
    returnFocus.current = null

    if (button?.isConnected) {button.focus()}
  }

  const dialog = origin && api ? (
    <CloudAccountDialog api={api} key={origin} onClose={cancel} onSignedIn={settle} origin={origin}
      restoreFocus={trigger ? restoreFocus : undefined} />
  ) : null

  return { dialog, prompt, onMenuCloseAutoFocus }
}
