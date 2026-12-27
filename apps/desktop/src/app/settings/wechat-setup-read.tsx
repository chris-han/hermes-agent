import { useStore } from '@nanostores/react'
import { useEffect, useRef, useState } from 'react'

import { Button } from '@/components/ui/button'
import { publishingSetupCopy } from '@/i18n/semantier-publishing-setup'
import { $hostedProjectState, captureHostedProject } from '@/store/hosted-projects'

import { ListRow } from './primitives'
import { WechatSettings } from './wechat-settings'

type Project = NonNullable<ReturnType<typeof captureHostedProject>>
type Result = 'checked' | 'checking' | 'checkFailed'

interface SettingsOwner {
  connectionId: null | string
  locale: string
  profile: string
}

export function WechatSetupRead({ connectionId, locale, profile }: SettingsOwner) {
  useStore($hostedProjectState)
  const bound = captureHostedProject()
  const workspace = window.hermesDesktop?.workspace

  if (
    !bound ||
    bound.owner.connectionId !== connectionId ||
    profile !== bound.owner.profile ||
    !workspace?.checkWechatSetup ||
    !workspace.onIdentityChanged
  ) {
    return <WechatSettings locale={locale} />
  }

  return <ConnectorRead bound={bound} key={bound.key} locale={locale} />
}

// A point-in-time install check only. No edit handle, Vault data or proof is exposed to the page.
function ConnectorRead({ bound, locale }: { bound: Project; locale: string }) {
  const copy = publishingSetupCopy(locale)
  const [result, setResult] = useState<Result | null>(null)
  const pending = useRef<AbortController | null>(null)

  useEffect(() => {
    const unsubscribe = window.hermesDesktop?.workspace?.onIdentityChanged(() => {
      pending.current?.abort()
      setResult(null)
    })

    return () => {
      pending.current?.abort()
      unsubscribe?.()
    }
  }, [])

  async function check() {
    if ((pending.current && !pending.current.signal.aborted) || !bound.isCurrent()) {
      return
    }

    const ticket = new AbortController()
    pending.current = ticket
    setResult('checking')
    let verified = false

    try {
      verified =
        (await window.hermesDesktop?.workspace?.checkWechatSetup?.(
          bound.owner.connectionId,
          bound.scope,
          bound.project.logical_project_id,
          bound.project.binding_revision
        )) === true
    } catch {
      // Never display upstream details or retry a failed request.
    }

    if (!ticket.signal.aborted && pending.current === ticket) {
      pending.current = null
      setResult(bound.isCurrent() ? (verified ? 'checked' : 'checkFailed') : null)
    }
  }

  return (
    <section aria-label={copy.title}>
      <ListRow
        action={
          <Button
            aria-disabled={result === 'checking'}
            onClick={() => void check()}
            size="sm"
            type="button"
            variant="outline"
          >
            {copy.check}
          </Button>
        }
        below={<span role="status">{result && copy[result]}</span>}
        description={copy.guide}
        hint={copy.limited}
        title={copy.title}
        wide
      />
    </section>
  )
}
