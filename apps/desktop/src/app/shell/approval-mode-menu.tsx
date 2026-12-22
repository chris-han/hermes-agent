import { useStore } from '@nanostores/react'
import { useCallback, useEffect, useMemo, useState } from 'react'

import { Button } from '@/components/ui/button'
import {
  DropdownMenu,
  DropdownMenuContent,
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator,
  DropdownMenuTrigger
} from '@/components/ui/dropdown-menu'
import { useI18n } from '@/i18n'
import { getRendererHost } from '@/renderer-host'
import {
  $approvalModes,
  type ApprovalMode,
  type ApprovalModeRequester,
  ApprovalModeUnconfirmedError,
  setApprovalModeForProfile,
  syncApprovalModeForProfile
} from '@/store/approval-mode'
import { requestGatewayForProfile } from '@/store/gateway'
import { notifyError } from '@/store/notifications'
import { $activeGatewayProfile } from '@/store/profile'
import { $connection, $gatewayState } from '@/store/session'

export function ComposerApprovalMode({ ownerProfile, ownerConnectionId }: {
  ownerProfile?: string
  ownerConnectionId?: string
} = {}) {
  const activeProfile = useStore($activeGatewayProfile)
  const connection = useStore($connection)
  const gatewayState = useStore($gatewayState)
  const profile = ownerProfile ?? activeProfile

  // Keep the viewed profile even when another pane has session focus.
  const requestGateway = useCallback<ApprovalModeRequester>(
    (method, params) => requestGatewayForProfile(profile, method, params),
    [profile]
  )

  if (gatewayState !== 'open' || (ownerConnectionId && ownerConnectionId !== connection?.connectionId)) {return null}

  return <ApprovalModeMenu connectionId={connection?.connectionId} profile={profile} requestGateway={requestGateway} />
}

export function ApprovalModeMenu({ profile, requestGateway, connectionId }: {
  profile: string
  requestGateway: ApprovalModeRequester
  connectionId?: string
}) {
  const { locale, t } = useI18n()
  const copy = t.shell.approvalMode
  const modes = useStore($approvalModes)
  const [checked, setChecked] = useState<{ request: ApprovalModeRequester; profile: string; connectionId?: string; ok: boolean }>()
  const [saving, setSaving] = useState(false)
  const currentRead = checked?.request === requestGateway && checked.profile === profile && checked.connectionId === connectionId
  const mode = currentRead && checked.ok ? modes[profile.trim() || 'default'] : undefined
  const pendingLabel = locale === 'zh' ? '读取审批模式…' : 'Checking approval mode…'
  const unavailableLabel = locale === 'zh' ? '审批模式不可用' : 'Approval mode unavailable'

  const semantierUi = getRendererHost()?.semantierUi === true

  const offLabel = semantierUi
    ? locale === 'zh' ? '全自动' : locale === 'zh-hant' ? '全自動' : locale === 'en' ? 'Full Auto' : copy.off
    : copy.off

  const labels = useMemo<Record<ApprovalMode, string>>(
    () => ({ manual: copy.manual, smart: copy.smart, off: offLabel }),
    [copy.manual, copy.smart, offLabel]
  )

  const descriptions = useMemo<Record<ApprovalMode, string>>(
    () => ({
      manual: copy.manualDescription,
      smart: copy.smartDescription,
      off: copy.offDescription
    }),
    [copy.manualDescription, copy.offDescription, copy.smartDescription]
  )

  useEffect(() => {
    setChecked(undefined)

    let active = true
    void syncApprovalModeForProfile(requestGateway, profile).then(
      () => {
        if (active) {
          setChecked({ request: requestGateway, profile, connectionId, ok: true })
        }
      },
      () => {
        if (active) {
          setChecked({ request: requestGateway, profile, connectionId, ok: false })
        }
      }
    )

    return () => { active = false }
  }, [connectionId, profile, requestGateway])

  const label = mode ? labels[mode] : currentRead ? unavailableLabel : pendingLabel
  const title = mode ? copy.ariaLabel(label) : label

  return (
    <DropdownMenu>
      <DropdownMenuTrigger asChild>
        <Button
          aria-label={title}
          className="asimov-native-select max-w-36 text-muted-foreground"
          data-composer-select="approval"
          disabled={!mode || saving}
          title={title}
          type="button"
          variant="ghost"
        >
          <span className="truncate">{label}</span>
        </Button>
      </DropdownMenuTrigger>
      <DropdownMenuContent align="start" className="w-72 p-1" side="top">
        <DropdownMenuLabel>{copy.title}</DropdownMenuLabel>
        <DropdownMenuSeparator />
        <DropdownMenuRadioGroup
          onValueChange={value => {
            if (!mode || saving) {
              return
            }

            setSaving(true)
            void setApprovalModeForProfile(requestGateway, profile, value as ApprovalMode)
              .catch(error => {
                if (error instanceof ApprovalModeUnconfirmedError) {
                  setChecked(current => current && current === checked ? { ...current, ok: false } : current)
                }

                notifyError(error, copy.title)
              })
              .finally(() => setSaving(false))
          }}
          value={mode}
        >
          {(['manual', 'smart', 'off'] as const).map(value => (
            <DropdownMenuRadioItem className="items-start gap-2" key={value} value={value}>
              <span className="flex min-w-0 flex-col gap-0.5">
                <span className="text-xs text-foreground">{labels[value]}</span>
                <span className="text-[0.6875rem] leading-snug text-(--ui-text-tertiary)">{descriptions[value]}</span>
              </span>
            </DropdownMenuRadioItem>
          ))}
        </DropdownMenuRadioGroup>
      </DropdownMenuContent>
    </DropdownMenu>
  )
}
