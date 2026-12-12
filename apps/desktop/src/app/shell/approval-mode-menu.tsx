import { useStore } from '@nanostores/react'
import { useEffect, useMemo, useState } from 'react'

import type { StatusbarItem } from '@/app/shell/statusbar-controls'
import {
  DropdownMenuLabel,
  DropdownMenuRadioGroup,
  DropdownMenuRadioItem,
  DropdownMenuSeparator
} from '@/components/ui/dropdown-menu'
import { useI18n } from '@/i18n'
import { Zap, ZapFilled } from '@/lib/icons'
import {
  $approvalModes,
  type ApprovalMode,
  type ApprovalModeRequester,
  ApprovalModeUnconfirmedError,
  setApprovalModeForProfile,
  syncApprovalModeForProfile
} from '@/store/approval-mode'
import { notifyError } from '@/store/notifications'

export function useApprovalModeStatusbarItem(
  profile: string,
  requestGateway: ApprovalModeRequester,
  connected = true,
  connectionId?: string
): StatusbarItem {
  const { locale, t } = useI18n()
  const copy = t.shell.approvalMode
  const modes = useStore($approvalModes)
  const [checked, setChecked] = useState<{
    request: ApprovalModeRequester
    profile: string
    connectionId?: string
    ok: boolean
  }>()
  const [saving, setSaving] = useState(false)
  const currentRead =
    connected &&
    checked?.request === requestGateway &&
    checked.profile === profile &&
    checked.connectionId === connectionId
  const mode = currentRead && checked.ok ? modes[profile.trim() || 'default'] : undefined
  const pendingLabel = locale === 'zh' ? '读取审批模式…' : 'Checking approval mode…'
  const unavailableLabel = locale === 'zh' ? '审批模式不可用' : 'Approval mode unavailable'

  const offLabel = window.hermesDesktop?.semantierUi
    ? locale === 'zh'
      ? '全自动'
      : locale === 'zh-hant'
        ? '全自動'
        : locale === 'en'
          ? 'Full Auto'
          : copy.off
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

    if (!connected) {
      return
    }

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

    return () => {
      active = false
    }
  }, [connected, connectionId, profile, requestGateway])

  return {
    className:
      !window.hermesDesktop?.semantierUi && mode === 'off' ? 'bg-(--chrome-action-hover) text-foreground' : undefined,
    icon: window.hermesDesktop?.semantierUi ? (
      <Zap className="size-3.5" />
    ) : mode === 'off' ? (
      <ZapFilled className="size-3.5" />
    ) : (
      <Zap className="size-3.5 opacity-70" />
    ),
    id: 'approval-mode',
    label: mode ? labels[mode] : currentRead ? unavailableLabel : pendingLabel,
    disabled: !mode || saving,
    menuAlign: 'end',
    menuClassName: 'w-72 p-1',
    menuContent: (
      <>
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
                  setChecked(current => (current && current === checked ? { ...current, ok: false } : current))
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
      </>
    ),
    title: mode ? copy.ariaLabel(labels[mode]) : currentRead ? unavailableLabel : pendingLabel,
    variant: 'menu'
  }
}
