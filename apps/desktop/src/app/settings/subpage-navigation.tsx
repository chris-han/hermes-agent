import { useContext } from 'react'

import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'

import { OverlayBreadcrumbHeader } from '../overlays/overlay-breadcrumb-header'
import type { OverlayNavGroup, OverlayNavLink } from '../overlays/overlay-split-layout'

import { LiveSettingsContext } from './live-settings-context'

export function SettingsSubpageHeader({ group, child }: { group: OverlayNavGroup; child?: OverlayNavLink }) {
  const { t } = useI18n()
  const call = useContext(LiveSettingsContext)?.active

  // A third rail level (a plugin's sub-page under Settings ▸ Plugins).
  const grandchild = child?.children?.find(link => link.active)

  return (
    <OverlayBreadcrumbHeader child={child} grandchild={grandchild} group={group} rootLabel={t.commandCenter.settings}
      trailing={call && <Button aria-label={t.composer.endConversation} data-live-call-controls=""
        onClick={call.end} size="sm" type="button" variant="outline">{t.composer.endConversation}</Button>} />
  )
}
