import { useContext } from 'react'

import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'

import { LiveSettingsContext } from './live-settings-context'

/** End stays available while the Settings bundle loads and in its breadcrumb. */
export function LiveSettingsEnd({ loading = false }: { loading?: boolean }) {
  const navigation = useContext(LiveSettingsContext)
  const call = navigation?.active
  const { t } = useI18n()

  if (!call) { return null }

  const end = (
    <>
      <span className="min-w-0 empty:hidden" ref={navigation.setSlot} />
      <Button aria-label={t.composer.endConversation} data-live-call-controls=""
        onClick={call.end} size="sm" type="button" variant="outline">{t.composer.endConversation}</Button>
    </>
  )

  if (!loading) { return end }

  return (
    <div className="bg-background fixed inset-0 z-50 flex items-center justify-center gap-3 text-sm">
      <span role="status">{t.common.loading}</span>
      {end}
    </div>
  )
}
