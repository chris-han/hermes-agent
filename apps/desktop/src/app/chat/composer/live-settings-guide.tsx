import { useContext, useLayoutEffect, useRef, useState } from 'react'

import { getApiRequestConnection } from '@/api/client'
import { routeSessionId } from '@/app/routes'
import { LiveSettingsContext } from '@/app/settings/live-settings-context'
import { Button } from '@/components/ui/button'
import { useI18n } from '@/i18n'
import { nativeCopy } from '@/i18n/native-voice'
import type { LiveGuide } from '@/lib/native-live-guide'
import { activeGatewayProfileKey } from '@/store/gateway'

import { LiveSettingsPresentation } from './present-live-settings'

// Sample the same window's committed HashRouter entry, even between React renders.
function route() {
  return { path: window.location.hash.slice(1), key: window.history.state?.key ?? 'default' }
}

function Shortcut({ offer, end }: { offer: LiveGuide; end(): void }) {
  const { locale } = useI18n()
  const copy = nativeCopy(locale)
  const navigation = useContext(LiveSettingsContext)!
  const shortcut = useRef<HTMLButtonElement>(null)
  const active = useRef<LiveSettingsPresentation | null>(null)
  const [dismissed, setDismissed] = useState(false)
  const [guiding, setGuiding] = useState(false)
  const [source] = useState(route)
  const [connection] = useState(getApiRequestConnection)
  const [open] = useState(() => () => navigation.open(offer, end))
  const eligible = routeSessionId(source.path) === offer.scope.session && !dismissed

  useLayoutEffect(() => {
    if (!eligible || !shortcut.current) { return }
    const current = () => offer.scope.profile === activeGatewayProfileKey() && connection === getApiRequestConnection()

    const run = new LiveSettingsPresentation(offer, shortcut.current, {
      current, route, destination: navigation.destination, open,
      dismiss: () => setDismissed(true),
      report: receipt => window.hermesDesktop?.logLine?.('[native-live-guide] ' + JSON.stringify(receipt))
    })

    active.current = run

    return () => {
      active.current = null
      run.dispose()
    }
  }, [connection, eligible, navigation.destination, offer, open])

  if (!eligible) { return null }

  return (
    <div className="flex min-w-0 flex-wrap items-center gap-1 px-1 py-1 text-xs">
      <Button data-tour="voice.live" onClick={e => active.current?.choose('open', e.nativeEvent.isTrusted)}
        ref={shortcut} size="sm" type="button" variant="outline">{copy.liveSettings}</Button>
      <Button disabled={guiding} onClick={e => active.current?.choose('show', e.nativeEvent.isTrusted)}
        size="sm" type="button">{copy.showMe}</Button>
      <Button aria-pressed={guiding} onClick={e => {
        active.current?.choose('guide', e.nativeEvent.isTrusted)
        setGuiding(true)
      }} size="sm" type="button" variant="ghost">{copy.guideMe}</Button>
      <Button onClick={() => active.current?.cancel()} size="sm" type="button" variant="ghost">{copy.dismiss}</Button>
      {guiding && <span className="text-muted-foreground grow basis-full px-1" role="status">{copy.guideHint}</span>}
    </div>
  )
}

export function LiveSettingsGuide({ offer, end }: { offer?: LiveGuide; end(): void }) {
  const release = useContext(LiveSettingsContext)?.release
  useLayoutEffect(() => () => release?.(end), [end, release])

  return release && offer && <Shortcut end={end} key={offer.actionId} offer={offer} />
}
