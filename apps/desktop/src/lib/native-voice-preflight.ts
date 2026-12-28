import { nativeDial, type NativeModelAvailability } from './native-duplex-contract'
import { resolveSiblingWsUrl } from './sibling-ws-url'

interface Route { connectionId: null | string; profile: string; endpoint: string; locale: string }

/** A profile-only observer. It has no audio object, session id or Start method. */
export function observeNativePreflight(route: Route, supply: (value: NativeModelAvailability) => void = () => {}) {
  let disposed = false
  let generation = 0
  let socket: WebSocket | undefined
  let timer: ReturnType<typeof setTimeout> | undefined
  let watchdog: ReturnType<typeof setTimeout> | undefined
  let delay = 1000

  const stop = () => {
    generation += 1
    clearTimeout(timer)
    clearTimeout(watchdog)
    socket?.close()
    socket = undefined
    supply('unknown')
  }

  const visible = () => !disposed && document.visibilityState === 'visible'

  const retry = () => {
    if (!visible()) { return }
    timer = setTimeout(connect, delay)
    delay = Math.min(30_000, delay * 2)
  }

  async function connect() {
    if (!visible()) { return }
    const attempt = ++generation
    const epoch = crypto.randomUUID()

    const current = () => visible() && generation === attempt

    const failed = () => {
      if (!current()) { return }
      stop()
      retry()
    }

    const heartbeat = () => {
      clearTimeout(watchdog)
      watchdog = setTimeout(failed, 15_000)
    }

    try {
      const fresh = await resolveSiblingWsUrl(route, '/api/ws', { native: route.endpoint })

      if (!current()) { return }
      const { url, protocols } = nativeDial(fresh, route.endpoint)
      const live = socket = new WebSocket(url, protocols)
      let instance: string | undefined

      live.onopen = () => {
        if (!current()) { return }

        if (live.protocol !== 'hermes-duplex-v1') { stop();

 return }

        live.send(JSON.stringify({ type: 'voice.preflight', epoch, profile: route.profile, locale: route.locale }))
      }

      live.onmessage = event => {
        if (!current()) { return }

        try {
          const status = JSON.parse(event.data) as Record<string, unknown>

          if (status.type !== 'voice.preflight.status' || status.epoch !== epoch || status.profile !== route.profile ||
              typeof status.instance !== 'string' || !status.instance || (instance && instance !== status.instance)) {
            stop()

            return
          }

          instance = status.instance

          if (status.modelAvailability === 'available' || status.modelAvailability === 'unavailable' || status.modelAvailability === 'unknown') {
            supply(status.modelAvailability)
          } else { stop();

 return }

          heartbeat()
          delay = 1000
        } catch { stop() }
      }

      live.onclose = event => {
        if (!current()) { return }

        if (event.code === 4403 || event.code === 4400) { stop();

 return }

        failed()
      }

      live.onerror = failed
      heartbeat()
    } catch { failed() }
  }

  const visibility = () => {
    stop()

    if (visible()) { void connect() }
  }

  document.addEventListener('visibilitychange', visibility)
  visibility()

  return () => {
    disposed = true
    document.removeEventListener('visibilitychange', visibility)
    stop()
  }
}
