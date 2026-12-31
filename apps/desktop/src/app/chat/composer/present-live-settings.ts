import { queryAllVisible } from '@/components/pane-shell/pane-visibility'
import type { LiveGuide } from '@/lib/native-live-guide'
import { $tourActive } from '@/lib/tour/tour-active'

type Mode = 'show' | 'guide' | 'open'
type Outcome = 'REFUSED' | 'CANCELLED_BEFORE_DISPATCH' | 'EFFECT_UNKNOWN' | 'APPLIED_OBSERVED'
interface Route { path: string; key: string }
const field = 'voice.local_duplex_voice'

interface Host {
  current(): boolean
  route(): Route
  destination: string
  open(): void
  report(event: ReturnType<LiveSettingsPresentation['receipt']>): void
  dismiss(): void
}

function visible(node: HTMLElement) {
  if (!node.isConnected || node.closest('[inert],[aria-hidden=true],[aria-disabled=true],:disabled')) { return false }
  const { left, top, width, height } = node.getBoundingClientRect()
  const style = getComputedStyle(node)

  return width > 0 && height > 0 && style.visibility === 'visible' && Number(style.opacity) > 0 &&
    node.contains(document.elementFromPoint(left + width / 2, top + height / 2))
}

function rendered(node: HTMLElement, cue: string) {
  return node.dataset.liveGuideCue === cue && getComputedStyle(node).getPropertyValue('--live-guide-visible').trim() === '1'
}

/** One local presentation, two mounted controls. No operation is supplied by the model. */
export class LiveSettingsPresentation {
  private readonly initial: Route
  private readonly lifetime = new AbortController()
  private readonly label: string
  private mode?: Mode
  private frame = 0
  private seq = 0
  private onset?: number
  private dispatched?: number
  private observed?: number
  private destination?: { row: HTMLElement; control: HTMLButtonElement; key: string; name: string }

  constructor(private readonly offer: LiveGuide, private readonly button: HTMLButtonElement, private readonly host: Host) {
    this.initial = host.route()
    this.label = button.textContent.trim()
    const { signal } = this.lifetime
    window.addEventListener('blur', this.cancel, { signal })
    document.addEventListener('visibilitychange', this.cancel, { signal })
    offer.signal.addEventListener('abort', this.cancel, { signal })
  }

  private receipt(event: Outcome | 'HIGHLIGHT' | 'DISPATCH') {
    const { actionId, target, origin, generation, playedSamples, audibleAt, speechEpoch } = this.offer
    const now = performance.now()

    return {
      actionId, mode: this.mode, seq: ++this.seq, event, target, origin, generation, playedSamples, speechEpoch,
      from: this.initial.key, to: this.destination?.key, actual: this.observed !== undefined ? field : undefined,
      at: new Date().toISOString(), now, sinceAudible: now - audibleAt
    }
  }

  private valid() {
    return !this.offer.signal.aborted && performance.now() < this.offer.expiresAt &&
      document.hasFocus() && !document.hidden && !$tourActive.get() && this.host.current()
  }

  private source() {
    const route = this.host.route()
    const controls = queryAllVisible('[data-tour="voice.live"]')

    return route.key === this.initial.key && route.path === this.initial.path && this.label &&
      controls.length === 1 && controls[0] === this.button && this.button.textContent.trim() === this.label && visible(this.button)
  }

  choose(mode: Mode, trusted: boolean) {
    if (this.lifetime.signal.aborted || this.dispatched !== undefined) { return }

    if (this.mode) {
      if (this.mode === 'guide' && mode === 'open' && trusted && this.onset !== undefined) { this.dispatch() }
      else { this.cancel() }

      return
    }

    this.mode = mode

    if (!trusted || !this.offer.claim() || !this.valid() || !this.source()) {
      this.finish('REFUSED')

      return this.host.dismiss()
    }

    const options = { capture: true, signal: this.lifetime.signal }
    document.addEventListener('pointerdown', this.interfere, options)
    document.addEventListener('keydown', this.interfere, options)
    document.addEventListener('wheel', this.cancel, options)

    if (mode === 'open') { return this.dispatch() }
    this.button.dataset.liveGuideCue = mode
    this.frame = requestAnimationFrame(this.paint)
  }

  private interfere = (event: Event) => {
    if (this.mode === 'guide' && this.dispatched === undefined) {
      if (event instanceof KeyboardEvent && ['Shift', 'Tab'].includes(event.key)) { return }

      if (event.composedPath().includes(this.button) &&
        (!(event instanceof KeyboardEvent) || [' ', 'Enter'].includes(event.key))) { return }
    }

    this.cancel()
  }

  private paint = () => {
    if (!this.valid()) { return this.cancel() }

    if (this.dispatched !== undefined) { return this.observe() }

    if (!this.source() || !rendered(this.button, this.mode!)) { return this.cancel() }

    if (this.onset === undefined) {
      this.onset = performance.now()
      this.host.report(this.receipt('HIGHLIGHT'))
    }

    if (this.mode === 'show' && performance.now() - this.onset >= 260) { return this.dispatch() }
    this.frame = requestAnimationFrame(this.paint)
  }

  private dispatch() {
    if (!this.valid() || !this.source() || (this.mode !== 'open' && !rendered(this.button, this.mode!))) { return this.cancel() }
    cancelAnimationFrame(this.frame)
    delete this.button.dataset.liveGuideCue
    this.dispatched = performance.now()
    this.host.report(this.receipt('DISPATCH'))

    try {
      this.host.open()
    } catch {
      return this.cancel()
    }

    if (!this.lifetime.signal.aborted) { this.frame = requestAnimationFrame(this.paint) }
  }

  private highlight(row: HTMLElement | undefined, button: HTMLButtonElement | undefined, key: string) {
    if (!row || row.id !== 'setting-field-' + field || !button || button.disabled) { return }
    const name = button.textContent.trim()

    if (!name) { return }

    if (!visible(button)) { row.scrollIntoView?.({ behavior: 'instant', block: 'center' }) }

    if (!visible(row) || !visible(button)) { return }
    this.destination = { row, control: button, key, name }
    row.dataset.liveGuideCue = 'observed'
  }

  private matchesDestination(row: HTMLElement, button: HTMLButtonElement | undefined, route: Route) {
    const pinned = this.destination

    return pinned && row === pinned.row && row.id === 'setting-field-' + field && button === pinned.control &&
      route.key === pinned.key && button.textContent.trim() === pinned.name &&
      visible(row) && visible(button) && rendered(row, 'observed')
  }

  private observe() {
    const route = this.host.route()

    // The first Live status read can keep the check button disabled. Observe
    // only within the original playback deadline checked by paint(), without
    // starting a second timeout or granting a new window after navigation.
    if (route.path === this.host.destination && route.key !== this.initial.key) {
      const rows = queryAllVisible('[data-tour="voice.local_duplex_voice"]')

      if (rows.length > 1) { return this.cancel() }
      const row = rows[0]
      const controls = row?.querySelectorAll('button')
      const button = controls?.length === 1 ? controls[0] : undefined

      if (this.destination) {
        if (!this.matchesDestination(row, button, route)) { return this.cancel() }

        if (this.observed === undefined) {
          this.observed = performance.now()
          this.host.report(this.receipt('APPLIED_OBSERVED'))
        }

        if (performance.now() - this.observed >= 1800) { return this.cancel() }
      } else { this.highlight(row, button, route.key) }
    } else if (this.destination || route.key !== this.initial.key || route.path !== this.initial.path) {
      return this.cancel()
    }

    this.frame = requestAnimationFrame(this.paint)
  }

  private finish(outcome?: Outcome) {
    this.lifetime.abort()
    cancelAnimationFrame(this.frame)
    delete this.button.dataset.liveGuideCue

    if (this.destination) { delete this.destination.row.dataset.liveGuideCue }

    if (outcome) { this.host.report(this.receipt(outcome)) }
  }

  dispose() {
    if (this.lifetime.signal.aborted) { return }

    if (!this.mode || this.observed !== undefined) { return this.finish() }
    this.finish(this.dispatched !== undefined ? 'EFFECT_UNKNOWN' : 'CANCELLED_BEFORE_DISPATCH')
  }

  cancel = () => {
    this.dispose()
    this.host.dismiss()
  }
}
