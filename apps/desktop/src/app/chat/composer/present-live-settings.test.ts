import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { liveGuideCandidate } from '@/lib/native-live-guide'
import { $tourActive } from '@/lib/tour/tour-active'

import { LiveSettingsPresentation } from './present-live-settings'

const scope = { epoch: crypto.randomUUID(), profile: 'owner', session: 'thread' }
const proposal = { target: 'voice.live', speechEpoch: 'a'.repeat(32) }
const current = { route: '/thread', key: 'a', owner: true }
const target = '/settings?tab=config%3Avoice&page=live'
let covered = false
let cue = true
const hit = (x: number) => document.querySelector(x > 130 ? '[data-tour="voice.local_duplex_voice"] button' : '[data-tour="voice.live"]')

beforeEach(() => {
  vi.useFakeTimers()
  current.route = '/thread'
  current.key = 'a'
  current.owner = cue = true
  covered = false
  vi.spyOn(document, 'hasFocus').mockReturnValue(true)
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
    return new DOMRect(this.closest('[data-tour="voice.local_duplex_voice"]') ? 160 : 50, 50, 50, 30)
  })
  Object.defineProperty(document, 'elementFromPoint', { configurable: true, value: (x: number) => covered ? document.body : hit(x) })
  vi.spyOn(window, 'getComputedStyle').mockImplementation(() => {
    const { style } = document.createElement('button')
    style.visibility = 'visible'
    style.opacity = '1'

    if (cue) { style.setProperty('--live-guide-visible', '1') }

    return style
  })
})

afterEach(() => {
  document.body.replaceChildren()
  Reflect.deleteProperty(document, 'elementFromPoint')
  $tourActive.set(false)
  vi.restoreAllMocks()
  vi.useRealTimers()
})

function fixture() {
  const owner = liveGuideCandidate(proposal, scope, 112, 3)!
  const offer = owner.heard(1300, owner.revoke)!
  const button = document.createElement('button')
  button.dataset.tour = 'voice.live'
  button.textContent = 'Voice > Live'
  document.body.append(button)
  const open = vi.fn(() => { current.route = target; current.key = 'b' })
  const report = vi.fn()
  const dismiss = vi.fn()

  const run = new LiveSettingsPresentation(offer, button, {
    current: () => current.owner, route: () => ({ path: current.route, key: current.key }),
    destination: target, open, report, dismiss
  })

  return { owner, button, run, open, report, dismiss }
}

function mountLive() {
  const row = document.createElement('div')
  row.id = 'setting-field-voice.local_duplex_voice'
  row.dataset.tour = 'voice.local_duplex_voice'
  const button = document.createElement('button')
  button.textContent = 'Check again'
  row.append(button)
  document.body.append(row)

  return row
}

it('observes two real rendered cues around the ordinary handler and never uses a DOM click', () => {
  const { run, button, open, report, owner } = fixture()
  const click = vi.spyOn(button, 'click')
  run.choose('show', true)
  expect(button.dataset.liveGuideCue).toBe('show')
  expect(open).not.toHaveBeenCalled()
  vi.advanceTimersByTime(350)
  expect(open).toHaveBeenCalledOnce()
  expect(click).not.toHaveBeenCalled()
  expect(report).not.toHaveBeenCalledWith(expect.objectContaining({ event: 'APPLIED_OBSERVED' }))
  const row = mountLive()
  vi.advanceTimersByTime(100)
  expect(row.dataset.liveGuideCue).toBe('observed')
  expect(report.mock.calls.map(([r]) => r.event)).toEqual(['HIGHLIGHT', 'DISPATCH', 'APPLIED_OBSERVED'])
  expect(report.mock.calls.at(-1)?.[0]).toMatchObject({
    mode: 'show', origin: 112, generation: 3, playedSamples: 1300, actual: 'voice.local_duplex_voice'
  })
  owner.revoke()
  expect(row.dataset.liveGuideCue).toBeUndefined()
  run.choose('show', true)
  expect(open).toHaveBeenCalledOnce()
  expect(report).toHaveBeenCalledTimes(3)
})

it('Guide never navigates until the user selects the indicated ordinary control', () => {
  const { run, button, open, report } = fixture()
  run.choose('guide', true)
  vi.advanceTimersByTime(1100)
  expect(open).not.toHaveBeenCalled()
  expect(button.dataset.liveGuideCue).toBe('guide')
  button.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true }))
  run.choose('open', true)
  expect(open).toHaveBeenCalledOnce()
  mountLive()
  vi.advanceTimersByTime(100)
  expect(report.mock.calls.at(-1)?.[0]).toMatchObject({ event: 'APPLIED_OBSERVED', mode: 'guide' })
  run.dispose()
})

it('keeps the keyboard path back to the highlighted shortcut open and waits for activation', () => {
  const { run, button, open, report } = fixture()
  const guide = document.createElement('button')
  document.body.append(guide)
  guide.focus()
  run.choose('guide', true)
  vi.advanceTimersByTime(100)

  for (const key of ['Shift', 'Tab']) {
    guide.dispatchEvent(new KeyboardEvent('keydown', { key, shiftKey: true, bubbles: true }))
  }

  button.focus()
  vi.advanceTimersByTime(100)
  expect(button.dataset.liveGuideCue).toBe('guide')
  expect(open).not.toHaveBeenCalled()
  button.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }))
  run.choose('open', true)
  expect(open).toHaveBeenCalledOnce()
  mountLive()
  vi.advanceTimersByTime(100)
  expect(report.mock.calls.at(-1)?.[0]).toMatchObject({ event: 'APPLIED_OBSERVED', mode: 'guide' })
  run.dispose()
})

it.each(['revoked', 'hidden', 'covered', 'remounted', 'disabled', 'route', 'profile', 'blur', 'input', 'tour', 'no cue'])(
  'clears presentation and prevents delayed dispatch on %s', change => {
    const { owner, button, run, report, open } = fixture()
    run.choose('show', true)
    vi.advanceTimersByTime(64)

    if (change === 'revoked') { owner.revoke() }

    if (change === 'hidden') { button.setAttribute('data-pane-hidden', '') }

    if (change === 'covered') { covered = true }

    if (change === 'remounted') { button.replaceWith(button.cloneNode(false)) }

    if (change === 'disabled') { button.disabled = true }

    if (change === 'route') { current.key = 'another' }

    if (change === 'profile') { current.owner = false }

    if (change === 'blur') { window.dispatchEvent(new Event('blur')) }

    if (change === 'input') { document.body.dispatchEvent(new KeyboardEvent('keydown', { bubbles: true, key: 'Escape' })) }

    if (change === 'tour') { $tourActive.set(true) }

    if (change === 'no cue') { cue = false }
    vi.advanceTimersByTime(700)
    expect(open).not.toHaveBeenCalled()
    expect(button.dataset.liveGuideCue).toBeUndefined()
    expect(report.mock.calls.at(-1)?.[0]).toMatchObject({ event: 'CANCELLED_BEFORE_DISPATCH' })
    run.choose('open', true)
    expect(open).not.toHaveBeenCalled()
  }
)

it('waits for a cold Live status read within the original consent window', () => {
  const { run, open, report } = fixture()
  run.choose('show', true)
  vi.advanceTimersByTime(400)
  const row = mountLive()
  const check = row.querySelector('button')!
  check.disabled = true
  vi.advanceTimersByTime(5000)
  expect(report.mock.calls.at(-1)?.[0]).toMatchObject({ event: 'DISPATCH' })
  expect(row.dataset.liveGuideCue).toBeUndefined()
  check.disabled = false
  vi.advanceTimersByTime(100)
  expect(report.mock.calls.at(-1)?.[0]).toMatchObject({ event: 'APPLIED_OBSERVED' })
  expect(row.dataset.liveGuideCue).toBe('observed')
  expect(open).toHaveBeenCalledOnce()
  run.dispose()
})

it.each(['absent', 'disabled', 'ambiguous', 'foreign', 'revoked', 'changed', 'relabelled'])(
  'never upgrades an issued action with %s readback to success', failure => {
    const { run, report, open, owner } = fixture()
    run.choose('show', true)
    vi.advanceTimersByTime(400)

    if (failure !== 'absent') {
      const row = mountLive()

      if (failure === 'disabled') { row.querySelector('button')!.disabled = true }

      if (failure === 'ambiguous') { mountLive() }

      if (failure === 'foreign') { current.route = '/another' }

      if (failure === 'revoked') { owner.revoke() }

      if (failure === 'relabelled') {
        vi.advanceTimersByTime(16)
        row.querySelector('button')!.textContent = 'Different operation'
      }

      if (failure === 'changed') {
        vi.advanceTimersByTime(16)
        row.remove()
        mountLive()
      }
    }

    vi.advanceTimersByTime(15_100)
    expect(open).toHaveBeenCalledOnce()
    expect(report.mock.calls.at(-1)?.[0]).toMatchObject({ event: 'EFFECT_UNKNOWN' })
    expect(document.querySelector('[data-live-guide-cue]')).toBeNull()
  }
)

it('refuses untrusted input, overlapping tours and expired decisions', () => {
  for (const reason of ['untrusted', 'tour', 'expired']) {
    const { button, run, report, open, dismiss } = fixture()

    if (reason === 'tour') { $tourActive.set(true) }

    // Simulate a delayed expiry timer while the monotonic clock advances.
    if (reason === 'expired') { vi.spyOn(performance, 'now').mockReturnValue(performance.now() + 15_100) }
    run.choose('show', reason !== 'untrusted')
    vi.advanceTimersByTime(500)
    expect(report.mock.calls.at(-1)?.[0]).toMatchObject({ event: 'REFUSED' })
    expect(dismiss).toHaveBeenCalledOnce()
    expect(open).not.toHaveBeenCalled()
    $tourActive.set(false)
    button.remove()
  }
})

it('withdraws an unclaimed offer without creating an action receipt', () => {
  const { run, open, dismiss, report } = fixture()
  vi.advanceTimersByTime(15_100)
  expect(dismiss).toHaveBeenCalledOnce()
  run.choose('show', true)
  expect(open).not.toHaveBeenCalled()
  expect(report).not.toHaveBeenCalled()
})
