import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { discoverControls, mountControl } from '@/contrib/semantic-controls'

import { presentStep, type StepEvent, type StepHost } from './presentation-step'

const cleanups: (() => void)[] = []

function scenario() {
  const element = document.createElement('button')
  element.textContent = 'Reveal schedule'
  document.body.append(element)
  const id = crypto.randomUUID()
  const state = { allowed: true, revision: '13', value: 'closed' }
  const effect = { id, value: 'open' }
  const run = vi.fn()
  const read = () => ({ id, ...state, help: 'See the due dates.', action: { id: 'reveal', effect, run } })
  const mount = mountControl(element, read)
  cleanups.push(mount)
  vi.spyOn(element, 'getBoundingClientRect').mockReturnValue(new DOMRect(20, 20, 100, 30))
  Object.defineProperty(document, 'elementFromPoint', { configurable: true, value: () => element })
  const [target] = discoverControls()
  const events: StepEvent[] = []
  const controller = new AbortController()
  const route = { path: '/review', key: 'draft-13' }

  const host: StepHost = {
    id: crypto.randomUUID(), signal: controller.signal, expiresAt: performance.now() + 5000,
    current: vi.fn(() => true), claim: vi.fn(() => false).mockReturnValueOnce(true),
    route: () => ({ ...route }), report: event => events.push(event)
  }

  const start = (actor: 'user' | 'tutor' = 'tutor', trusted = true) => {
    const step = presentStep(target, actor === 'user' ? 'guide' : 'show', actor, trusted, host)
    cleanups.push(step)

    return step
  }

  return { target, host, element, events, run, controller, read, state, route, start, mount }
}

beforeEach(() => {
  vi.useFakeTimers()
  vi.spyOn(document, 'hasFocus').mockReturnValue(true)
  const css = document.createElement('style')
  css.textContent = '[data-action-cue] { --action-cue-visible: 1; outline-width: 2px; outline-style: solid; }'
  document.head.append(css)
  cleanups.push(() => css.remove())
})

afterEach(() => {
  while (cleanups.length) { cleanups.pop()!() }
  document.body.replaceChildren()
  Reflect.deleteProperty(document, 'elementFromPoint')
  vi.restoreAllMocks()
  vi.useRealTimers()
})

describe('one observed presentation', () => {
  it('requires paint, the real owner callback and an independently changed revision before success', () => {
    const { element, events, run, state, start } = scenario()
    start()
    vi.advanceTimersByTime(100)
    expect(element.dataset.actionCue).toBe('show')
    expect(run).not.toHaveBeenCalled()
    vi.advanceTimersByTime(1000)
    expect(run).toHaveBeenCalledExactlyOnceWith()
    expect(events.map(e => e.event)).toEqual(['HIGHLIGHT', 'DISPATCH'])
    state.value = 'open'
    vi.advanceTimersByTime(80)
    expect(events).toHaveLength(2)
    state.revision = '14'
    vi.advanceTimersByTime(100)
    expect(events.at(-1)).toMatchObject({ event: 'APPLIED_OBSERVED', actor: 'tutor', actualRevision: '14', seq: 3 })
    vi.advanceTimersByTime(6000)
    expect(element.dataset.actionCue).toBeUndefined()
    start()
    expect(run).toHaveBeenCalledTimes(1)
  })

  it('does not promote a bare ack or re-run an interrupted action on a delayed result', () => {
    const { controller, events, run, start, state } = scenario()
    start()
    vi.advanceTimersByTime(1000)
    controller.abort()
    state.value = 'open'
    state.revision = '14'
    vi.advanceTimersByTime(6000)
    expect(events.at(-1)?.event).toBe('EFFECT_UNKNOWN')
    expect(run).toHaveBeenCalledTimes(1)
  })

  it('retains the admitted observation and expected effect for a read-only check after cancellation', () => {
    const { target, start, host, controller, run } = scenario()
    const receive = vi.spyOn(host, 'report')
    start()
    vi.advanceTimersByTime(1000)
    controller.abort()

    const [event, review] = receive.mock.calls.at(-1)!
    expect(event.event).toBe('EFFECT_UNKNOWN')
    expect(review?.target).toBe(target)
    expect(review?.target.effect).toEqual({ id: target.id, value: 'open' })
    expect(JSON.stringify(event)).not.toContain(target.help)
    expect(run).toHaveBeenCalledOnce()
  })

  it('times out to unknown for a successful handler with no independent witness', () => {
    const { events, run, start } = scenario()
    start()
    vi.advanceTimersByTime(6000)
    expect(events.at(-1)?.event).toBe('EFFECT_UNKNOWN')
    expect(run).toHaveBeenCalledTimes(1)
  })

  it('does not navigate for the learner or trust an untrusted click', () => {
    const { events, element, run, start } = scenario()
    start('user')
    vi.advanceTimersByTime(1000)
    element.click()
    vi.advanceTimersByTime(6000)
    expect(events.some(e => e.event === 'APPLIED_OBSERVED')).toBe(false)
    expect(run).not.toHaveBeenCalled()
  })

  it.each(['blur', 'revoke', 'interrupt', 'disable', 'navigate', 'rename', 'revision', 'replace', 'duplicate',
    'interfere', 'hidden', 'no cue', 'foreign scope'])('cancels before admission on %s', reason => {
    const { controller, element, events, host, mount, read, route, run, start, state } = scenario()
    start()
    vi.advanceTimersByTime(90)

    if (reason === 'blur') { window.dispatchEvent(new Event('blur')) }

    if (reason === 'revoke') { state.allowed = false }

    if (reason === 'interrupt') { controller.abort() }

    if (reason === 'disable') { element.disabled = true }

    if (reason === 'navigate') { route.key = 'other' }

    if (reason === 'rename') { element.textContent = 'Delete' }

    if (reason === 'revision') { state.revision = '100' }

    if (reason === 'replace') { mount() }

    if (reason === 'replace' || reason === 'duplicate') { cleanups.push(mountControl(element, read)) }

    if (reason === 'interfere') { document.dispatchEvent(new Event('pointerdown')) }

    if (reason === 'hidden') { element.setAttribute('data-pane-hidden', '') }

    if (reason === 'no cue') { delete element.dataset.actionCue }

    if (reason === 'foreign scope') { vi.mocked(host.current).mockReturnValue(false) }
    vi.advanceTimersByTime(1000)
    expect(run).not.toHaveBeenCalled()
    expect(events.at(-1)?.event).toBe('CANCELLED_BEFORE_DISPATCH')
    expect(element.dataset.actionCue).toBeUndefined()
  })

  it('refuses forged consent, actor substitution, a replayed lease or a misleading expected effect', () => {
    const { events, host, run, target } = scenario()
    presentStep(target, 'show', 'tutor', false, host)
    presentStep(target, 'guide', 'tutor', true, host)
    presentStep({ ...target, effect: { id: target.id, value: 'closed' } }, 'show', 'tutor', true, host)
    vi.mocked(host.claim).mockReset().mockReturnValue(false)
    presentStep(target, 'show', 'tutor', true, host)
    vi.advanceTimersByTime(500)
    expect(run).not.toHaveBeenCalled()
    expect(events.map(e => e.event)).toEqual(Array(4).fill('REFUSED'))
  })

  it.each(['actor', 'mode', 'extra arguments', 'invisible outline', 'hidden lease'])('rejects %s at the actual boundary', issue => {
    const { target, element, host, run, events } = scenario()
    const selection = issue === 'extra arguments' ? { ...target, args: { send: true } } : target

    if (issue === 'invisible outline') { element.style.outlineWidth = '0px' }

    if (issue === 'hidden lease') { element.inert = true; element.setAttribute('inert', '') }

    const step = presentStep(selection, issue === 'mode' ? 'send' as never : 'with',
      issue === 'actor' ? 'foreign' as never : 'tutor', true, host)

    cleanups.push(step)
    vi.advanceTimersByTime(800)
    expect(run).not.toHaveBeenCalled()
    expect(events.map(e => e.event)).not.toContain('DISPATCH')
    expect(element.dataset.actionCue).toBeUndefined()
  })

  it('revokes a completed highlight immediately on further user input and never retracts the observed result', () => {
    const { target, host, state, run, element, events } = scenario()
    run.mockImplementation(() => { state.value = 'open'; state.revision = '14' })
    cleanups.push(presentStep(target, 'with', 'tutor', true, host))
    vi.advanceTimersByTime(700)
    expect(events.at(-1)).toMatchObject({ event: 'APPLIED_OBSERVED', mode: 'with', actor: 'tutor', actualValue: 'open' })
    expect(element.dataset.actionCue).toBe('observed')
    document.dispatchEvent(new Event('pointerdown'))
    expect(element.dataset.actionCue).toBeUndefined()
    expect(events).toHaveLength(3)
  })

  it('executes the same unknown control on both sides of a reflow, reading only a new owner revision', () => {
    const { target, host, state, run, element, events, start } = scenario()
    run.mockImplementation(() => { state.value = 'open'; state.revision = String(Number(state.revision) + 1) })
    start()
    vi.advanceTimersByTime(750)
    state.value = 'closed'
    state.revision = '15'
    document.body.prepend(document.createElement('aside'))
    vi.mocked(element.getBoundingClientRect).mockReturnValue(new DOMRect(320, 100, 120, 42))
    const [moved] = discoverControls()
    expect(moved).toMatchObject({ ref: target.ref, name: target.name, help: target.help })
    cleanups.push(presentStep(moved, 'show', 'tutor', true, { ...host, id: crypto.randomUUID(), claim: () => true }))
    vi.advanceTimersByTime(800)
    expect(run).toHaveBeenCalledTimes(2)
    expect(events.filter(event => event.event === 'APPLIED_OBSERVED').map(e => e.actualRevision)).toEqual(['14', '16'])
  })
})
