import { type Observation, observeControl, resolveControl } from '@/contrib/semantic-controls'

export type Mode = 'show' | 'guide' | 'with'
export type Actor = 'user' | 'tutor'
export type Outcome = 'APPLIED_OBSERVED' | 'REFUSED' | 'CANCELLED_BEFORE_DISPATCH' | 'EFFECT_UNKNOWN'

export interface StepEvent {
  id: string
  seq: number
  mode: Mode
  actor: Actor
  event: Outcome | 'HIGHLIGHT' | 'DISPATCH'
  target: string
  revision: string
  ref: string
  operation?: string
  actual?: string
  actualRef?: string
  actualRevision?: string
  actualValue?: string
  now: number
  at: string
}

/** Local observation only. Never include the owner metadata in diagnostics. */
export interface EffectReview {
  target: Observation
  seen?: string
  arrival?: string
}

export interface StepHost {
  id: string
  signal: AbortSignal
  expiresAt: number
  claim(): boolean
  current(): boolean
  route(): { key: string; path: string }
  report(event: StepEvent, review?: EffectReview): void
}

function painted(node: HTMLElement, cue: string) {
  const style = getComputedStyle(node)

  return node.dataset.actionCue === cue && style.getPropertyValue('--action-cue-visible').trim() === '1' &&
    style.outlineStyle === 'solid' && parseFloat(style.outlineWidth) > 0
}

/** Run just one consented presentation on this window. The observed effect
 * comes from a later sample of the owner's mounted view, never its return. */
export function presentStep(target: Observation, mode: Mode, actor: Actor, trusted: boolean, host: StepHost) {
  const initial = host.route()
  const lifetime = new AbortController()
  const { signal } = lifetime
  const effect = target.effect
  const source = resolveControl(target)
  let seq = 0
  let frame = 0
  let timeout: ReturnType<typeof setTimeout>
  let onset: number | undefined
  let admitted = false
  let arrived: string | undefined
  let witness: Observation | undefined
  let cue: HTMLElement | undefined

  function report(event: StepEvent['event'], actual?: Observation) {
    const { id, revision, ref, operation } = target
    host.report({
      id: host.id, event, seq: ++seq, mode, actor, target: id, revision, ref, operation,
      actual: actual?.id, actualRef: actual?.ref, actualRevision: actual?.revision, actualValue: actual?.value,
      now: performance.now(), at: new Date().toISOString()
    }, event === 'EFFECT_UNKNOWN' ? { target, seen: witness?.ref, arrival: arrived } : undefined)
  }

  function clear() {
    if (cue) { delete cue.dataset.actionCue }
    cue = undefined
  }

  function finish(outcome: Outcome) {
    if (signal.aborted) { return }
    lifetime.abort()
    cancelAnimationFrame(frame)
    clearTimeout(timeout)
    const confirmed = outcome === 'APPLIED_OBSERVED'
    const last = cue

    if (!confirmed) { clear() }
    else if (last) {
      // Leave the verified destination visible briefly, without holding input.
      const after = new AbortController()
      const options = { signal: after.signal, capture: true }

      const remove = () => {
        if (after.signal.aborted) { return }
        after.abort()
        clearTimeout(timer)

        if (last.dataset.actionCue === 'observed' && last.dataset.cueOwner === host.id) {
          delete last.dataset.actionCue
          delete last.dataset.cueOwner
        }
      }

      const timer = setTimeout(remove, 1150)
      last.dataset.cueOwner = host.id
      host.signal.addEventListener('abort', remove, options)

      for (const action of ['blur', 'hashchange', 'popstate', 'visibilitychange', 'pointerdown', 'keydown', 'wheel']) {
        window.addEventListener(action, remove, options)
      }
    }

    report(outcome, confirmed ? witness : undefined)
  }

  function cancel() {
    finish(admitted ? 'EFFECT_UNKNOWN' : 'CANCELLED_BEFORE_DISPATCH')
  }

  function current() {
    return !signal.aborted && !host.signal.aborted && performance.now() < host.expiresAt &&
      !document.hidden && document.hasFocus() && host.current()
  }

  function atSource() {
    const route = host.route()

    return route.path === initial.path && route.key === initial.key
  }

  function dispatch() {
    const fresh = resolveControl(target)

    if (admitted || onset === undefined || !current() || !atSource() || !fresh?.run ||
      fresh.element !== cue || !painted(cue, mode)) { return cancel() }

    clear()
    admitted = true
    report('DISPATCH')

    if (signal.aborted || actor === 'user') { return }

    try {
      fresh.run()
    } catch {
      cancel()
    }
  }

  function observe() {
    if (!effect) { return cancel() }
    const route = host.route()

    if (effect.destination) {
      if (!arrived && atSource()) { return }

      if (route.path !== effect.destination || route.key === initial.key ||
        (arrived && route.key !== arrived)) { return cancel() }

      arrived = route.key
    } else if (!atSource()) { return cancel() }

    if (witness) {
      if (!cue || !painted(cue, 'observed') || resolveControl(witness)?.element !== cue) { return cancel() }

      return finish('APPLIED_OBSERVED')
    }

    const actual = observeControl(effect.id)

    if (!actual || actual.value !== effect.value) { return }

    if (actual.id === target.id && (actual.ref !== target.ref || actual.revision === target.revision)) { return }
    const destination = resolveControl(actual)

    if (!destination) { return }
    witness = actual
    cue = destination.element
    cue.dataset.actionCue = 'observed'
  }

  function paint() {
    if (!current()) { return cancel() }

    if (admitted) { observe() }
    else if (!atSource() || !cue || !painted(cue, mode) || resolveControl(target)?.element !== cue) { return cancel() }
    else if (onset === undefined) {
      onset = performance.now()
      report('HIGHLIGHT')
    } else if (actor === 'tutor' && performance.now() - onset >= 540) { dispatch() }

    if (!signal.aborted) { frame = requestAnimationFrame(paint) }
  }

  function input(event: Event) {
    if (actor === 'user' && !admitted && event.isTrusted) {
      if (event instanceof KeyboardEvent && ['Tab', 'Shift'].includes(event.key)) { return }

      if (cue && event.composedPath().includes(cue)) {
        if (event.type === 'click') { return dispatch() }

        if (!(event instanceof KeyboardEvent) || ['Enter', ' '].includes(event.key)) { return }
      }
    }

    cancel()
  }

  if (!trusted || !['show', 'guide', 'with'].includes(mode) || !['tutor', 'user'].includes(actor) ||
    !effect || !target.operation || !source?.run || !current() || (mode === 'guide' && actor !== 'user') ||
    (mode === 'show' && actor !== 'tutor') || (effect.id === target.id && effect.value === target.value) ||
    (effect.id !== target.id && observeControl(effect.id)?.value === effect.value) || !host.claim()) {
    finish('REFUSED')

    return cancel
  }

  const options = { capture: true, signal }
  window.addEventListener('blur', cancel, { signal })
  document.addEventListener('visibilitychange', cancel, { signal })
  host.signal.addEventListener('abort', cancel, { signal })
  document.addEventListener('pointerdown', input, options)
  document.addEventListener('keydown', input, options)
  document.addEventListener('click', input, options)
  document.addEventListener('wheel', cancel, options)
  timeout = setTimeout(cancel, host.expiresAt - performance.now())
  cue = source.element
  cue.dataset.actionCue = mode
  frame = requestAnimationFrame(paint)

  return cancel
}
