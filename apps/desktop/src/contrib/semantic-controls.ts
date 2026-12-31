import { useCallback, useLayoutEffect, useRef } from 'react'

import { isElementInHiddenPane } from '@/components/pane-shell/pane-visibility'

import { registry } from './registry'

/** Internal, mounted presentations only. The owner closes over the permitted
 * arguments. A label, plugin payload or shortcut never supplies a handler. */
interface Effect {
  id: string
  value: string
  destination?: string
}

export interface SemanticControl {
  id: string
  help: string
  revision: string
  value: string
  allowed: boolean
  terms?: readonly string[]
  action?: { id: string; effect: Effect; run(): void }
}

export interface Observation {
  readonly ref: string
  readonly id: string
  readonly name: string
  readonly role: 'button' | 'group'
  readonly help: string
  readonly revision: string
  readonly value: string
  readonly terms: readonly string[]
  readonly operation?: string
  readonly effect?: Readonly<Effect>
}

const area = 'semantic.controls'

class Mount {
  constructor(readonly element: HTMLElement, readonly read: () => SemanticControl | null) {}
}

export function mountControl(element: HTMLElement, read: Mount['read']) {
  // Registration IDs are per mount. Equal semantic IDs must remain ambiguous
  // instead of replacing each other in the contribution registry.
  return registry.register({ area, id: crypto.randomUUID(), source: 'core', data: new Mount(element, read) })
}

export function useSemanticControl(control?: SemanticControl) {
  const current = useRef<SemanticControl | null>(null)
  const version = useRef(0)
  const eligible = Boolean(control)

  // A return to a previous value does not revive an old offer.
  useLayoutEffect(() => {
    version.current++
  }, [control?.id, control?.revision, control?.value, control?.allowed, control?.action?.id])

  useLayoutEffect(() => {
    // Expose only a per-mount sequence. An owner's revision can contain
    // profile or object identifiers which do not belong in diagnostics.
    current.current = control ? { ...control, revision: control.revision && String(version.current) } : null

    return () => { current.current = null }
  }, [control])

  return useCallback((element: HTMLElement | null) => {
    if (eligible && element) { return mountControl(element, () => current.current) }
  }, [eligible])
}

function visible(element: HTMLElement) {
  if (element.ownerDocument !== document || !element.isConnected || isElementInHiddenPane(element) ||
    element.closest('[hidden],[inert],[aria-hidden="true"],[aria-disabled="true"],:disabled')) { return false }

  if (element.checkVisibility && !element.checkVisibility({ checkOpacity: true, checkVisibilityCSS: true })) { return false }
  const { width, height, x, y } = element.getBoundingClientRect()
  const style = getComputedStyle(element)

  return width > 0 && height > 0 && style.visibility === 'visible' && style.opacity !== '0' &&
    element.contains(document.elementFromPoint(x + width / 2, y + height / 2))
}

function sample() {
  const result = new Map<string, { view: Observation; element: HTMLElement; run?: () => void } | null>()

  for (const { data, id: ref, source } of registry.getArea(area)) {
    if (source !== 'core' || !(data instanceof Mount) || !visible(data.element)) { continue }
    const control = data.read()

    if (!control?.allowed || !control.id || !control.revision) { continue }
    const { id, revision, value, help, action, terms } = control
    const { element } = data
    const role = element instanceof HTMLButtonElement ? 'button' : element.getAttribute('role')

    // A question can be witnessed without ever registering its decisions.
    if (role !== 'button' && role !== 'group') { continue }

    if (!(element instanceof HTMLButtonElement) && (action || role !== 'group')) { continue }

    if (element instanceof HTMLButtonElement && element.hasAttribute('role') && element.getAttribute('role') !== role) { continue }

    const name = (element.getAttribute('aria-label') ?? (role === 'button' ? element.textContent : '')).trim()

    if (!name || !help.trim()) { continue }

    const view: Observation = Object.freeze({
      id, ref, revision, name, role, value, help, terms: Object.freeze([...(terms ?? [])]),
      operation: action?.id, effect: action && Object.freeze({ ...action.effect })
    })

    result.set(id, result.has(id) ? null : { view, element: data.element, run: action?.run })
  }

  return result
}

export function discoverControls(): Observation[] {
  return Array.from(sample().values()).flatMap(item => item?.view.operation ? [item.view] : [])
}

export function observeControl(id: string) {
  return sample().get(id)?.view
}

/** Revalidate the complete offer against committed UI state. No lookup by
 * text, DOM selector, geometry or user-supplied operation identifier. */
export function resolveControl(previous: Observation) {
  const item = sample().get(previous.id)

  if (!item) { return }
  const { view } = item

  if (Object.keys(previous).every(key => Object.hasOwn(view, key)) &&
    (!previous.effect || Object.keys(previous.effect).every(key => view.effect && Object.hasOwn(view.effect, key))) &&
    view.ref === previous.ref && view.revision === previous.revision && view.value === previous.value &&
    view.name === previous.name && view.role === previous.role && view.help === previous.help &&
    view.terms.length === previous.terms.length && view.terms.every((term, i) => term === previous.terms[i]) &&
    view.operation === previous.operation && view.effect?.id === previous.effect?.id &&
    view.effect?.value === previous.effect?.value && view.effect?.destination === previous.effect?.destination) {
    return item
  }
}
