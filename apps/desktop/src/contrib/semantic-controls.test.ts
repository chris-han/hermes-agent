import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { registry } from './registry'
import { discoverControls, mountControl, observeControl, resolveControl } from './semantic-controls'

const dispose: (() => void)[] = []
let front: HTMLElement
let offset = 15

function specimen() {
  const id = 'review.' + crypto.randomUUID()
  const node = document.createElement('button')
  node.textContent = 'Expand assumptions'
  const run = vi.fn()
  const state = { revision: 'draft:5', value: 'collapsed', allowed: true }

  const read = () => ({
    id, ...state, help: 'See the assumptions behind this estimate.',
    action: { id: 'expand', effect: { id, value: 'expanded' }, run }
  })

  front = node
  document.body.append(node)
  dispose.push(mountControl(node, read))

  return { id, node, run, state, read }
}

beforeEach(() => {
  vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(() => new DOMRect(offset, 10, 70, 24))
  Object.defineProperty(document, 'elementFromPoint', { configurable: true, value: () => front })
})

afterEach(() => {
  for (const off of dispose.splice(0)) { off() }
  document.body.replaceChildren()
  Reflect.deleteProperty(document, 'elementFromPoint')
  vi.restoreAllMocks()
})

describe('mounted semantic controls', () => {
  it('observes a labelled group as a destination without making the group or its decisions actionable', () => {
    const id = crypto.randomUUID()
    const group = document.createElement('div')
    group.setAttribute('role', 'group')
    group.setAttribute('aria-label', 'Choose next step')
    group.append(document.createElement('button'))
    document.body.append(group)
    front = group
    const view = { id, value: 'waiting', revision: '1', help: 'You own this choice.', allowed: true }
    const release = mountControl(group, () => view)

    expect(discoverControls()).toEqual([])
    expect(observeControl(id)).toMatchObject({ role: 'group', name: 'Choose next step', value: 'waiting' })
    group.removeAttribute('aria-label')
    expect(observeControl(id)).toBeUndefined()
    release()
    group.setAttribute('aria-label', 'Confirm')
    dispose.push(mountControl(group, () => ({
      ...view, action: { id: 'confirm', effect: { id, value: 'done' }, run: vi.fn() }
    })))
    expect(discoverControls()).toEqual([])
    expect(observeControl(id)).toBeUndefined()
  })

  it('finds an unknown owner and its current help without dispatching or publishing a callable', () => {
    const { id, node, run } = specimen()
    const [found] = discoverControls()

    expect(found).toMatchObject({
      id, name: node.textContent, help: 'See the assumptions behind this estimate.', role: 'button',
      revision: 'draft:5', value: 'collapsed', operation: 'expand', effect: { id, value: 'expanded' }
    })
    expect(Object.values(found).some(v => typeof v === 'function' || v instanceof Node)).toBe(false)
    offset = 300
    document.body.prepend(document.createElement('nav'))
    expect(resolveControl(found)?.element).toBe(node)
    expect(run).not.toHaveBeenCalled()
    node.remove()
    expect(observeControl(id)).toBeUndefined()
  })

  it.each(['disabled', 'foreign', 'covered', 'hidden', 'stale', 'changed name', 'changed value', 'unmounted'])(
    'refuses %s evidence at point of use', reason => {
      const { node, state } = specimen()
      const [snapshot] = discoverControls()

      if (reason === 'disabled') { node.disabled = true }

      if (reason === 'foreign') { state.allowed = false }

      if (reason === 'covered') { front = document.body }

      if (reason === 'hidden') { node.hidden = true }

      if (reason === 'stale') { state.revision = 'draft:6' }

      if (reason === 'changed name') { node.textContent = 'Approve' }

      if (reason === 'changed value') { state.value = 'expanded' }

      if (reason === 'unmounted') { dispose.pop()!() }
      expect(resolveControl(snapshot)).toBeUndefined()
    }
  )

  it('does not resolve a second mount of the same identity, an invented operation or a plugin data record', () => {
    const { id, node, read } = specimen()
    const [original] = discoverControls()
    expect(resolveControl({ ...original, operation: 'send' })).toBeUndefined()
    const remove = mountControl(node, read)
    expect(discoverControls()).toEqual([])
    expect(observeControl(id)).toBeUndefined()
    remove()
    expect(observeControl(id)?.ref).toBe(original.ref)
    dispose.push(registry.register({ id: 'invented', area: 'semantic.controls', source: 'plugin:foreign',
      data: { element: node, read } }))
    expect(discoverControls()).toEqual([original])
  })
})
