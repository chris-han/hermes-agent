import { act, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { Command, CommandInput, CommandItem, CommandList } from './command'

// jsdom omits scrollIntoView, which cmdk uses for keyboard/selection scrolling.
const originalScroll = Object.getOwnPropertyDescriptor(HTMLElement.prototype,'scrollIntoView')
beforeEach(()=>Object.defineProperty(HTMLElement.prototype,'scrollIntoView',{ configurable:true,value:vi.fn() }))
afterEach(()=>{
  if(originalScroll) {Object.defineProperty(HTMLElement.prototype,'scrollIntoView',originalScroll)}
  else {Reflect.deleteProperty(HTMLElement.prototype,'scrollIntoView')}
})

it('quiet cmdk list blocks hover selection but permits a stationary deliberate click and preserves disabled items', async () => {
  const pick = vi.fn()
  const disabled = vi.fn()
  render(<Command>
    <CommandInput aria-label="Find command" />
    <CommandList>
      <CommandItem value="alpha">Alpha</CommandItem>
      <CommandItem onSelect={pick} value="files">Show file browser</CommandItem>
      <CommandItem disabled onSelect={disabled} value="disabled">Unavailable</CommandItem>
    </CommandList>
  </Command>)
  const alpha=screen.getByRole('option',{name:'Alpha'})
  const files=screen.getByRole('option',{name:'Show file browser'})
  const unavailable=screen.getByRole('option',{name:'Unavailable'})
  await waitFor(()=>expect(alpha.getAttribute('aria-selected')).toBe('true'))
  expect(files.closest('[data-slot="command-list"]')?.classList.contains('pointer-events-none')).toBe(false)
  expect(files.getAttribute('data-disabled')).toBe('false')
  fireEvent.pointerMove(files)
  expect(alpha.getAttribute('aria-selected')).toBe('true')
  // No prior mousemove or wheel; a deliberate click still activates.
  fireEvent.click(files)
  expect(pick).toHaveBeenCalledTimes(1)
  expect(unavailable.getAttribute('aria-disabled')).toBe('true')
  expect(unavailable.className).toContain('data-[disabled=true]:pointer-events-none')
  fireEvent.click(unavailable)
  expect(disabled).not.toHaveBeenCalled()
  act(()=>{window.dispatchEvent(new MouseEvent('mousemove',{bubbles:true}))})
  fireEvent.pointerMove(alpha)
  await waitFor(()=>expect(alpha.getAttribute('aria-selected')).toBe('true'))
})
