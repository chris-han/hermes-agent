import { fireEvent, render } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { AsimovIntrinsicRailIndicator, AsimovOperationsRail, AsimovRailIndicator, OperationsObjectTabs } from './asimov-allocated-rail'

const rectangle = (left: number, width: number) =>
  ({ x: left, y: 0, left, right: left + width, top: 0, bottom: 24, width, height: 24, toJSON: () => ({}) }) as DOMRect

function Global({ active, labels }: { active: number; labels: string[] }) {
  return <nav data-global-test="">
    {labels.map((label, i) => <button data-asimov-rail-cell="" key={i}>
      <span data-cell={i} data-slot="line-tab-label">{label}</span>
    </button>)}
    <AsimovIntrinsicRailIndicator count={labels.length} selected={active} />
  </nav>
}

describe('intrinsic global navigation and allocated workbench tabs', () => {
  afterEach(() => vi.restoreAllMocks())

  it('covers each intrinsic visual slot through adjoining label-gap midpoints on one persistent indicator', () => {
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
      if (this.hasAttribute('data-global-test')) {return rectangle(100, 196)}

      if (this.getAttribute('data-cell') === '0') {return rectangle(108, 30)}

      if (this.getAttribute('data-cell') === '1') {return rectangle(162, 77)}

      if (this.getAttribute('data-cell') === '2') {return rectangle(263, 25)}

      return rectangle(0, 0)
    })
    const rendered = render(<Global active={0} labels={['Chat', 'Capabilities', 'More']} />)
    const indicator = rendered.container.querySelector<HTMLElement>('[data-intrinsic-rail-indicator]')
    expect(indicator?.style.getPropertyValue('--rail-tab-offset')).toBe('0px')
    expect(indicator?.style.getPropertyValue('--rail-tab-width')).toBe('50px')
    rendered.rerender(<Global active={1} labels={['Chat', 'Capabilities', 'More']} />)
    expect(rendered.container.querySelector('[data-intrinsic-rail-indicator]')).toBe(indicator)
    expect(indicator?.style.getPropertyValue('--rail-tab-offset')).toBe('50px')
    expect(indicator?.style.getPropertyValue('--rail-tab-width')).toBe('101px')
    rendered.rerender(<Global active={2} labels={['Chat', 'Capabilities', 'More']} />)
    expect(rendered.container.querySelector('[data-intrinsic-rail-indicator]')).toBe(indicator)
    expect(indicator?.style.getPropertyValue('--rail-tab-offset')).toBe('151px')
    expect(indicator?.style.getPropertyValue('--rail-tab-width')).toBe('45px')
    rendered.rerender(<Global active={-1} labels={['Chat', 'Capabilities', 'More']} />)
    expect(indicator?.getAttribute('data-indicator-positioned')).toBe('false')
  })

  it('uses visual-neighbor midpoints in RTL rather than DOM order', () => {
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
      if (this.hasAttribute('data-global-test')) {return rectangle(100, 196)}

      if (this.getAttribute('data-cell') === '0') {return rectangle(263, 25)}

      if (this.getAttribute('data-cell') === '1') {return rectangle(162, 77)}

      if (this.getAttribute('data-cell') === '2') {return rectangle(108, 30)}

      return rectangle(0, 0)
    })
    const rendered = render(<Global active={0} labels={['أ', 'باء', 'جيم']} />)
    const indicator = rendered.container.querySelector<HTMLElement>('[data-intrinsic-rail-indicator]')
    expect(indicator?.style.getPropertyValue('--rail-tab-offset')).toBe('151px')
    expect(indicator?.style.getPropertyValue('--rail-tab-width')).toBe('45px')
  })

  it('preserves equal slot geometry of the workbench tab rail', () => {
    const rendered = render(<AsimovRailIndicator count={4} selected={2} />)
    const indicator = rendered.container.querySelector<HTMLElement>('[data-slot="tab-indicator"]')
    expect(indicator?.style.getPropertyValue('--rail-tab-width')).toBe('25%')
    expect(indicator?.style.getPropertyValue('--rail-tab-offset')).toBe('200%')
    expect(indicator?.hasAttribute('data-intrinsic-rail-indicator')).toBe(false)
  })
})

it('uses one Operations row and skips the unavailable Resources tab', () => {
  const select = vi.fn()

  const { getAllByRole, getByRole } = render(<AsimovOperationsRail controlsRef={() => {}}
    tabs={<OperationsObjectTabs onChange={select} organization={false} zh={false} />} />)

  expect(getAllByRole('tab').map(tab => tab.textContent)).toEqual(['Tasks', 'Organization', 'Resources'])
  const resources = getByRole('tab', { name: 'Resources' })
  expect(resources.hasAttribute('disabled')).toBe(true)
  fireEvent.click(resources)
  expect(select).not.toHaveBeenCalled()
  fireEvent.keyDown(getByRole('tab', { name: 'Tasks' }), { key: 'ArrowLeft' })
  expect(select).toHaveBeenCalledWith(true)
})


it('activates the same Resources tab only when its host supplies the owner route', () => {
  const select = vi.fn()
  const open = vi.fn()
  const rendered = render(<OperationsObjectTabs onChange={select} onResources={open} resources={false} organization={false} zh={false} />)
  fireEvent.click(rendered.getByRole('tab', { name: 'Resources' }))
  expect(open).toHaveBeenCalledTimes(1)
  rendered.rerender(<OperationsObjectTabs onChange={select} onResources={open} resources organization={false} zh={false} />)
  expect(rendered.getByRole('tab', { name: 'Resources' }).getAttribute('aria-selected')).toBe('true')
  fireEvent.click(rendered.getByRole('tab', { name: 'Tasks' }))
  expect(select).toHaveBeenCalledWith(false)
})
