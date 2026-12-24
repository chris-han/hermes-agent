import { render } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { AsimovIntrinsicRailIndicator, AsimovRailIndicator } from './asimov-allocated-rail'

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

  it('tracks actual unequal label geometry on one persistent indicator', () => {
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockImplementation(function (this: HTMLElement) {
      if (this.hasAttribute('data-global-test')) {return rectangle(100, 300)}

      if (this.getAttribute('data-cell') === '0') {return rectangle(108, 30)}

      if (this.getAttribute('data-cell') === '1') {return rectangle(162, 77)}

      return rectangle(0, 0)
    })
    const rendered = render(<Global active={0} labels={['Chat', 'Capabilities']} />)
    const indicator = rendered.container.querySelector<HTMLElement>('[data-intrinsic-rail-indicator]')
    expect(indicator?.style.getPropertyValue('--rail-tab-offset')).toBe('8px')
    expect(indicator?.style.getPropertyValue('--rail-tab-width')).toBe('30px')
    rendered.rerender(<Global active={1} labels={['Chat', 'Capabilities']} />)
    expect(rendered.container.querySelector('[data-intrinsic-rail-indicator]')).toBe(indicator)
    expect(indicator?.style.getPropertyValue('--rail-tab-offset')).toBe('62px')
    expect(indicator?.style.getPropertyValue('--rail-tab-width')).toBe('77px')
    rendered.rerender(<Global active={-1} labels={['Chat', 'Capabilities']} />)
    expect(indicator?.getAttribute('data-indicator-positioned')).toBe('false')
  })

  it('preserves equal slot geometry of the workbench tab rail', () => {
    const rendered = render(<AsimovRailIndicator count={4} selected={2} />)
    const indicator = rendered.container.querySelector<HTMLElement>('[data-slot="tab-indicator"]')
    expect(indicator?.style.getPropertyValue('--rail-tab-width')).toBe('25%')
    expect(indicator?.style.getPropertyValue('--rail-tab-offset')).toBe('200%')
    expect(indicator?.hasAttribute('data-intrinsic-rail-indicator')).toBe(false)
  })
})
