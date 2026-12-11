import { cleanup, render } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { TitlebarIcon } from '@/app/shell/titlebar-icon'
import { AsimovIconContext } from '@/lib/icons'

import { Codicon } from './codicon'

afterEach(cleanup)

it.each(['add', 'account', 'empty-window', 'chevron-right', 'check', 'settings-gear', 'layout-sidebar-left', 'globe', 'list-unordered'])(
  'renders the shared %s utility glyph through the Semantier Thin boundary',
  name => {
    const { container } = render(
      <AsimovIconContext.Provider value>
        <Codicon aria-label={name} className="text-(--ui-text-tertiary) size-3.5" name={name} size="0.875rem" />
      </AsimovIconContext.Provider>
    )

    const icon = container.querySelector('svg')

    expect(container.querySelector('i.codicon')).toBeNull()
    expect(icon?.getAttribute('viewBox')).toBe('0 0 256 256')
    expect(icon?.getAttribute('fill')).toBe('currentColor')
    expect(icon?.getAttribute('class')).toContain('size-3.5')
    expect(icon?.getAttribute('aria-hidden')).toBe('true')
  }
)

it.each(['chrome-close', 'gripper', 'n8n'])(
  'preserves specialized %s glyph behavior in Semantier chrome',
  name => {
    const { container } = render(
      <AsimovIconContext.Provider value>
        <Codicon name={name} />
      </AsimovIconContext.Provider>
    )

    expect(container.querySelector(`i.codicon-${name}`)).not.toBeNull()
    expect(container.querySelector('svg')).toBeNull()
  }
)

it('keeps upstream Codicon behavior outside the Semantier theme', () => {
  const { container } = render(<Codicon name="add" />)

  expect(container.querySelector('i.codicon-add')).not.toBeNull()
  expect(container.querySelector('svg')).toBeNull()
})

it('routes the shared titlebar wrapper through the same Phosphor Thin owner', () => {
  const { container } = render(
    <AsimovIconContext.Provider value>
      <TitlebarIcon name="settings-gear" size={14} />
    </AsimovIconContext.Provider>
  )

  expect(container.querySelector('i.codicon-settings-gear')).toBeNull()
  expect(container.querySelector('svg')?.getAttribute('viewBox')).toBe('0 0 256 256')
})
