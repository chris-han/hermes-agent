import { render, screen } from '@testing-library/react'
import { describe, expect, it } from 'vitest'

import { DesktopRendererProviders } from './renderer-root'

describe('DesktopRendererProviders', () => {
  it('mounts the supplied host router content under the shared renderer providers', () => {
    render(
      <DesktopRendererProviders>
        <main data-testid="renderer-route">Shared Desktop route</main>
      </DesktopRendererProviders>
    )

    expect(screen.getByTestId('renderer-route').textContent).toBe('Shared Desktop route')
  })
})
