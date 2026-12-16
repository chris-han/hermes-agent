import { act, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'

import { mountBrowserRenderer } from './browser-main'
import { host } from './sdk'

vi.mock('./app', async () => {
  const { useContributions } = await import('./contrib/react/use-contributions')

  return {
    default: () => {
      const entries = useContributions('statusBar.left')
      return <>{entries.map(entry => <div key={entry.id}>{entry.render?.()}</div>)}</>
    }
  }
})

it('mounts the browser host account menu and removes it with the signed scope', () => {
  const target = document.createElement('div')
  document.body.appendChild(target)
  const previous = window.location.href
  window.history.replaceState({}, '', '/desktop')
  let unmount: (() => void) | undefined

  try {
    act(() => {
      unmount = mountBrowserRenderer(target, {
        signedWorkspaceScope: 'workspace-a',
        accountMenu: () => <button type="button">Workspace account</button>
      })
    })
    expect(screen.getByRole('button', { name: 'Workspace account' })).toBeTruthy()

    act(() => unmount?.())
    unmount = undefined
    act(() => {
      unmount = mountBrowserRenderer(target, { signedWorkspaceScope: 'workspace-b' })
    })
    expect(screen.queryByRole('button', { name: 'Workspace account' })).toBeNull()
  } finally {
    act(() => unmount?.())
    target.remove()
    window.history.replaceState({}, '', previous)
  }
})

it('navigates plugin handoffs through the mounted Workspace browser router', () => {
  const target = document.createElement('div')
  document.body.appendChild(target)
  const previous = window.location.href
  window.history.replaceState({}, '', '/desktop')
  let unmount: (() => void) | undefined

  try {
    act(() => {
      unmount = mountBrowserRenderer(target, { signedWorkspaceScope: 'workspace-a' })
    })
    act(() => host.navigate('#/interaction-workbench?node=retained'))

    expect(window.location.pathname).toBe('/desktop/interaction-workbench')
    expect(window.location.search).toBe('?node=retained')
    expect(window.location.hash).toBe('')
  } finally {
    act(() => unmount?.())
    target.remove()
    window.history.replaceState({}, '', previous)
  }
})
