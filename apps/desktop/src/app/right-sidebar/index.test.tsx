import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $activeTreeGroup, $layoutTree } from '@/components/pane-shell/tree/store'
import type { HermesReadDirResult } from '@/global'
import type * as DesktopFs from '@/lib/desktop-fs'
import { AsimovIconContext } from '@/lib/icons'
import { $projectScope, ALL_PROJECTS } from '@/store/project-scope'
import { $projectTree } from '@/store/projects'
import { $connection, $selectedStoredSessionId, $sessions, $workspaceCwdOwner, setCurrentCwd } from '@/store/session'
import { $sessionTiles } from '@/store/session-states'

import { resetProjectTreeState } from './files/use-project-tree'

import { RightSidebarPane } from './index'

const readDir = vi.fn<(path: string) => Promise<HermesReadDirResult>>()
const repoStatus = vi.fn<(cwd: string) => Promise<null>>()

const selectDesktopPaths = vi.hoisted(() => vi.fn<(options?: unknown) => Promise<string[]>>())

vi.mock('@/lib/desktop-fs', async importOriginal => ({
  ...(await importOriginal<typeof DesktopFs>()),
  selectDesktopPaths
}))

function installBridge() {
  ;(
    window as unknown as {
      hermesDesktop: {
        git: { repoStatus: typeof repoStatus }
        readDir: typeof readDir
      }
    }
  ).hermesDesktop = {
    git: { repoStatus },
    readDir
  }
}

describe('RightSidebarPane', () => {
  beforeEach(() => {
    $connection.set(null)
    $projectScope.set(ALL_PROJECTS)
    $projectTree.set([])
    $selectedStoredSessionId.set(null)
    $workspaceCwdOwner.set(null)
    resetProjectTreeState()
    readDir.mockReset()
    readDir.mockResolvedValue({
      entries: [{ isDirectory: false, name: 'README.md', path: '/repo/README.md' }]
    })
    repoStatus.mockReset()
    repoStatus.mockResolvedValue(null)
    installBridge()
    selectDesktopPaths.mockReset()
  })

  afterEach(() => {
    cleanup()
    $connection.set(null)
    $projectScope.set(ALL_PROJECTS)
    $projectTree.set([])
    $selectedStoredSessionId.set(null)
    $workspaceCwdOwner.set(null)
    setCurrentCwd('')
    resetProjectTreeState()
    delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
  })

  it('uses the selected persisted project root while preserving the previously focused session cwd', async () => {
    setCurrentCwd('/project-a')
    $projectTree.set([
      { id: 'p_a', label: 'A', path: '/project-a', repos: [], sessionCount: 1 },
      { id: 'p_b', label: 'B', path: '/project-b', repos: [], sessionCount: 1 }
    ])
    $projectScope.set('p_b')
    readDir.mockResolvedValue({
      entries: [{ isDirectory: false, name: 'B-only.md', path: '/project-b/B-only.md' }]
    })
    const onChange = vi.fn()
    render(<RightSidebarPane changeSessionCwd={onChange} onActivateFile={vi.fn()} onActivateFolder={vi.fn()} />)
    await screen.findByRole('button', { name: 'Refresh tree' })
    await waitFor(() => expect(readDir).toHaveBeenCalledWith('/project-b'))
    expect(readDir).not.toHaveBeenCalledWith('/project-a')
    expect(onChange).not.toHaveBeenCalled()
  })

  it('does not read the focused previous project if the selected project has no authorized root', async () => {
    setCurrentCwd('/project-a')
    $projectTree.set([{ id: 'p_a', label: 'A', path: '/project-a', repos: [], sessionCount: 1 }])
    $projectScope.set('p_missing')
    render(<RightSidebarPane changeSessionCwd={vi.fn()} onActivateFile={vi.fn()} onActivateFolder={vi.fn()} />)
    await waitFor(() => expect(screen.queryByRole('button', { name: 'Refresh tree' })).toBeNull())
    expect(readDir).not.toHaveBeenCalled()
  })

  it('renders the tree whenever the session has a working dir (repo or not) — no picker', async () => {
    setCurrentCwd('/repo')

    render(<RightSidebarPane changeSessionCwd={vi.fn()} onActivateFile={vi.fn()} onActivateFolder={vi.fn()} />)

    const refresh = await screen.findByRole('button', { name: 'Refresh tree' })

    readDir.mockClear()
    fireEvent.click(refresh)
    await waitFor(() => expect(readDir).toHaveBeenCalledWith('/repo'))

    // The freeform folder picker is retired.
    expect(screen.queryByRole('button', { name: 'Open folder' })).toBeNull()
  })

  it('changes the working directory from the Files root header and leaves it in place on cancel', async () => {
    Object.assign(window.hermesDesktop!, { semantierUi: true })
    setCurrentCwd('/repo')
    selectDesktopPaths.mockResolvedValueOnce([]).mockResolvedValueOnce(['/next'])
    const changeSessionCwd = vi.fn(async (cwd: string) => setCurrentCwd(cwd))

    render(
      <AsimovIconContext.Provider value>
        <RightSidebarPane changeSessionCwd={changeSessionCwd} onActivateFile={vi.fn()} onActivateFolder={vi.fn()} />
      </AsimovIconContext.Provider>
    )

    const change = await screen.findByRole('button', {
      name: 'Change working directory'
    })

    expect(change.parentElement?.textContent).toContain('repo')
    fireEvent.click(change)
    await waitFor(() =>
      expect(selectDesktopPaths).toHaveBeenCalledWith(expect.objectContaining({ defaultPath: '/repo' }))
    )
    expect(changeSessionCwd).not.toHaveBeenCalled()

    fireEvent.click(change)
    await waitFor(() => expect(changeSessionCwd).toHaveBeenCalledWith('/next', undefined))
    await waitFor(() => expect(readDir).toHaveBeenCalledWith('/next'))
    expect(change.parentElement?.textContent).toContain('next')
  })

  it('does not read a retained cwd while it belongs to a previous session', async () => {
    $selectedStoredSessionId.set('new-session')
    $workspaceCwdOwner.set('previous-session')
    setCurrentCwd('/home/doug/default-profile-workspace')

    render(<RightSidebarPane changeSessionCwd={vi.fn()} onActivateFile={vi.fn()} onActivateFolder={vi.fn()} />)

    await waitFor(() => expect(screen.queryByRole('button', { name: 'Refresh tree' })).toBeNull())
    expect(readDir).not.toHaveBeenCalled()
  })

  it('shows no tree for a detached chat (no working dir)', async () => {
    setCurrentCwd('')

    render(<RightSidebarPane changeSessionCwd={vi.fn()} onActivateFile={vi.fn()} onActivateFolder={vi.fn()} />)

    await waitFor(() => expect(screen.queryByRole('button', { name: 'Refresh tree' })).toBeNull())
    expect(readDir).not.toHaveBeenCalled()
  })

  it('reads the focused tile workspace cwd when a tile tab is focused', async () => {
    $selectedStoredSessionId.set('main-session')
    $workspaceCwdOwner.set('main-session')
    setCurrentCwd('/repo-main')

    $sessions.set([{ cwd: '/repo-tile', id: 'tile-session' } as any])
    $sessionTiles.set([
      {
        storedSessionId: 'tile-session',
        runtimeId: 'rt-tile',
        workspaceMode: 'sessions'
      } as any
    ])
    $layoutTree.set({
      id: 'grp-1',
      type: 'group',
      panes: ['session-tile:tile-session'],
      active: 'session-tile:tile-session'
    } as any)
    $activeTreeGroup.set('grp-1')

    render(<RightSidebarPane changeSessionCwd={vi.fn()} onActivateFile={vi.fn()} onActivateFolder={vi.fn()} />)

    const refresh = await screen.findByRole('button', { name: 'Refresh tree' })
    readDir.mockClear()
    repoStatus.mockClear()
    fireEvent.click(refresh)
    await waitFor(() => {
      expect(readDir).toHaveBeenCalledWith('/repo-tile')
      expect(repoStatus).toHaveBeenCalledWith('/repo-tile')
    })
  })

  it('keeps the focused tile workspace cwd even when clicking into the sidebar group', async () => {
    $selectedStoredSessionId.set('main-session')
    $workspaceCwdOwner.set('main-session')
    setCurrentCwd('/repo-main')

    $sessions.set([{ cwd: '/repo-tile', id: 'tile-session' } as any])
    $sessionTiles.set([
      {
        storedSessionId: 'tile-session',
        runtimeId: 'rt-tile',
        workspaceMode: 'sessions'
      } as any
    ])
    $layoutTree.set({
      id: 'grp-main',
      type: 'group',
      panes: ['workspace', 'session-tile:tile-session'],
      active: 'session-tile:tile-session'
    } as any)
    // User clicks into the files sidebar group:
    $activeTreeGroup.set('grp-files')

    render(<RightSidebarPane changeSessionCwd={vi.fn()} onActivateFile={vi.fn()} onActivateFolder={vi.fn()} />)

    const refresh = await screen.findByRole('button', { name: 'Refresh tree' })
    readDir.mockClear()
    repoStatus.mockClear()
    fireEvent.click(refresh)
    await waitFor(() => {
      expect(readDir).toHaveBeenCalledWith('/repo-tile')
      expect(repoStatus).toHaveBeenCalledWith('/repo-tile')
    })
  })
})
