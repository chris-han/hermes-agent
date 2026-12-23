import {
  type ComponentType,
  Fragment,
  type ReactNode,
  useLayoutEffect,
  useSyncExternalStore,
} from 'react'
import { createPortal } from 'react-dom'

import { Button } from '@/components/ui/button'

// Each signed renderer owns its own outlets. Keeping the portal target when a
// pane folds preserves the clause search, reading position and unfinished note.
export function createTaskPanes(RailFrame: ComponentType<{ children: ReactNode }> = Fragment) {
  let title: string | null = null
  let inspectorCount = 0
  type Side = 'canvas' | 'inspector' | 'sidebar' | 'files'
  type FileLabels = { deliverables: string; projectFiles: string }
  type FileProjection = { scope: string; owner: symbol; labels: FileLabels; mode: 'task' | 'project' }
  let show: ((side: Side) => void) | null = null
  let hostDeliveryIntent: (() => () => boolean) | null = null
  let fileProjection: FileProjection | null = null
  const listeners = new Set<() => void>()

  const subscribe = (listener: () => void) => {
    listeners.add(listener)

    return () => {
      listeners.delete(listener)
    }
  }

  const snapshot = () => title
  const useTitle = () => useSyncExternalStore(subscribe, snapshot)
  const hasInspector = () => inspectorCount > 0
  const filesSnapshot = () => fileProjection
  const notify = () => listeners.forEach(fn => fn())

  function publish(next: string | null) {
    title = next
    notify()
  }

  function outlet() {
    const element = document.createElement('div')
    element.className = 'h-full min-h-0 min-w-0 overflow-auto'

    return {
      element,
      mount(node: HTMLDivElement | null) {
        if (node) {node.appendChild(element)}
        else {element.remove()}
      },
    }
  }

  const slots = { sidebar: outlet(), inspector: outlet(), files: outlet() }

  function Pane({
    side,
    children,
  }: {
    side: keyof typeof slots
    children: ReactNode
  }) {
    const activeTitle = useTitle()
    const activeInspector = useSyncExternalStore(subscribe, hasInspector)
    const files = useSyncExternalStore(subscribe, filesSnapshot)
    if (side === 'files') {
      if (!files) {return children}
      const select = (mode: FileProjection['mode']) => {
        if (fileProjection !== files) {return}
        fileProjection = { ...files, mode }
        notify()
      }
      return (
        <div className="flex h-full min-h-0 min-w-0 flex-col overflow-hidden">
          <div className="flex shrink-0 items-center gap-1 border-b border-border px-2 py-1">
            <Button aria-pressed={files.mode === 'task'} onClick={() => select('task')} size="xs" variant="ghost">
              {files.labels.deliverables}
            </Button>
            <Button aria-pressed={files.mode === 'project'} onClick={() => select('project')} size="xs" variant="ghost">
              {files.labels.projectFiles}
            </Button>
          </div>
          {files.mode === 'task' ? (
            <div className="min-h-0 flex-1 overflow-hidden" data-slot="workspace-global-task-files" ref={slots.files.mount} />
          ) : (
            <div className="min-h-0 flex-1 overflow-hidden">{children}</div>
          )}
        </div>
      )
    }
    const active = activeTitle !== null || (side === 'inspector' && activeInspector)

    return active ? (
      <div
        className="h-full min-h-0 min-w-0 overflow-hidden"
        data-slot={side === 'sidebar' ? 'workspace-global-left-rail' : 'workspace-global-inspector'}
        ref={slots[side].mount}
      />
    ) : (
      children
    )
  }

  function Title({ fallback }: { fallback: string }) {
    return useTitle() ?? fallback
  }

  function Rail({ title, children }: { title?: string; children: ReactNode }) {
    useLayoutEffect(() => {
      publish(title || 'Context')

      return () => publish(null)
    }, [title])

    return createPortal(
      <RailFrame>{children}</RailFrame>,
      slots.sidebar.element,
    )
  }

  function Inspector({ children, revealOnMount = true }: { children: ReactNode; revealOnMount?: boolean }) {
    useLayoutEffect(() => {
      inspectorCount += 1
      notify()

      return () => {
        inspectorCount -= 1
        notify()
      }
    }, [])

    useLayoutEffect(() => {
      if (revealOnMount) {show?.('inspector')}
    }, [revealOnMount])

    return createPortal(
      <div className="h-full min-h-0 overflow-auto p-3 text-xs">
        {children}
      </div>,
      slots.inspector.element,
    )
  }

  function Files({ scope, labels, children }: { scope: string; labels: FileLabels; children: ReactNode }) {
    const { deliverables, projectFiles } = labels
    useLayoutEffect(() => {
      const owner = Symbol(scope)
      fileProjection = { scope, owner, labels: { deliverables, projectFiles }, mode: 'task' }
      notify()
      return () => {
        if (fileProjection?.owner === owner) {
          fileProjection = null
          notify()
        }
      }
    }, [scope, deliverables, projectFiles])
    return createPortal(<RailFrame>{children}</RailFrame>, slots.files.element)
  }

  function captureDeliveryIntent() {
    const captured = fileProjection
    const allow = hostDeliveryIntent?.()
    return () => Boolean(captured && captured.mode === 'task' && fileProjection === captured && allow?.())
  }

  return {
    Pane,
    Title,
    Rail,
    Inspector,
    Files,
    captureDeliveryIntent,
    bind: (reveal: typeof show, capture: typeof hostDeliveryIntent = null) => {
      show = reveal
      hostDeliveryIntent = capture
    },
    reveal: (side: Side) => show?.(side),
  }
}
