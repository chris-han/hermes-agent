import {
  type ComponentType,
  Fragment,
  type ReactNode,
  useLayoutEffect,
  useSyncExternalStore,
} from 'react'
import { createPortal } from 'react-dom'

// Each signed renderer owns its own outlets. Keeping the portal target when a
// pane folds preserves the clause search, reading position and unfinished note.
export function createTaskPanes(RailFrame: ComponentType<{ children: ReactNode }> = Fragment) {
  let title: string | null = null
  let inspectorCount = 0
  let show: ((side: 'canvas' | 'inspector' | 'sidebar') => void) | null = null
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

  const slots = { sidebar: outlet(), inspector: outlet() }

  function Pane({
    side,
    children,
  }: {
    side: keyof typeof slots
    children: ReactNode
  }) {
    const activeTitle = useTitle()
    const activeInspector = useSyncExternalStore(subscribe, hasInspector)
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

  return {
    Pane,
    Title,
    Rail,
    Inspector,
    bind: (reveal: typeof show) => {
      show = reveal
    },
    reveal: (side: 'canvas' | 'inspector' | 'sidebar') => show?.(side),
  }
}
