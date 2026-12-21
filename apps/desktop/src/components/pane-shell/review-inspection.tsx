import { type ReactNode, useLayoutEffect, useMemo } from 'react'

// The caller resolves evidence and controls the view. Keep only transient
// navigation state here, scoped to the current signed subject.
export function useSourceInspection(scope: string, reader: () => HTMLElement | null) {
  const state = useMemo(() => ({
    scope, active: false, frame: 0,
    origin: null as null | { element: HTMLElement | null; top: number },
  }), [scope])

  useLayoutEffect(() => {
    state.active = true

    return () => {
      state.active = false
      state.origin = null
      cancelAnimationFrame(state.frame)
    }
  }, [state])

  function open(selection: string | null, show: () => void, destination = reader) {
    if (!selection || !state.active) {return}
    cancelAnimationFrame(state.frame)
    state.origin ??= {
      element: document.activeElement instanceof HTMLElement ? document.activeElement : null,
      top: reader()?.scrollTop ?? 0,
    }
    show()
    state.frame = requestAnimationFrame(() => {
      const target = destination()

      if (target && target !== reader()) {target.scrollIntoView({ block: 'nearest' })}
      target?.focus({ preventScroll: true })
    })
  }

  function restore(show: () => void, options: {
    fallback?: () => HTMLElement | null
    waitFor?: (id: string) => boolean
    current?: () => boolean
  } = {}) {
    if (!state.active) {return}
    cancelAnimationFrame(state.frame)
    const origin = state.origin
    state.origin = null
    show()
    let attempts = 0

    const focus = () => {
      if (!state.active || options.current?.() === false) {return}

      if (attempts && document.activeElement !== document.body) {return}
      const stage = reader()

      if (stage && origin) {stage.scrollTop = origin.top}
      const button = origin?.element
      const target = button?.isConnected ? button : button?.id ? document.getElementById(button.id) : null

      if (!target && button?.id && options.waitFor?.(button.id) && attempts++ < 120) {
        state.frame = requestAnimationFrame(focus)

        return
      }

      const restored = target ?? options.fallback?.() ?? stage
      restored?.focus({ preventScroll: true })
    }

    state.frame = requestAnimationFrame(focus)
  }

  function discard() {
    cancelAnimationFrame(state.frame)
    state.origin = null
  }

  return { open, restore, discard }
}

// Domain adapters supply the localized content and dispositions. A proposal
// remains separate even when an attributed assessment is still open.
export function ReviewSummary({ proposal, judgment, previous, status }: {
  proposal?: ReactNode
  judgment?: ReactNode
  previous?: ReactNode
  status?: ReactNode
}) {
  return <>
    {proposal && <div data-review-part="proposal">{proposal}</div>}
    {judgment && <div data-review-part="judgment">{judgment}</div>}
    {previous && <details data-review-part="previous">{previous}</details>}
    {status && <p role="status">{status}</p>}
  </>
}

export function PendingComparison({ pending, children }: { pending: boolean; children: ReactNode }) {
  return pending ? <div aria-live="polite" role="status">{children}</div> : null
}
