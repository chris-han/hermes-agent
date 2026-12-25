import { useEffect, useLayoutEffect, useRef, useState } from 'react'

import { isElementInHiddenPane, usePaneVisible } from '@/components/pane-shell/pane-visibility'
import { closeRightRailTab, noteBrowserPage, type PreviewTarget } from '@/store/preview'

import type { PreviewPopupState } from '../../../../electron/preview-popup-types'

import { PreviewBrowserBar } from './preview-browser-bar'

export function NativePopupPane({ popupId, tabId, target, onClose }: {
  popupId: string
  tabId: string
  target: PreviewTarget
  onClose?: () => void
}) {
  const host = useRef<HTMLDivElement>(null)
  const visible = usePaneVisible()

  const [state, setState] = useState<PreviewPopupState>({
    popupId, url: target.url, title: '', loading: false, back: false, forward: false
  })

  const [devToolsOpen, setDevToolsOpen] = useState(false)
  const api = window.hermesDesktop?.previewPopups

  useEffect(() => {
    if (!api) {return}

    const unsubscribe = api.onState(next => {
      if (next.popupId !== popupId) {return}
      setState(next)

      if (next.url) {noteBrowserPage(tabId, { url: next.url, title: next.title })}
    })

    void api.command({ action: 'claim', popupId })

    return unsubscribe
  }, [api, popupId, tabId])

  useLayoutEffect(() => {
    const element = host.current

    if (!element || !api) {return}
    let frame = 0
    let previous = ''

    const update = () => {
      frame = 0
      const rect = element.getBoundingClientRect()

      const overlay = [...document.querySelectorAll<HTMLElement>('[role="dialog"][data-state="open"], [role="menu"][data-state="open"]')]
        .some(node => node.getClientRects().length > 0 && !isElementInHiddenPane(node))

      const bounds = {
        x: rect.x, y: rect.y, width: rect.width, height: rect.height,
        visible: visible && !document.hidden && !isElementInHiddenPane(element) && !overlay && rect.width > 0 && rect.height > 0
      }

      const signature = JSON.stringify(bounds)

      if (signature !== previous) {
        previous = signature
        api.bounds(popupId, bounds)
      }
    }

    const schedule = () => { if (!frame) {frame = window.requestAnimationFrame(update)} }
    const size = new ResizeObserver(schedule)
    size.observe(element)
    const mutations = new MutationObserver(schedule)
    mutations.observe(document.body, { subtree: true, childList: true, attributes: true,
      attributeFilter: ['data-state', 'data-pane-hidden', 'hidden', 'class', 'style'] })
    window.addEventListener('resize', schedule)
    window.addEventListener('scroll', schedule, true)
    document.addEventListener('visibilitychange', schedule)
    update()

    return () => {
      size.disconnect()
      mutations.disconnect()
      window.removeEventListener('resize', schedule)
      window.removeEventListener('scroll', schedule, true)
      document.removeEventListener('visibilitychange', schedule)
      window.cancelAnimationFrame(frame)
      api.bounds(popupId, { x: 0, y: 0, width: 0, height: 0, visible: false })
    }
  }, [api, popupId, visible])

  const command = (action: 'back' | 'forward' | 'reload' | 'devtools') => {
    if (action === 'devtools') {setDevToolsOpen(open => !open)}
    void api?.command({ action, popupId })
  }

  return (
    <div className="flex h-full w-full min-h-0 min-w-0 flex-col overflow-hidden">
      <PreviewBrowserBar
        canGoBack={state.back}
        canGoForward={state.forward}
        consoleOpen={false}
        devToolsOpen={devToolsOpen}
        loading={state.loading}
        onBack={() => command('back')}
        onClose={onClose ?? (() => closeRightRailTab(tabId))}
        onForward={() => command('forward')}
        onNavigate={url => void api?.command({ action: 'navigate', popupId, url })}
        onReload={() => command('reload')}
        onToggleDevTools={() => command('devtools')}
        tabId={tabId}
        url={state.url || target.url}
      />
      <div className="min-h-0 flex-1 bg-white" ref={host} />
    </div>
  )
}
