import { type CSSProperties, type ReactNode, useContext } from 'react'

import { LiveSettingsContext } from '@/app/settings/live-settings-context'
import { LayoutTreeRoot } from '@/components/pane-shell/tree/renderer'
import { isWindowsPlatform } from '@/lib/platform'

import { asimovTitlebarCssHeight } from '../../../electron/window-controls'

interface Props {
  asimov: boolean
  globalHeader: boolean
  children: ReactNode
}

export function PaneLayout({ asimov, globalHeader, children }: Props) {
  const covered = Boolean(useContext(LiveSettingsContext)?.active)
  // The overlay owns the chrome. Keep the same space and pane tracks behind
  // it so opening Settings doesn't reflow every pane while Live is capturing.
  const reserveHeader = covered && asimov
  const headerLayout = globalHeader || reserveHeader

  return (
    <div
      className={`flex min-h-0 w-screen flex-col text-(--ui-text-primary) ${headerLayout ? 'flex-1' : 'h-screen'}`}
      data-asimov-header={headerLayout || undefined}
      // The glass rules clear this opaque painter alongside the sidebar.
      data-contrib-shell=""
      inert={covered}
      style={{
        '--titlebar-height': '0px',
        paddingTop: reserveHeader ? asimovTitlebarCssHeight(isWindowsPlatform()) : undefined
      } as CSSProperties}
    >
      <LayoutTreeRoot globalHeader={headerLayout} titlebar />
      {children}
    </div>
  )
}
