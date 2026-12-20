import { useStore } from '@nanostores/react'
import { useEffect } from 'react'

import { $restartPreviewServer } from '@/app/contrib/panes'
import { CopyButton } from '@/components/ui/copy-button'
import { Input } from '@/components/ui/input'
import { useI18n } from '@/i18n'
import { $previewReloadRequest, $previewTabs, adoptPersistedBrowserTab, isWorkspaceSourceAddress } from '@/store/preview'
import { isBrowserWindow } from '@/store/windows'

import { PreviewPane } from './preview-pane'

function WorkspaceSourceAddress({ label, url }: { label: string; url: string }) {
  const { t } = useI18n()

  return (
    <div className="flex h-full min-w-0 flex-col text-xs">
      <div className="flex items-center gap-2 border-b border-border p-2">
        <Input aria-label={t.preview.web.address} className="min-w-0 flex-1" readOnly size="xs" value={url} />
        <CopyButton appearance="inline" label={t.contextMenu.link.copyUrl} showLabel={false} text={url} />
      </div>
      <div className="min-h-0 overflow-auto p-3 leading-relaxed">
        <p className="font-medium">{label}</p>
        <p className="my-2 break-all text-muted-foreground">{url}</p>
        <a className="underline" href={url} rel="noopener noreferrer" target="_blank">{t.preview.openInBrowser}</a>
      </div>
    </div>
  )
}

interface PreviewTilePaneProps {
  /** The tab's own Close, for body states that offer one (a failed load). */
  onClose?: () => void
  /** The `$previewTabs` id this pane renders. */
  tabId: string
}

/**
 * One preview, as a layout-tree pane. The tab strip — its label, close verbs,
 * drag/stack/split and ⌘W — belongs to the ZONE (see `preview-tile.tsx`), so
 * this renders only the body and a preview tab behaves like every other tab.
 *
 * The console / DevTools toggles live in the pane's own browser bar beside the
 * address (`preview-browser-bar`); the restart handler arrives through the atom
 * bridge the old rail wrapper used, since the mirror renders this pane with no
 * props to thread.
 */
export function PreviewTilePane({ onClose, tabId }: PreviewTilePaneProps) {
  const previewReloadRequest = useStore($previewReloadRequest)
  const previewTabs = useStore($previewTabs)
  const restartPreviewServer = useStore($restartPreviewServer)

  // A popped-out Browser is a fresh renderer: no session ever pushes a scope
  // there, so its scoped view may start empty. Pull this window's tab in from
  // shared storage; the docked mirror never runs this (it is not a browser
  // window), so a closed tab stays closed there.
  useEffect(() => {
    if (isBrowserWindow() && tabId && !previewTabs.some(tab => tab.id === tabId)) {
      adoptPersistedBrowserTab(tabId)
    }
  }, [previewTabs, tabId])

  const target = previewTabs.find(tab => tab.id === tabId)?.target

  // The tab closed while this pane was still mounted (the mirror disposes it a
  // tick later).
  if (!target) {
    return null
  }

  if (isWorkspaceSourceAddress(target)) {
    return <WorkspaceSourceAddress label={target.label} url={target.url} />
  }

  return (
    <PreviewPane
      embedded
      onClose={onClose}
      onRestartServer={target.kind === 'url' ? (restartPreviewServer ?? undefined) : undefined}
      reloadRequest={previewReloadRequest}
      tabId={tabId}
      target={target}
    />
  )
}
