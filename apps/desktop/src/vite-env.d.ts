/// <reference types="vite/client" />

// @novnc/novnc ships no typings (its export is core/rfb.js); the surface the Bot Screen pane uses.
// Declared here because `apps/desktop/src/**/*.d.ts` is gitignored except for the allowlisted files,
// and an ambient `declare module` only works in a script-scoped (import-free) declaration file.
declare module '@novnc/novnc' {
  export default class RFB {
    constructor(
      target: HTMLElement,
      urlOrChannel: string | WebSocket | RTCDataChannel,
      options?: Record<string, unknown>
    )
    viewOnly: boolean
    scaleViewport: boolean
    resizeSession: boolean
    focusOnClick: boolean
    background: string
    qualityLevel: number
    compressionLevel: number
    addEventListener(type: string, listener: (event: CustomEvent) => void): void
    removeEventListener(type: string, listener: (event: CustomEvent) => void): void
    disconnect(): void
    focus(): void
    blur(): void
    clipboardPasteFrom(text: string): void
  }
}

declare module 'virtual:semantier-workspace-operations' {
  import type { NativeWorkspaceOperationsLoader } from '@/browser-main'

  export const loadWorkspaceOperations: NativeWorkspaceOperationsLoader | null
}

declare module 'virtual:semantier-office-renderer' {
  import type { ComponentType } from 'react'

  // The standalone Desktop composition does not include the Semantier viewer.
  export const OfficeDocumentRendererSlot: ComponentType<Record<string, unknown>> | null
}

// The parent composition supplies this JavaScript hook to the Desktop renderer.
declare module '*/semantier-runtime/src/plugins/tender_journey/desktop/plugin.js' {
  export function useTenderApi(
    cloudOrigin: string,
    managed: boolean,
    session: string,
    rest?: (path: string, options?: unknown) => Promise<unknown>
  ): (path: string, options?: { method?: string; body?: unknown }) => Promise<unknown>
}


declare module 'virtual:semantier-workspace-tender' {
  import type { NativeTenderWorkspaceLoader } from '@/app/tender/native-tender-workspace-route'

  export const loadWorkspaceTender: NativeTenderWorkspaceLoader | null
}

declare module 'virtual:semantier-workspace-geo' {
  import type { NativeGeoWorkspaceLoader } from '@/app/geo/native-geo-workspace-route'

  export const loadWorkspaceGeo: NativeGeoWorkspaceLoader | null
}
